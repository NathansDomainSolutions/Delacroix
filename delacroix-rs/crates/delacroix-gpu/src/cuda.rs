//! The CUDA accelerator: cuSOLVER and one NVRTC kernel.

use crate::Unavailable;
use delacroix_core::accel::{Accelerator, Cpu};
use cudarc::cublas::{sys as blas, CudaBlas, Gemm, GemmConfig};
use cudarc::cusolver::{sys as solver, DnHandle};
use cudarc::driver::{CudaContext, CudaFunction, CudaStream, DevicePtrMut, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{self, Ptx};
use std::ffi::CString;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// One thread per pair `(i, j)`, `i < j`, walking every `k > j`. A broken
/// triangle adds one to each of its three corners. 64-bit, like the CPU scan:
/// in 32-bit, distances near 100 resolve only ~1e-5, coarser than the
/// tolerance, so near-degenerate triangles would flip.
const TRIANGLES: &str = r#"
extern "C" __global__ void broken_triangles(const double* d, int n, int i0, double tol, unsigned long long* counts) {
    int i = i0 + blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || j >= n || j <= i) return;
    const double* ri = d + (size_t)i * n;
    const double* rj = d + (size_t)j * n;
    double dij = ri[j];
    unsigned long long broken = 0;
    for (int k = j + 1; k < n; ++k) {
        double dik = ri[k], djk = rj[k];
        double longest = fmax(dij, fmax(dik, djk));
        if (2.0 * longest > dij + dik + djk + tol) {
            broken++;
            atomicAdd(&counts[k], 1ULL);
        }
    }
    if (broken) {
        atomicAdd(&counts[i], broken);
        atomicAdd(&counts[j], broken);
    }
}
"#;

/// Compile CUDA C straight to a CUBIN for one GPU architecture.
fn cubin(src: &str, arch: &str) -> Result<Vec<u8>, String> {
    let e = |x: cudarc::nvrtc::result::NvrtcError| format!("{x:?}");
    let src = CString::new(src).map_err(|x| x.to_string())?;
    let prog = nvrtc::result::create_program(&src, None).map_err(e)?;
    // SAFETY: prog is a live program from create_program, destroyed exactly
    // once below; buf holds the cubinSize bytes NVRTC writes.
    unsafe {
        let out = nvrtc::result::compile_program(prog, &[arch]).map_err(e).and_then(|()| {
            let mut size = 0usize;
            nvrtc::sys::nvrtcGetCUBINSize(prog, &mut size).result().map_err(e)?;
            let mut buf = vec![0u8; size];
            nvrtc::sys::nvrtcGetCUBIN(prog, buf.as_mut_ptr().cast()).result().map_err(e)?;
            Ok(buf)
        });
        let _ = nvrtc::result::destroy_program(prog);
        out
    }
}

/// Eigenvalues (ascending) and column-major eigenvectors.
type Eigen = (Vec<f64>, Vec<f64>);

/// Everything bound to the GPU. Used by one thread at a time.
struct Device {
    stream: Arc<CudaStream>,
    solver: DnHandle,
    blas: CudaBlas,
    triangles: CudaFunction,
}

/// Runs the dense geometry on an NVIDIA GPU (see the crate docs).
pub struct CudaAccelerator {
    device: Mutex<Device>,
    name: String,
    min_neurons: usize,
    pub(crate) map_min_neurons: usize,
    jobs: [AtomicUsize; 3],
}

fn failed(e: impl std::fmt::Debug) -> Unavailable {
    Unavailable::Failed(format!("{e:?}"))
}

impl CudaAccelerator {
    /// Start the first GPU. Spaces smaller than `min_neurons` stay on the CPU.
    pub fn new(min_neurons: usize) -> Result<Self, Unavailable> {
        crate::find_cuda_libraries();
        // SAFETY: these only try to open the shared libraries; nothing is called.
        let present = unsafe {
            [
                (cudarc::driver::sys::is_culib_present(), "driver"),
                (cudarc::cublas::sys::is_culib_present(), "cuBLAS"),
                (cudarc::cusolver::sys::is_culib_present(), "cuSOLVER"),
                (cudarc::nvrtc::sys::is_culib_present(), "NVRTC"),
            ]
        };
        for (ok, lib) in present {
            if !ok {
                return Err(if lib == "driver" { Unavailable::NoDriver } else { Unavailable::MissingLibrary(lib) });
            }
        }
        // cudarc reports a missing symbol in an old library by panicking;
        // keep that from taking Delacroix down and fall back to the CPU instead.
        std::panic::catch_unwind(|| Self::start(min_neurons))
            .unwrap_or_else(|_| Err(Unavailable::Failed("CUDA libraries too old (CUDA 13 needed)".into())))
    }

    fn start(min_neurons: usize) -> Result<Self, Unavailable> {
        let ctx = CudaContext::new(0).map_err(failed)?;
        let stream = ctx.default_stream();
        let solver = DnHandle::new(stream.clone()).map_err(failed)?;
        let blas = CudaBlas::new(stream.clone()).map_err(failed)?;
        let (major, minor) = ctx.compute_capability().map_err(failed)?;
        // Machine code for this GPU first: a toolkit newer than the driver
        // writes PTX the driver refuses (CUDA_ERROR_UNSUPPORTED_PTX_VERSION).
        // PTX stays the fallback for a GPU newer than the toolkit.
        let module = match cubin(TRIANGLES, &format!("--gpu-architecture=sm_{major}{minor}")) {
            Ok(bin) => Ptx::from_binary(bin),
            Err(_) => cudarc::nvrtc::compile_ptx(TRIANGLES).map_err(failed)?,
        };
        let triangles = ctx.load_module(module).map_err(failed)?.load_function("broken_triangles").map_err(failed)?;
        let name = format!("CUDA: {}", ctx.name().unwrap_or_else(|_| "GPU".into()));
        let device = Device { stream, solver, blas, triangles };
        Ok(CudaAccelerator {
            device: Mutex::new(device),
            name,
            min_neurons,
            map_min_neurons: min_neurons,
            jobs: Default::default(),
        })
    }

    fn small(&self, n: usize) -> bool {
        n < self.min_neurons
    }

    fn try_eigen(&self, matrix: &[f64], n: usize) -> Result<Option<Eigen>, String> {
        let dev = self.device.lock().map_err(|e| e.to_string())?;
        let s = &dev.stream;
        let e = |x: cudarc::driver::DriverError| format!("{x:?}");
        // Symmetric, so row-major and column-major are the same matrix.
        let mut a = s.clone_htod(matrix).map_err(e)?;
        let mut w = s.alloc_zeros::<f64>(n).map_err(e)?;
        let mut info = s.alloc_zeros::<i32>(1).map_err(e)?;
        let (jobz, uplo) =
            (solver::cusolverEigMode_t::CUSOLVER_EIG_MODE_VECTOR, solver::cublasFillMode_t::CUBLAS_FILL_MODE_LOWER);
        let n32 = n as i32;
        let mut lwork = 0i32;
        {
            let (pa, _ra) = a.device_ptr_mut(s);
            let (pw, _rw) = w.device_ptr_mut(s);
            // SAFETY: a is n×n with lda = n, w holds n values; lwork is a valid
            // host location for the result.
            let st = unsafe {
                solver::cusolverDnDsyevd_bufferSize(
                    dev.solver.cu(),
                    jobz,
                    uplo,
                    n32,
                    pa as *const f64,
                    n32,
                    pw as *const f64,
                    &mut lwork,
                )
            };
            if st != solver::cusolverStatus_t::CUSOLVER_STATUS_SUCCESS {
                return Err(format!("{st:?}"));
            }
        }
        let mut work = s.alloc_zeros::<f64>(lwork.max(1) as usize).map_err(e)?;
        {
            let (pa, _ra) = a.device_ptr_mut(s);
            let (pw, _rw) = w.device_ptr_mut(s);
            let (pk, _rk) = work.device_ptr_mut(s);
            let (pi, _ri) = info.device_ptr_mut(s);
            // SAFETY: every pointer is a live allocation of the size cuSOLVER
            // asked for (work has lwork values), on the solver's stream.
            let st = unsafe {
                solver::cusolverDnDsyevd(
                    dev.solver.cu(),
                    jobz,
                    uplo,
                    n32,
                    pa as *mut f64,
                    n32,
                    pw as *mut f64,
                    pk as *mut f64,
                    lwork,
                    pi as *mut i32,
                )
            };
            if st != solver::cusolverStatus_t::CUSOLVER_STATUS_SUCCESS {
                return Err(format!("{st:?}"));
            }
        }
        if s.clone_dtoh(&info).map_err(e)?[0] != 0 {
            return Ok(None);
        }
        Ok(Some((s.clone_dtoh(&w).map_err(e)?, s.clone_dtoh(&a).map_err(e)?)))
    }

    fn try_triangles(&self, d: &[f64], n: usize, tol: f64) -> Result<Vec<u64>, String> {
        let dev = self.device.lock().map_err(|e| e.to_string())?;
        let s = &dev.stream;
        let e = |x: cudarc::driver::DriverError| format!("{x:?}");
        let dd = s.clone_htod(d).map_err(e)?;
        let mut counts = s.alloc_zeros::<u64>(n).map_err(e)?;
        let n32 = n as i32;
        // Bands of rows, each its own launch and waited for: on a display GPU
        // Windows resets the driver when one launch runs past ~2 s (TDR), and
        // FP64 on a GeForce is slow (a band of 10,000 concepts takes ~0.1 s).
        const BAND: usize = 64;
        for i0 in (0..n).step_by(BAND) {
            let rows = BAND.min(n - i0).div_ceil(16) as u32;
            let cfg = LaunchConfig {
                grid_dim: (n.div_ceil(16) as u32, rows, 1),
                block_dim: (16, 16, 1),
                shared_mem_bytes: 0,
            };
            let i032 = i0 as i32;
            let mut launch = s.launch_builder(&dev.triangles);
            launch.arg(&dd).arg(&n32).arg(&i032).arg(&tol).arg(&mut counts);
            // SAFETY: the kernel reads n×n floats from dd and writes n counters;
            // threads outside the matrix return at once.
            unsafe { launch.launch(cfg) }.map_err(e)?;
            s.synchronize().map_err(e)?;
        }
        s.clone_dtoh(&counts).map_err(e)
    }

    fn try_gram(&self, x: &[f64], n: usize, dims: usize, real: usize) -> Result<Vec<f64>, String> {
        let dev = self.device.lock().map_err(|e| e.to_string())?;
        let s = &dev.stream;
        let e = |x: cudarc::driver::DriverError| format!("{x:?}");
        let y: Vec<f64> = x.iter().enumerate().map(|(k, v)| if k % dims.max(1) < real { *v } else { -v }).collect();
        // Row-major n×dims is column-major dims×n: G = Xᵀᵀ·Y (n×n, symmetric).
        let (a, b) = (s.clone_htod(x).map_err(e)?, s.clone_htod(&y).map_err(e)?);
        let mut c = s.alloc_zeros::<f64>(n * n).map_err(e)?;
        let (n32, d32) = (n as i32, dims.max(1) as i32);
        let cfg = GemmConfig {
            transa: blas::cublasOperation_t::CUBLAS_OP_T,
            transb: blas::cublasOperation_t::CUBLAS_OP_N,
            m: n32,
            n: n32,
            k: dims as i32,
            alpha: 1.0f64,
            lda: d32,
            ldb: d32,
            beta: 0.0f64,
            ldc: n32,
        };
        // SAFETY: a and b hold dims×n values (leading dimension dims), c holds n×n.
        unsafe { dev.blas.gemm(cfg, &a, &b, &mut c) }.map_err(|x| format!("{x:?}"))?;
        s.clone_dtoh(&c).map_err(e)
    }

    fn warn(&self, job: &str, err: &str) {
        eprintln!("delacroix-gpu: {job} failed on {} ({err}); using the CPU", self.name);
    }
}

impl Accelerator for CudaAccelerator {
    fn name(&self) -> String {
        self.name.clone()
    }

    fn gpu_jobs(&self) -> Option<[usize; 3]> {
        Some(self.jobs.each_ref().map(|j| j.load(Ordering::Relaxed)))
    }

    fn symmetric_eigen(&self, matrix: &[f64], n: usize) -> Option<Eigen> {
        if n < self.map_min_neurons {
            return Cpu.symmetric_eigen(matrix, n);
        }
        match self.try_eigen(matrix, n) {
            Ok(Some(result)) => {
                self.jobs[0].fetch_add(1, Ordering::Relaxed);
                Some(result)
            }
            Ok(None) => Cpu.symmetric_eigen(matrix, n),
            Err(err) => {
                self.warn("eigendecomposition", &err);
                Cpu.symmetric_eigen(matrix, n)
            }
        }
    }

    fn broken_triangles(&self, d: &[f64], n: usize, tol: f64) -> Vec<u64> {
        if n < self.map_min_neurons {
            return Cpu.broken_triangles(d, n, tol);
        }
        self.try_triangles(d, n, tol)
            .inspect(|_| {
                self.jobs[1].fetch_add(1, Ordering::Relaxed);
            })
            .unwrap_or_else(|err| {
                self.warn("triangle scan", &err);
                Cpu.broken_triangles(d, n, tol)
            })
    }

    fn signed_gram(&self, x: &[f64], n: usize, dims: usize, real: usize) -> Vec<f64> {
        if self.small(n) || dims == 0 {
            return delacroix_core::accel::cpu_signed_gram(x, n, dims, real);
        }
        self.try_gram(x, n, dims, real)
            .inspect(|_| {
                self.jobs[2].fetch_add(1, Ordering::Relaxed);
            })
            .unwrap_or_else(|err| {
                self.warn("scalar products", &err);
                delacroix_core::accel::cpu_signed_gram(x, n, dims, real)
            })
    }
}
