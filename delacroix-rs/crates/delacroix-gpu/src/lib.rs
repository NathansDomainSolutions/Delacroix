//! # delacroix-gpu: the Galileo space on an NVIDIA GPU
//!
//! Firing and wiring stays on the CPU: each reading window depends on the one
//! before, and only a few dozen neurons are active at a time. The geometry is
//! different. Turning the links of `n` neurons into a Galileo space, and
//! the space into Fink's springs, takes dense `O(n³)` jobs, and this crate
//! runs them on the GPU:
//!
//! | Job | CPU | GPU |
//! |---|---|---|
//! | full symmetric eigendecomposition (classical scaling) | faer | cuSOLVER `Dsyevd` (64-bit) |
//! | count broken triangle inequalities | rayon | one CUDA kernel, one thread per pair (64-bit) |
//! | signed Gram matrix `X·g·Xᵀ` (rest lengths, centred scalar products) | faer | cuBLAS `Dgemm` (64-bit) |
//!
//! That is what lets every word of a novel be a neuron (thousands, not 120).
//! The neurons themselves are the same: the GPU only does the arithmetic.
//!
//! [`install`] looks for a GPU and the CUDA libraries at run time. Building
//! needs no CUDA toolkit; without a GPU, `install` reports why and Delacroix
//! keeps using the CPU. Small spaces stay on the CPU too, because copying
//! them to the GPU costs more than it saves: Gram products below
//! [`MIN_NEURONS`] concepts, the map's eigendecomposition and triangle scan
//! below 1,024.
//!
//! Raw CUDA calls need `unsafe`. They are confined to this crate, each with a
//! `SAFETY` note; the core library, the app and the CLI keep
//! `#![forbid(unsafe_code)]`.

#![deny(missing_docs)]
#![deny(unsafe_op_in_unsafe_fn)]

mod cuda;

use std::path::PathBuf;

pub use cuda::CudaAccelerator;

/// Spaces with fewer concepts than this stay on the CPU.
pub const MIN_NEURONS: usize = 256;

/// Why no GPU is used.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Unavailable {
    /// The NVIDIA driver library is not installed (no NVIDIA GPU).
    NoDriver,
    /// A CUDA library (cuBLAS, cuSOLVER or NVRTC) is missing.
    MissingLibrary(&'static str),
    /// The driver is there but the GPU could not be started.
    Failed(String),
    /// The user asked for the CPU (`DELACROIX_CPU=1`).
    Disabled,
    /// Another accelerator was installed first.
    AlreadyInstalled,
}

impl std::fmt::Display for Unavailable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Unavailable::NoDriver => write!(f, "no NVIDIA driver found"),
            Unavailable::MissingLibrary(l) => {
                write!(f, "CUDA library {l} not found (install the CUDA 13 toolkit or runtime)")
            }
            Unavailable::Failed(e) => write!(f, "the GPU could not be started: {e}"),
            Unavailable::Disabled => write!(f, "GPU disabled by DELACROIX_CPU"),
            Unavailable::AlreadyInstalled => write!(f, "an accelerator was already installed"),
        }
    }
}

/// On Windows, put the CUDA Toolkit's DLL folders on this process's PATH.
/// A program started from an environment older than the toolkit install (an
/// Explorer window or shortcut opened before it) would not find them and
/// would quietly fall back to the CPU. Looks in `CUDA_PATH`, then in every
/// `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*`, newest first.
pub(crate) fn find_cuda_libraries() {
    if !cfg!(windows) {
        return;
    }
    let mut roots: Vec<PathBuf> = std::env::var_os("CUDA_PATH").map(PathBuf::from).into_iter().collect();
    if let Ok(entries) = std::fs::read_dir(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA") {
        let mut versions: Vec<PathBuf> = entries.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
        // shortcut: sorts version folders as text (v13.5 after v12.8); fine until a v100.
        versions.sort();
        roots.extend(versions.into_iter().rev());
    }
    let mut dirs: Vec<PathBuf> = std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()).collect();
    for root in roots {
        for dir in [root.join("bin").join("x64"), root.join("bin")] {
            if dir.is_dir() && !dirs.contains(&dir) {
                dirs.push(dir);
            }
        }
    }
    if let Ok(joined) = std::env::join_paths(dirs) {
        // Runs when the accelerator is created, at startup, before other threads.
        std::env::set_var("PATH", joined);
    }
}

/// Use the GPU for the geometry if one is available. Returns its name, or why
/// the CPU stays in use. Never panics; safe to call once at startup.
pub fn install() -> Result<String, Unavailable> {
    if std::env::var_os("DELACROIX_CPU").is_some_and(|v| v != "0") {
        return Err(Unavailable::Disabled);
    }
    let mut gpu = CudaAccelerator::new(MIN_NEURONS)?;
    // Full training on the RTX 4070 crosses over around 1024 concepts.
    // Gram products keep their own threshold for repeated Fink computations.
    gpu.map_min_neurons = 1024;
    let name = delacroix_core::accel::Accelerator::name(&gpu);
    if delacroix_core::accel::install(Box::new(gpu)) {
        Ok(name)
    } else {
        Err(Unavailable::AlreadyInstalled)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use delacroix_core::accel::{Accelerator, Cpu};

    fn gpu() -> Option<CudaAccelerator> {
        CudaAccelerator::new(0).map_err(|why| eprintln!("no GPU: {why}")).ok()
    }

    #[test]
    fn without_a_gpu_install_reports_why_and_does_not_panic() {
        match CudaAccelerator::new(MIN_NEURONS) {
            Ok(g) => eprintln!("GPU present: {}", g.name()),
            Err(why) => assert!(!why.to_string().is_empty()),
        }
    }

    /// Deterministic pseudo-random values in [0, 1).
    fn values(len: usize, seed: u64) -> Vec<f64> {
        let mut s = seed;
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (s >> 11) as f64 / (1u64 << 53) as f64
            })
            .collect()
    }

    #[test]
    #[ignore = "needs an NVIDIA GPU: cargo test -p delacroix-gpu -- --ignored"]
    fn gpu_eigen_matches_cpu() {
        let g = gpu().expect("an NVIDIA GPU");
        let n = 300;
        let r = values(n * n, 2);
        let m: Vec<f64> = (0..n * n).map(|k| (r[k] + r[(k % n) * n + k / n]) / 2.0).collect();
        let (gv, _) = g.symmetric_eigen(&m, n).expect("GPU solver");
        assert_eq!(g.gpu_jobs(), Some([1, 0, 0]));
        let (cv, _) = Cpu.symmetric_eigen(&m, n).expect("CPU solver");
        assert!(gv.iter().zip(&cv).all(|(x, y)| (x - y).abs() < 1e-8 * (1.0 + y.abs())));
    }

    #[test]
    #[ignore = "needs an NVIDIA GPU: cargo test -p delacroix-gpu -- --ignored"]
    fn gpu_triangles_match_cpu() {
        let g = gpu().expect("an NVIDIA GPU");
        let n = 300;
        let r = values(n * n, 3);
        // Both scans are 64-bit, so even arbitrary (non-integer) distances must agree exactly.
        let mut d: Vec<f64> = (0..n * n).map(|k| 100.0 * (r[k] + r[(k % n) * n + k / n])).collect();
        for i in 0..n {
            d[i * n + i] = 0.0;
        }
        assert_eq!(g.broken_triangles(&d, n, 1e-7), Cpu.broken_triangles(&d, n, 1e-7));
        assert_eq!(g.gpu_jobs(), Some([0, 1, 0]));
    }

    #[test]
    fn gpu_gram_matches_cpu() {
        let Some(g) = gpu() else { return };
        let (n, dims, real) = (700, 300, 200);
        let x = values(n * dims, 5);
        let (a, b) = (g.signed_gram(&x, n, dims, real), delacroix_core::accel::cpu_signed_gram(&x, n, dims, real));
        assert_eq!(g.gpu_jobs(), Some([0, 0, 1]));
        let big = b.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        assert!(a.iter().zip(&b).all(|(x, y)| (x - y).abs() <= 1e-12 * big));
    }
}
