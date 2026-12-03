# Delacroix model and tools

## Learning and replies

Reading slides CATPAC’s window through the text one word at a time and wires every pair of different words that fire together (no self-links), and separately records time-ordered links. Each concept’s diagonal, its squared vector length, is computed from the links by Huey’s rule (Σ|λ|v² over the eigendecomposition of the links). Delacroix constructs signed squared distances from it by the triangle rule, globally double-centres them, and performs one full symmetric eigendecomposition. Because the diagonal is computed rather than measured, the map can curve: negative eigenvalues give imaginary axes. A concept’s base mass is the square root of its computed diagonal.

For eigenvalue λ and its solver eigenvector v, the coordinate column is v√|λ|. Signed products add positive-axis contributions and subtract negative-axis contributions. Every returned eigenvalue, including small negative values, keeps its magnitude. An exactly zero eigenvalue has a zero coordinate column. A camera transformation acts on three display coordinates only. Floating-point roundoff can leave near-zero eigenvalues of either sign, including for a theoretically flat map.

An input activates known concepts, then activation spreads through centred Hebbian links. The reply decoder counts sequences of up to five tokens across the corpus, including function words and sentence boundaries. Interpolated Witten–Bell probabilities supply word-order evidence. The search follows continuations observed after the preceding pair of words, backing off to a single word if the pair is unseen. It scores continuations by that evidence and concept activation, and chooses among fluent candidates using signed geometry. All learning uses counts and Hebbian updates. The corpus limits the vocabulary, grammar, and topics the model can handle.

An incoming assertion applies a signed, mass-weighted displacement directly to the current map. The desktop can interpolate to that destination visually. The conversation prediction section uses the same learned word-order probabilities as the reply decoder. Imports train automatically. The optional conversation-learning setting treats the user’s messages as additional training documents.

The design draws on Woelfel and Fink’s *The Measurement of Communication Processes* and on Iacobucci and Woelfel’s findings about accumulated exposure and spreading activation. The paper compares measured human and LLM spaces. The grammar decoder and direct displacement scale are implementation choices. [Hebbian inertia and massless reasoning (2026)](https://doi.org/10.1007/s11135-026-02806-x)

## Command line

From this directory in PowerShell, with the release executable on your path:

```powershell
delacroix-cli train sample.txt --out sample.delacroix
delacroix-cli ask sample.delacroix "garden"
delacroix-cli ask sample.delacroix "stars are lanterns" --save
delacroix-cli export-crd sample.delacroix sample.crd
delacroix-cli scale examples/known/globe_surface.csv
delacroix-cli measure --block 1 sample.txt
```

`ask` prints the response to stdout. Timing goes to stderr. Use `--save` to persist the effect of an input. `train --config` accepts a JSON configuration with the production map and dynamics. The measurement command uses the same production method. Historical comparison routines remain in the core research library.

The state loader accepts version 8 and the version 7 files written by v0.2.1. It reads the old geometry, messages and dynamics, then learns the new grammar from the documents already in the state file. Saved coordinates retain their original precision. To recover components an earlier release discarded, import the original corpus again. For older experimental configurations, import the text to rebuild using the production method.

## Build and verify

Install Rust stable and the native toolchain for your platform. On Windows, use the MSVC C++ build tools and Windows SDK.

```powershell
cargo build --locked --release -p delacroix-app -p delacroix-cli
cargo test --locked --release --workspace
cargo clippy --locked --release --workspace --all-targets -- -D warnings
```

Run the desktop build from `target/release/delacroix.exe`. CUDA loads at runtime. At 1,024 concepts and above, new maps use cuSOLVER and an FP64 triangle-scan kernel. Signed Gram products use cuBLAS from 256 concepts. Small maps run on the CPU. Hebbian reading, the reply decoder use the CPU. The training report and **Settings → Advanced** show successful GPU jobs accumulated in the process. On CUDA hardware, run `cargo test --release -p delacroix-gpu -- --include-ignored` to exercise all three operations against CPU reference calculations.

Use `DELACROIX_CPU=1` to force a CPU comparison. See [Windows release details](release/README.md) for the standalone build.
