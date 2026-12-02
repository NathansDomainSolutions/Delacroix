# Windows x64 release

Download `delacroix.exe`, `delacroix-cli.exe`, and `SHA256SUMS.txt` from the [current release](https://github.com/NathansDomainSolutions/Delacroix/releases/latest). The release build links the C runtime statically. CUDA loads at runtime when available.

From `delacroix-rs` on Windows x64, build the same binaries with:

```powershell
$env:RUSTFLAGS = '-C target-feature=+crt-static'
cargo test --locked --release --workspace
cargo build --locked --release -p delacroix-app -p delacroix-cli
```
