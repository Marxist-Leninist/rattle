# Native Windows + Linux Support, Zero-WSL Self-Build, and Prebuilt Releases (`2026-12-28`)

End-to-end build, cross-link, native Windows 11 (zero-WSL) self-hosting, and formal-proof boundary verification for the `ScAGI/Rattle` fork (`openrattleorg/rattle@fca8adbed2` merged cleanly with 100% of fork experiments preserved).

> [!IMPORTANT]
> **Honest formal proof boundary:** Windows executables (`x86_64-windows`) are an **`--unproved` preview** — Windows ABI and syscalls are not yet formally modeled, and `rattle` refuses to emit Windows executables unless `--unproved` is explicitly passed. Full `logic -> interface -> contracts -> theorem -> verdict` formal proofs apply to **`x86_64-linux`**; `rattle_host.dll` embeds the AnTT proof engine on Windows for Linux-target checks.

## Summary of verified results

| Verification Stage | Host / Runner | Result | Key Receipt |
| --- | --- | --- | --- |
| Windows NTFS path audit | Linux (`geth`) + GitHub CI | **PASS** | `64,022` tracked paths, `0` bad, `0` reserved filenames (`con.rs` fixed) |
| Stage 0→5 `-O3` self-host | Linux (`geth`) | **PASS** | `diff --recursive --brief build/stage4 build/stage5` byte-identical |
| Linux formal proof + negative control | Linux (`geth`) | **PASS** | `app.verdict` SHA-256 `8839ba5b...`; false theorem rejected (`rc=1`) |
| Pure-Python zero-WSL generator parity | Linux (`geth`) vs `steps.sh` | **PASS** | `listings` (329,201 B), `logic-hashes` (37 libs / 30,372 B), `source-hash` (`2c73395597c0b87b`) byte-identical |
| Windows PE import & shim audit | Linux (`geth`) | **PASS** | `rattle_host.dll` OS DLLs only (`141/141` shims); `rattle.exe` `136/141` imported (`0` missing) |
| Prebuilt fetch + `SHA256SUMS` install | Windows 11 MSI (zero WSL) | **PASS** | `tools/fetch-prebuilt.ps1` outer ZIP + `47/47` internal `SHA256SUMS` verified |
| Native Windows `.exe` compile & run | Windows 11 MSI (zero WSL) | **PASS** | `hello_win.rt` + `fib_vec_win.rt` (`fib(20)=6765, vec_sum=4950`); no-`--unproved` refused (`rc=1`) |
| Live `rattle_host.dll` AnTT FFI | Windows 11 MSI (zero WSL) | **PASS** | `LoadLibraryA` + `new_path`, `push_name`, `universe(3)` all succeeded (`141` exports) |
| **Full 213-crate zero-WSL native self-build** | Windows 11 MSI (zero WSL) | **PASS (fixed point)** | **`2083.6s`**, `47/47` `SHA256SUMS`, self-built `rattle.exe` **bit-for-bit identical** to Linux-cross-built seed (`323e2ce07d9fb7f62b3b751653bcc695b0feff4b017a5bb0729b0d2ec2ddf10f`) |
| GitHub Actions CI (`run 52280309573`) | Ubuntu + Windows MSVC | **4/4 build+test PASS** | Linux rattle, native MSVC `rattle_host.dll`, cross-link, and zero-WSL Windows smoke/self-build all passed; `publish-release` missing `--repo` flag fixed in `.github/workflows/build-linux-windows.yml` |

## Prebuilt GitHub Releases (`v2026.12.28-win-linux`)

- Private fork: https://github.com/Marxist-Leninist/rattle-private/releases/tag/v2026.12.28-win-linux
- Public mirror: https://github.com/Marxist-Leninist/rattle/releases/tag/v2026.12.28-win-linux

| Artifact | Size | SHA-256 |
| --- | --- | --- |
| `rattle-linux-x86_64.tar.gz` | `46,795,134 B` | `546566399d98a6092df2fd91e6c5dcdcfcb31f42223bd43e830046ac5c04d5d8` |
| `rattle-windows-x86_64.zip` | `62,986,485 B` | `660369524dbcb454b9de6b4443d606bb2c5d94907cfece765feec111a65e0989` |
| `rattle` (Linux x86-64) | 109 MiB | `ea8f22fafb30ef2b70b6420b95816bde689cd24a0f6c47cc162228ea18ffdc69` |
| `rattle.exe` (Windows x86-64) | 53 MiB | `323e2ce07d9fb7f62b3b751653bcc695b0feff4b017a5bb0729b0d2ec2ddf10f` |
| `rattle_host.dll` (Windows x86-64) | 81 MiB | `430d552baed48fa4dc15dac72f600a2966bcdaa25e4cd48a07b3a4e0f58a3777` |

## Reproducing locally

### Windows 10/11 (PowerShell, zero WSL)
```powershell
# 1. Fetch verified prebuilt bundle (no compiling needed)
powershell -ExecutionPolicy Bypass -File tools\fetch-prebuilt.ps1 -Repo Marxist-Leninist/rattle -Tag v2026.12.28-win-linux -Dest D:\SG\rattle-windows

# 2. Run native Windows verification suite
powershell -ExecutionPolicy Bypass -File experiments\rattle-windows-linux-zero-wsl-20261228\verify_windows.ps1 -RattleDir D:\SG\rattle-windows

# 3. Full zero-WSL native Windows compiler self-build (all 213 crates)
powershell -ExecutionPolicy Bypass -File rattle\bootstrap\windows-native.ps1 -Seed D:\SG\rattle-windows -Out D:\SG\rattle-rebuilt
```

### Linux x86-64
```bash
bash experiments/rattle-windows-linux-zero-wsl-20261228/verify_linux.sh /path/to/rattle
```

## Files in this experiment

- [`hello_win.rt`](hello_win.rt) — Minimal native Windows console program.
- [`fib_vec_win.rt`](fib_vec_win.rt) — Recursive Fibonacci + heap-allocated `Vec<u64>` test.
- [`proof_linux_ok.rt`](proof_linux_ok.rt) — Minimal Linux formal contract example.
- [`proof_linux_false.rt`](proof_linux_false.rt) — Deliberately false postcondition negative control.
- [`verify_windows.ps1`](verify_windows.ps1) — Zero-WSL native Windows verification harness.
- [`verify_linux.sh`](verify_linux.sh) — Linux path-audit + refusal check harness.
- [`verification_receipts.json`](verification_receipts.json) — Machine-readable hashes, timings, PE audits, and CI receipts.
