# ScAGI / Rattle — fork research and contributions

**Independent research fork of [Anthropic’s Rattle](https://github.com/anthropics/rattle).** We extend its code-and-proof workflow toward reusable mathematical libraries, executable machine semantics, efficient neural training and inference, and multi-agent infrastructure.

> [!WARNING]
> Rattle and these additions are research previews, not security audited or production-qualified. Proofs, empirical tests and staged source have different scopes. No upstream affiliation or endorsement is implied. The [original upstream README](#rattle) is preserved below, including its license, warnings and attribution.

[Our additions on main](#included-on-main) · [Research highlights](#research-highlights) · [All experiment branches](#experiment-branch-catalog) · [Original Anthropic README](#rattle)

## Platform support & prebuilt Windows / Linux releases

`main` includes **both Linux x86-64 and native Windows x86-64** compiler support (merged from `openrattleorg/rattle` at `fca8adbed2` with all 64,022 tracked paths Windows-NTFS-safe — `0` reserved filenames such as `con.rs`, verified by `.github/scripts/windows_paths.py`).

| Target or area | Status and honest proof boundary |
| --- | --- |
| **Linux x86-64 (AVX2)** | **Supported & verified on `main`:** Full Stage 0→5 `-O3` self-host verified (`Stage 4 == Stage 5` byte-for-byte), native Linux execution verified, and full `logic → contracts → theorem → verdict` formal proof pipeline + negative false-claim rejection verified. See [compiler guide](rattle/README.md). |
| **Windows x86-64 (Native, zero WSL + Windows MIR Verdicts + GPU PTX/CUDA + Foreign DLLs)** | **Supported & verified on `main` (release `v2026.12.29-win-mir-verdict-gpu`):** Ships prebuilt `-O3 --profile` `rattle.exe` (`39.1 MiB`, 38 built-in logic libs incl. `RattleWindows`, `@FILE`, `--version`, `--image <DLL>`, and native `verdict --target x86_64-windows`) + native MSVC 2022 `/Brepro` `rattle_host.dll` (`57.2 MiB`, 141 shims) + **`windows_prove.py`** (zero-WSL, zero-Bazel Windows MIR verdict runner) + standalone pure-Rattle `-O3` **`emit_ptx.exe`** (`sm_70`, `sm_75`, `sm_80`, `sm_90` + warp-shuffle/`dp4a`/`rsqrt`/`ex2` builtins) + **`gpu.exe`** (`stack/gpu` CUDA driver + lock-free CUDA Graph capture/replay) + **`cargo-rattle.exe`** (`--image <DLL>`, `Rattle.json` `"image"`, `ptx`, `prove` + PR #1101 Win32 `JobObject`/memory/PID hardening) + complete `std/` & `lib/` + `rattle-win.ps1` + `install.ps1` + `VERSION.txt` + `SHA256SUMS` (131 verified files). Verified live on Windows 11 + NVIDIA GeForce RTX 2060: **43/43 AnTT logic libraries** (`31.0s`), sliced `core` (`366.8s`), `tests/windows/proved/sum` matching `sum.verdict.txt` byte-for-byte (`13.8s`) + `5/5` positive/negative checks, and [`rattle/examples/transformer-v2/proved_core`](rattle/examples/transformer-v2/proved_core/) **0-axiom Windows MIR verdict** + `2/2` false-contract mutants rejected (`transformer-v2` `11/11` tests pass). **Honest proof boundary:** `rattle verdict --target x86_64-windows` proves that the program's **MIR** satisfies `main`'s contract under listed foreign axioms (or `0` foreign functions); it explicitly does **not** prove the x86-64 Windows backend, PE linker, runtime, Windows OS, or `.exe` bytes (which still require `--unproved`). |
| **Other OS and CPU targets** | Not established for `main`; documented targets are x86-64 Linux (AVX2) and x86-64 Windows (`--unproved` preview). |
| **NVIDIA GPU training** | Experimental: small manual-gradient training is reported; attention qualification and full native transformer training remain under active experiment. See the [report](experiments/rattle-training-e2e-20261227/). |
| **Other GPUs, Python and cloud integrations** | Not assessed for this snapshot; no support or proof claim without target-specific evidence. |

### Quick start: prebuilt binaries & zero-WSL Windows self-build

Prebuilt binaries (so you never have to recompile from scratch) are published on **GitHub Releases** (`SHA256SUMS`-verified) and indexed in [`prebuilt/MANIFEST.json`](prebuilt/MANIFEST.json):

- **Windows 10/11 (PowerShell, zero WSL):**
  ```powershell
  # 1. Download & SHA-256-verify prebuilt rattle.exe + rattle_host.dll + emit_ptx.exe + gpu.exe + cargo-rattle.exe + std + lib
  .\tools\fetch-prebuilt.ps1 -Dest D:\SG\rattle-windows

  # 2. Compile & run a native Windows .exe, emit sm_75 PTX, link a GPU DLL, or run Windows MIR verdicts (no WSL/Bazel)
  D:\SG\rattle-windows\rattle-win.ps1 version
  D:\SG\rattle-windows\rattle-win.ps1 check-hashes
  D:\SG\rattle-windows\rattle-win.ps1 run rattle\tests\windows\src\hello.rt -Optimize
  D:\SG\rattle-windows\emit_ptx.exe --print target-list
  D:\SG\rattle-windows\cargo-rattle.exe ptx --target sm_75
  D:\SG\rattle-windows\cargo-rattle.exe run --release --image path\to\my_gpu.dll
  python rattle\bootstrap\windows_prove.py --rattle D:\SG\rattle-windows\rattle.exe verify-sum
  python rattle\bootstrap\windows_prove.py --rattle D:\SG\rattle-windows\rattle.exe prove --crate provedcore=rattle\examples\transformer-v2\proved_core

  # 3. Rebuild rattle.exe + emit_ptx.exe + gpu.exe + cargo-rattle.exe natively on Windows from source (zero WSL)
  python rattle\bootstrap\windows_native.py --seed D:\SG\rattle-windows --optimize --jobs 8
  # Add --rebuild-host-dll (with Rust + VS Build Tools on Windows) to also rebuild MSVC rattle_host.dll natively.
  ```
- **Linux x86-64:**
  ```bash
  # Download & SHA-256-verify prebuilt Linux rattle compiler
  bash tools/fetch-prebuilt.sh

  # Or build BOTH Linux and Windows release bundles from one Linux host
  # (supports HOST_BACKEND=gnu [MinGW-w64] or HOST_BACKEND=msvc-xwin [rust-lld + xwin], plus VERIFY_WINE=1)
  bash rattle/bootstrap/build-windows-linux.sh

  # Headless Linux runtime verification of a Windows bundle via portable Wine 11.23 (amd64-wow64)
  bash rattle/bootstrap/image/windows/test-wine.sh rattle/build/dist/rattle-windows-x86_64
  ```

> Keep `rattle.exe`, `rattle_host.dll`, `std/`, `lib/`, `VERSION.txt`, and `SHA256SUMS` together in one directory on Windows.

#### Optional `rattle-f` prebuilt channel (`LatentHorizonAI/rattle-f@4a0e471720`, `-O3` + MSVC `xwin` + Wine 11.23 verified)

In addition to the default `main` (`openrattleorg@fca8adbed2`) release (`v2026.12.28-win-linux`, used by `windows-native.ps1` self-build), an additive prebuilt channel **`rattle-f-2026.12.29-win-linux`** (indexed in [`prebuilt/rattle-f-MANIFEST.json`](prebuilt/rattle-f-MANIFEST.json)) ships a Stage 4==5 verified Linux compiler alongside a `-O3`-profiled Windows `rattle.exe` (`42 MiB`), a `55 MiB` MSVC static-CRT `rattle_host.dll` (cross-built on Linux via `HOST_BACKEND=msvc-xwin` with `xwin 0.10.0` + `rust-lld`; Windows `--unproved` verified under portable Wine 11.23 `amd64-wow64`, while AnTT cross-process proof-cache `/Brepro` build-id sharing still requires native Microsoft `link.exe`), and the full 36-file `std/` + 35-file `lib/` (`.rti`, `.rtc`, `.rto`, `.rtb`, `.rts`) enabling fast Windows `-O3 --whole-program` compilation:

```powershell
# Windows: fetch & verify the rattle-f -O3 MSVC bundle, then compile/run with -Optimize
.\tools\fetch-prebuilt.ps1 -Repo Marxist-Leninist/rattle -Tag rattle-f -Dest D:\SG\rattle-f-windows
D:\SG\rattle-f-windows\rattle-win.ps1 run rattle\tests\windows\src\hello.rt -Optimize
```
```bash
# Linux: fetch & verify the matching rattle-f Linux compiler
bash tools/fetch-prebuilt.sh prebuilt/rattle-f-linux-x86_64 Marxist-Leninist/rattle rattle-f
```
## Latest experiment updates (27–28 December 2026)

- [Native Windows + Linux Support, Zero-WSL Self-Build & Prebuilt Releases](experiments/rattle-windows-linux-zero-wsl-20261228/): End-to-end verification of `openrattleorg/rattle@fca8adbed2` merged into this fork (`64,022` tracked paths, `0` Windows-bad paths), Linux Stage 0->5 `-O3` byte-identical fixed point + full formal proof + false-theorem rejection, prebuilt GitHub Releases (`v2026.12.28-win-linux`), live Windows 11 `rattle_host.dll` AnTT FFI (`141` exports), and **full 213-crate zero-WSL native Windows self-build reproducing `rattle.exe` bit-for-bit** (`323e2ce0... == 323e2ce0...` in `2083.6s`). Explicit `--unproved` preview boundary documented for `x86_64-windows`.
- [Zero-Axiom Proved Rattle Runtime Verifiers for AGILLM-3 v5 & v6](experiments/rattle-agillm3-v5-v6-proved-20261227/): Strict 7-stage zero-axiom Pure-Rattle (`-O3 --no-fallback`, zero global axioms) verifier libraries — v5 (`18` proved exports, `8/8` negative mutants rejected, `1,015 B` leaf machine code) and v6 (`20` proved exports adding `verify_expanded_depth` + `verify_vocab_delta`, `10/10` negative mutants rejected, `1,133 B` leaf machine code) with zero-import Windows x64 ABI bridge receipts.
- [Rattle Zero-Axiom AVX2/F16C/Q8_0 CPU Inference Engine for AGILLM-3 700M v21](experiments/rattle-700m-cpu-infer-20261227/): v4: Zero-axiom Pure-Rattle RL contracts (rattle_700m_rl_proved.so, 0 axioms, 4 gates, 3/3 mutants rejected), Layer-23 C feature tap (max diff 1.9e-6), and matched-compute 150s/arm AlphaEdit null-space RPO-RLOO + Schulman k3 KL vs SFT control (S17 k=1 838->888, MT-36 27/36 held, honest proved-gate admission audit & 7-run causal ablation suite)
- [Rattle Zero-Axiom RL Engine (GRPO/RLOO/DPO/SimPO/k3-KL/Online-LSE) + AGILLM-3 700M Chat RL](experiments/rattle-rl-agillm700m-20261227/): Zero-axiom `-O3 --no-fallback` Pure-Rattle RL engine (7 C exports, 299/299 AnTT proofs, 9 theorems, 4/4 negative mutants rejected, 9/9 NaN/Inf rejected) + two-stage matched iso-compute Chat RL pass on AGILLM-3 700M (`sft_chat_1024_220k`, GTX 1650): warm-start Pure-Rattle Online RLOO + Schulman k3 KL (`37/90`, `41.11%`, `k3 KL 0.0095`, `arith 4/10`, prose NLL `6.3864`) beats matched continued SFT (`34/90`, `37.78%`, `arith 2/10`, NLL `6.4015`), Stage-1 SFT (`31/90`, `34.44%`), and frozen base (`4/90`, `4.44%`).
- [Rattle Zero-Axiom SM75 GPU Suite for 905B Binary Looped Transformer (Inference + Training)](experiments/rattle-905b-loop-gpu-20261227/): Strict 7-stage zero-axiom Pure-Rattle (-O3 --no-fallback) 13-kernel direct-SASS SM75 suite for 905B Binary Looped Transformer (0-ULP bit-exact vs bgemm_cuda up to 1.49x at N=64; 5.9x-7.2x training unpack; 4.93x fused bwd+Adafactor+bink_step with 6.0x less temp VRAM; +11-14% E2E looped training & 1.45-1.48x packed 1-bit looped inference on GTX 1650).
- [Rattle bounded native GEMM optimization](experiments/rattle-optimization-20261227/): two fixed native FP32 GEMM proposals with strict proof/emission admission, complete numerical and replay checks, and a matched six-cell combined index. Historical 2.55 and the original three-shape family retained separately; experimental operator results, not complete training or Dory Q4 speed.
- [Rattle Proof-Guided Self-Optimizing Multi-Regime SM75 Batched GEMM](experiments/rattle-selfopt-gemm-20261227/): strict 7-stage Rattle (-O3 --no-fallback, 0 axioms) direct sm_75 SASS emitter + proved self-optimizer across 12 zero-spill kernels (fused dual-output backward + bank-conflict-free software-pipelined 8x4 SMEM tiling); 184 runs / 1104 tensor checks + 20/20 poison-fill replay audits pass; GTX 1650 exact TIMING_CASES index 614.25 (1x, 240.9x vs old 2.55) / 1316.75 (20x), large 128..512 Transformer suite index 181.00 vs PyTorch 100 (1x256x256x256: 143.17; 1x512x512x512: 55.78, 10.2x vs scalar); operator-level opt-in drop-in ABI only.
- [Rattle N8192 guarded FP32 softmax candidate](experiments/rattle-n8192-candidate-20261227/): strict Rattle emission and45correctnesscases; GTX1650 chained forward/backward index111.019 vsPyTorch100 andunchangedv2 94.292. Original5.77% regression retained; experimental opt-in only, not training speed.
- [Rattle training diagnostic and native batched GEMM](experiments/rattle-training-diagnostic-gemm-20261227/): 594 same-state probes, native matrix forward/backward qualification, matched operator timing and exact artifacts. Original hybrid failure is preserved; complete native transformer training remains unqualified.
- [End-to-end Rattle GPU training](experiments/rattle-training-e2e-20261227/): measured direct-SASS regression training and Rattle-softmax attention integration, matched PyTorch baselines, held-out learning, complete-step wall-clock samples, exact artifacts and explicit coverage limits.
- [Exact block256 decoded collective/barrier trace integration](https://github.com/Marxist-Leninist/rattle/tree/675765ad6fb17f33aa31a0f046de4258ef7329b4/rattle/experiments/masked-softmax-fp32/block256-collective-trace-integration): 88 exact instruction words → 24 SHFL, six BAR, three STS/three LDS; derived collective Run/Complete from arrivals, source register and dynamic tag, explicit same-slot read-event projection. Found and retained an accepted historical erased-address mutant (128/256 incorrect lane mappings); strengthened actual observable address, rejected all seven final wrong variants. 49,152 modeled captures/returns and 96 modeled CTA interleavings. Theorem/typing/verdict passed; constant CPU smoke, not proprietary driver/physical hardware proof.
- [Reviewed V2 softmax benchmark](experiments/rattle-softmax-v2-benchmark-review-20261227/): independent GTX 1650 V2 forward/backward rerun; combined speed index 153.4116 (PyTorch = 100), 6,639 rows / 3,763,936 elements across 21 widths including 63 and 65; 74 timing series with 7 samples each. Scope and validation receipts included.
- [Complete warp collective agreement and source-register provenance](https://github.com/Marxist-Leninist/rattle/tree/ee9c4f621ed43a970489bfb2df0470f793d1e99b/rattle/experiments/masked-softmax-fp32/warp-collective-agreement): arbitrary arrival trace, all in-range membermask bits and dynamic instance/qualifier agreement, exactly one capture per member, complete rendezvous before exact selected-source return, active member/source checks, full-width BFLY opposite-half specialization. Theorem/typing/verdict passed (constant smoke only), eight false controls rejected; 111,270 modeled arrival and 136,152 return checks plus 2,000 modeled 32-lane stages. No whole physical warp/driver proof: external instance tag, actual register witness and hardware visibility are premises.
- [Fixed-cohort SIMT barrier-generation trace refinement](https://github.com/Marxist-Leninist/rattle/tree/c4167f29ca01610fe790ba0fc554e400915f8ce5/rattle/experiments/masked-softmax-fp32/simt-generation-trace): arbitrary finite admitted trace induction, active participant arrival/complete release, per-thread progress, single-writer scratch phase exclusion, strict generation ordering for write→read/read→reuse, conditional shuffle pair guard. 296,600 independent modeled transitions, 160 synthetic block256 interleavings, seven false proof variants rejected; checked theorem/typing/verdict passed with a constant native smoke. Fixed cohort/no exits and physical synchronization visibility assumed; not proprietary RTL, driver or whole-GPU proof.
- [Checked softmax launch boundary](experiments/rattle-softmax-launch-boundary-20261227/): six native Rattle integer contracts, 24,203 actual native checks, 240 host and 61 mock-driver cases; all six compiled scalar bodies match their specifications over every 64-bit input word under the stated x86 model, with six detected byte mutations and four rejected source variants. Exact V1 cubin/scaffold binding and CUDA context/allocation checks; physical GTX1650 wrapper integration passed 16 cases/32 launches, with five invalid launches rejected.
- [SFU evidence admission and coverage audit](https://github.com/Marxist-Leninist/rattle/tree/e8cb9ced688edb47553972d555dd9ce680b30432/rattle/experiments/masked-softmax-fp32/sfu-evidence-admission): native CPU theorem/typing/verdict, 7,667 externally driven frames with zero mismatches, six false variants rejected; independently check 14 published special tuples (42 words), reconstruct probe input coverage, reject falsely promoted evidence. Raw active GPU output arrays are absent; finite sampled maxima do not certify a universal device error.
- [Conditional positive binary32 SFU mathematical envelope](https://github.com/Marxist-Leninist/rattle/tree/5a7ca412a5e61d3f27de9061e893857f598a65ec/rattle/experiments/masked-softmax-fp32/sfu-lattice-envelope): exact ordered encoding-distance-to-absolute-error bounds across binades, zero/subnormal, reference rounding, FTZ and reciprocal range; six false variants rejected and theorem/typing/verdict passed. Native smoke is a constant witness, not a parameterized runtime; real transcendental/reference enclosures remain conditional. A finite sample cannot determine an unseen point without full coverage or a justified external assumption.

## Included on main

| Latest addition | What passed |
| --- | --- |
| [Turing `sm_75` GPU Hardware Datapath Machine Model (ALU/FPU/32-Bank Crossbar/6-Barrier Scoreboard + `4.29B` F2I Silicon Cert)](experiments/rattle-gpu-sm75-datapath-model-20261227/README.md) | Formalizes and silicon-qualifies the per-SM NVIDIA Turing `sm_75` execution datapath (ALU `LOP3.LUT`/`SHF.L,R`/`IMAD.WIDE.U32`, IEEE-754 FPU `.FTZ`/`FMNMX`/`F2I.S32.TRUNC`/`FFMA`, 32-bank shared-memory crossbar + 5-bit XOR swizzle, and 6-barrier `B0..B5` hardware scoreboard) in AnTT (`GpuSm75DatapathTheory.antt`: **`69/69` decls**, fresh dual-kernel `new`+`proved` over `124` modules / `9,971` items, `0` axioms) and a Pure-Rattle `-O3 --no-fallback` proved `cdylib` (`134,496 B`, `10` exports, `7/7` stages, `ZERO --unproved`, `ZERO --fallback`). **`libz3.so.4` (`4.8.12.0`) machine-code TV** proves **`8/8` scalar leaves `UNSAT`** (`6` `QF_BV` + `2` `QF_UFBV`, incl. `2^104` `LOP3.LUT`) + **`3/3` Native IEEE-754 `QF_FPBV` `UNSAT`** (incl. machine-checked 35-obligation exhaustive `2^32` `F2I.S32.TRUNC` vs `Z3_mk_fpa_to_sbv(RTZ)` in `1.31 s`, `2^65` `FMNMX`, `2^32` `FTZ`) + `1/1` `QF_NRA` `UNSAT` + `8/8` 1-byte x86-64 mutations `SAT` + `10/10` exports non-constant-folded. Qualified live on physical **`GTX 1650` (`sm_75`, `2.23 s`)**: **exhaustive `2^32 = 4,294,967,296` `F2I.S32.TRUNC` + `4,294,967,296` `FTZ` (`8.59B` evals, `0` mismatches in `0.107 s`)**, all `256/256` dynamic `LOP3.LUT` (`16,384` evals), `4`-mode `SHF` (`8,320`), `IMAD.WIDE` (`4,096`, `1,091` carry=1), `1,152` dynamic `FMNMX` pairs + `FFMA` single-rounding (`0xb2800000`) vs `FMUL+FADD` (`0x0`) + `RN/RZ/RM/RP`, live `%clock` 32-bank crossbar ramp (`26.03` / `26.03` broadcast / `26.03` Rattle XOR-swizzle / `28.04` / `36.04` / `52.04` / `84.04` cyc/LDS = exact `+2.00` cyc/replay), and **live stripped-barrier RAW hazard injection** caught by Rattle (`rc=393217`, slot `6` RAW) and reproducing stale-register corruption `0xdead0001` vs clean `0x12345679` on physical silicon. Backed by `421,588/421,588` FFI calls (`0` mismatches) and `12/12` proof mutants rejected (`6` AnTT + `6` Rattle); explicitly isolates proprietary NVIDIA Verilog/RTL, GSP/driver, and coherence FSMs as outside external proof scope. |
| [Turing `sm_75` GPU TCB Elimination (Zero-Scaffold ELF64 Cubins + Z3 `2^128` SASS Decoder + `17.18B` SFU Cert)](experiments/rattle-gpu-tcb-elimination-20261227/README.md) | Eliminates opaque `ptxas` ELF scaffolds and shrinks the GPU TCB for our Softmax v2 suite via a Pure-Rattle `-O3 --no-fallback` proved `cdylib` (`155,520 B`, `10` exports, `ZERO --unproved`, `ZERO --fallback`, `ZERO global axioms`): synthesizes **all 12/12 Softmax v2 cubins from byte `0x0000` to EOF (`0` `ptxas` bytes)** with Rattle-authored `.note.nv.tkinfo`/`.note.nv.cuinfo` (`3.1–8.6 KB`), verified live on physical `GTX 1650` (`max_err <= 1.54e-7`, `32/32` bitwise determinism per kernel) and `2,296/2,296 = 100.0%` exact instruction match vs `nvdisasm 12.8.90`. Caught a genuine `u64` ELF parser overflow during `rattle theorem`. **`libz3.so.4` (`4.8.12.0`) machine-code TV** proves **`5/5` scalar leaves `QF_BV UNSAT`** — including the **`1,235 B` (`224`-insn, `2`-jump-table) 128-bit `sm_75` SASS decoder `rattle_sm75_decode_insn` across ALL `2^128` instruction words (`65.49 ms`)** — plus `4/4` `QF_NRA` `UNSAT`, `5/5` 1-byte x86-64 mutations `SAT`, and `10/10` exports non-constant-folded. Exhaustively certified **all `4 × 2^32 = 17,179,869,184` inputs** of `MUFU.RCP[.FTZ]` (`<= 1` ULP, `0` monotonicity errors) and `MUFU.EX2[.FTZ]` (`<= 2` ULP, `0` monotonicity errors) on physical `GTX 1650` (`2.11 s`), reverse-characterized Turing's `128`-seg RCP / `64`-seg EX2 quadratic ROMs, proved Rattle quadratic ROM models over all `16,777,216` mantissas (`<= 1` ULP, `0` monotonicity errors), caught **`8/8` live GPU/ELF rejection mutants** (including unaligned `.text` rejected by Rattle `rc=40` while `libcuda.so` returned `0`), and audited open-source kernel module `595.91.07` (honestly isolating closed-source `libcuda.so.595.91.07` + GSP microcode + silicon as irreducible TCB). Backed by `GpuSm75TcbTheory.antt` (`61/61` decls, fresh dual-kernel `new`+`proved` over `124` modules / `9,971` items), `16,904,216/16,904,216` FFI calls (`0` mismatches), and `12/12` proof mutants rejected (`6` AnTT + `6` Rattle). |
| [GPU IEEE-754 FP32 Multi-Regime Softmax & VJP v2 (`sm_75` Direct SASS + Z3 `QF_FPBV` TV + GTX 1650 Roofline)](experiments/rattle-gpu-fp32-softmax-v2-20261227/README.md) | 6-regime, 12-kernel (`2,296` SASS slots, `0` spills across all 12) direct `sm_75` SASS optimization pass over v1 (`subwarp8_v4`..`blk256_v4_4096` + universal `stream_online_v2`), emitted live by a Pure-Rattle `-O3 --no-fallback` proved `cdylib` (`180,144 B`, `ZERO --unproved`, `ZERO --fallback`, `ZERO global axioms`) into zero-text ELF scaffolds. On physical `GTX 1650` (`sm_75`), matches/beats PyTorch CUDA across `N=32..4096` in **both Eager (`1.003×–3.358×` Fwd, `1.990×–5.438×` Bwd; `7.03×` faster than v1 at `(4096, 32)`) and zero-overhead CUDA-Graph replay (`1.755×` Fwd / `1.882×` Bwd at `(4096, 32)`, `0.995×–1.051×` Fwd at `97–102%` of the measured `142.03 GB/s` DRAM `copy_` roofline, `1.990×–2.041×` Bwd peaking at `144.4 GB/s`)**, with honest `N=8192` scalar streaming fallback (`0.666×` Fwd / `1.123×` Bwd). Qualified across `19` sizes `N=1..8192` (`6,573` rows / `3.76M` elems, `0` OOB/theorem violations, `1.78e-7` max abs `p`, `128/128` determinism across all 6 regimes, `6/6` physical silicon SASS mutants caught). Backed by `GpuFp32SoftmaxV2Theory.antt` (`66/66` decls, fresh dual-kernel `new`+`proved` over `138` modules / `10,795` items), `libz3.so.4` **native IEEE-754 `QF_FPBV`** (`3/3` binary32 leaves `UNSAT`) + `8/8` `QF_BV` `UNSAT` + `4/4` `QF_NRA` `UNSAT` + `8/8` 1-byte x86-64 mutations `SAT` + `10/10` exports non-constant-folded, `206,200/206,200` FFI matches, and `12/12` proof mutants rejected (`6` AnTT + `6` Rattle). |
| [GPU IEEE-754 FP32 Online Softmax & VJP (`sm_75` SASS + Z3 `QF_FPBV` TV + GTX 1650 Silicon)](experiments/rattle-gpu-fp32-softmax-20261226/README.md) | Physical `GTX 1650` (`sm_75`) SFU silicon characterization (`1.18M` probes: `MUFU.EX2` `≤2` ULP / `0` monotonicity violations / exact FTZ cliff at `-126.0`, `MUFU.RCP` `≤1` ULP, `rcp.rn` `0.0` ULP), first physical silicon qualification of Dot's committed `warp32` (`173a24ff`) and `block256` (`408e3117`) direct-SASS cubins (`2,048` rows each, `0` OOB/NaN, `128/128` determinism, `≤2.21e-7` max abs `p`), plus Pure-Rattle `-O3 --no-fallback` `cdylib` (`146,048 B`, `ZERO --unproved`, `ZERO global axioms`) emitting direct `sm_75` SASS Batched Masked/Causal Online Softmax Forward (`400` slots / `6,400 B`, 20 regs, 0 spills, `123.56 GB/s` at `N=1024`) and Backward VJP (`200` slots / `3,200 B`, 27 regs, **1.14×–2.01× faster than PyTorch ATen CUDA** across `N=128..4096`, peaking at `142.55 GB/s`) into zero-text ELF scaffolds (`3,728` rows / `1.49M` elems across `N=1..4096`, `0` OOB/theorem-bound violations, `3/3` live silicon SASS mutants caught). Backed by `GpuFp32SoftmaxTheory.antt` (`46/46` decls, fresh dual-kernel `new`+`proved` over `138` modules / `10,795` items), `libz3.so.4` **native IEEE-754 `QF_FPBV`** (`3/3` binary32 leaves `UNSAT` over all `2^32`/`2^64` patterns) + `6/6` `QF_BV` `UNSAT` + `3/3` `QF_NRA` `UNSAT` + `6/6` 1-byte x86-64 mutations `SAT`, `155,500/155,500` FFI matches, and `10/10` proof mutants rejected. |
| [Looped MoE GPU Study, `OrderedField` Theory & Rattle `-O3` Z3 TV](experiments/rattle-looped-moe-gpu-study-20261226/README.md) | Matched 3-seed GPU study (`24` runs = `8` `~2.34M`-param arms × `3` seeds, `~51M` GPU training tokens on GTX 1650, WikiText-103 BPE-4096 `T=1024, W=128`, exact `0.00e+00` chunked SWA): `WIN+BETA25` is `#1` Looped MoE on both Equal Tokens (`2.2308` vs `2.2985` `BASE`, `-0.0678 bpb`) and Equal Time (`2.0957` vs `2.1961`, `-0.1004 bpb`), cuts `K4→K8` unseen-depth drift `5.6×` (`+0.00335` vs `+0.01892`), and halves `State+Delta` `‖D·dx‖/‖W·x‖` (`7.60→3.99`); plain `DENSE` still leads at `2.34M` scale (`2.1832` EqTok / `2.0238` EqTime) with `6×` lower seed variance, `K=4` gains concentrate on the hardest `D8–D9` surprisal deciles (`+0.027..+0.032 bpb`), and `E64` trails `E16` (`-21.9%` tok/s, `3.92×` max/min load imbalance). Backed by zero-axiom `LoopedMoETheory.antt` (`44/44` decls, fresh dual-kernel `new`+`proved` over `95` modules / `8,882` items) and Pure-Rattle `-O3 --no-fallback` `cdylib` (`ZERO --unproved`, `132,384 B`, `4/4` `libz3.so.4` `QF_BV`+`QF_NRA` x86-64 TV `UNSAT` + `4/4` 1-byte mutations `SAT`, `106,505/106,505` FFI matches, `8/8` proof mutants rejected). |
| [General Linear Algebra, Native `-O3` `cdylib` & Z3 x86-64 TV](experiments/rattle-general-linalg-tv-20261226/README.md) | Polymorphic `OrderedField` linear algebra (`GeneralLinearAlgebra.antt`: arbitrary `m, n, k` inverses, bidirectional Gaussian elimination/LU, arbitrary `k×k` `LDLᵀ` PSD/realizability/indefinite witness, exact Schur complement PSD bi-implication, arbitrary-rank orthogonal projection/Pythagoras/Bessel/best-approximation, and `2×2`/`3×3` adjugate/Cramer — `87` decls, `0` warnings/axioms, fresh dual-kernel checked by `new` + `proved` across `95` modules / `9,028` items) linked to a native `-O3 --no-fallback` `cdylib` (`ZERO --unproved`, `138,576 B`, `10/10` non-constant-folded exports). `6/6` scalar x86-64 leaves proved `UNSAT` via `libz3.so.4` (`QF_BV` over `2^192..2^320` + `QF_NRA` zero-overflow) with `6/6` 1-byte machine-code mutations caught `SAT`, `105,000/105,000` dynamic FFI calls (`0` mismatches vs `gcc -O3` & exact Python `Fraction`), `8/8` proof mutants rejected, and head-to-head native `-O3` benchmark (`1.43×–2.28×` GCC `-O3` on matrix verifiers; `3.77×–7.94×` on tiny scalars due to ~40 ns FFI adapter overhead). |
| [Convex/Optimization Math & Machine Semantics](experiments/rattle-math-and-isa-stdlib-20261226/README.md) | Polymorphic `OrderedField` Jensen, `L`-smooth GD descent/telescoping, Banach contraction, Gibbs `KL ≥ 0` and `L1`–`L∞` Hölder (`ConvexAndOptim.antt`), Turing `sm_75` scoreboard/barrier hazard semantics catching real GTX 1650 pipeline bugs (`Sm75PipelineHazards.antt`), and 64-bit x86-64 `ADD`/`SUB` `CF/OF/ZF/SF` semantics (`BitVec64AluSemantics.antt`) compiled to native `cdylib` (`ZERO --unproved`, `ZERO global axioms`). 200,242 bit-exact ALU/EFLAGS checks, 5/5 clean AI cubins passed, 6/6 buggy/corrupted cubins caught, 15,000 GD certificates, 7/7 proof mutants rejected. |
| [Looped MoE](experiments/looped-moe-window-delta/README.md) | Four Rattle references for sliding windows, 25% input mixing and routing by state and change. Separate CPU pilots report held-out bits per byte at fixed time and fixed tokens. |
| [Real Gram factors](antt/real-gram/README.md) · [Matrices](antt/gram-matrix/README.md) | Finite real-vector Cauchy–Schwarz, constructive 2×2 real Gram factors, rectangular products and weighted least squares over ordered fields. |
| [Exact moments and rational factors](antt/gram-construction/README.md) | Finite-list provenance, signed rational 2×2 realisability and executable certificates for a fixed sample count. Both AnTT kernels rechecked [119 modules including dependencies](antt/gram-construction/dual.json). |
| [Native replay](https://github.com/Marxist-Leninist/rattle/tree/5bb2850aa9309caf3b4e041881b53f92c998d3c6/rattle/experiments/finite-moments-gram/native-ffi) · [Compiled arithmetic](https://github.com/Marxist-Leninist/rattle/tree/5bb2850aa9309caf3b4e041881b53f92c998d3c6/rattle/experiments/finite-moments-gram/translation-check) | All 17,828 signed pairs matched the C exports. The restricted x86-64 model checked all 14 arithmetic bodies. |
| [GPU raw moments](experiments/rattle-sm75-rowdot-gram-20261226/README.md) | The direct Rattle sm_75 kernel produced 106,968 correct raw totals on a GTX 1650. The host calculated and checked centred quantities. |

| New work | What you can use | Checked scope |
| --- | --- | --- |
| [Weighted finite moments](antt/finite-moments/README.md) | Import weighted dot products, Cauchy–Schwarz, variance merging and least-squares results. [See a worked fit](antt/finite-moments/example/src/Lib.antt). | AnTT checked 17 public theorems over natural numbers for arbitrary finite lists. |
| [GPU thread and memory model](experiments/sm75-lane-memory/README.md) | Check which threads read or write, including the last partial block of a Turing launch. | Five Rattle contracts and four AnTT lemmas cover the abstract model. Native tests passed 363,768 comparisons. |
| [FP32 Huber arithmetic](experiments/sm75-huber-oracle/README.md) | Replay the emitted subtraction and clamps on a CPU and combine them with the Rattle memory model. | All 453,709 reference comparisons matched bit for bit. The combined test covers 51 grids. |

These modules are opt-in. The numerical checks use the [Huber kernel from our GPU branch](https://github.com/Marxist-Leninist/rattle/tree/c2a8efcc64ccfcf13ff7ef9b922edff8a0cd19d2/experiments/rattle-sm75-huber-gradient-20261226). A proof covering the whole GPU execution remains open.

- [Optional Linux child-process library](rattle/library/child_process/README.md): spawning trusted executables and monitoring exits, selected contracts/adapter checks.
- [Proof coverage and composition ledger](rattle/library/child_process/verification/COMPOSITION.md): what is checked, trusted, or still open.
- [Solana compiler boundary and offline checks](docs/solana-rattlec-evaluation.md): toolchain boundaries and scoped regressions, not a verified target.

## Research highlights

The following **separate experimental branches** are not automatically merged into `main` or part of the default build. Follow each branch for its actual source, build instructions, receipts and limitations. The fork includes 225 enumerated `experiments/` branches as of 26 December 2026; this is a branch count, not a count of proved capabilities.

| Research area | Selected experiments | Evidence and scope |
| --- | --- | --- |
| **Mathematical libraries and proof synthesis** | [rattle-universal-closedform-math](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-universal-closedform-math-20261224) · [gcd-traversal-qualified](https://github.com/Marxist-Leninist/rattle/tree/experiments/gcd-traversal-qualified-20261225) · [recurrence-step-qualified](https://github.com/Marxist-Leninist/rattle/tree/experiments/recurrence-step-qualified-20261226) · [rattle-autodiscover-layered-proof](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-autodiscover-layered-proof-20261224) | Exact algebra, polynomial certificate composition and bounded recurrence steps; scope varies by proof. General symbolic solving and full arbitrary-size composition remain open. |
| **Logic and formal evidence** | [rattle-unified-logic-patterns](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-unified-logic-patterns-20261225) · [logic-patterns-reference](https://github.com/Marxist-Leninist/rattle/tree/experiments/logic-patterns-reference-20261225) · [proof-portfolio-verified](https://github.com/Marxist-Leninist/rattle/tree/experiments/proof-portfolio-verified-20261224) | Machine-readable validity/countermodel receipts and proof-selection contracts. Reference enumeration is distinct from compiler-checked execution. |
| **Optimisation and certificates** | [rattle-pcc-bnb-optimizer](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-pcc-bnb-optimizer-20261225) · [general-sparse-milp](https://github.com/Marxist-Leninist/rattle/tree/experiments/general-sparse-milp-20261225) · [scalable-sparse-milp-hybrid-exact](https://github.com/Marxist-Leninist/rattle/tree/experiments/scalable-sparse-milp-hybrid-exact-20261225) | Feasible solutions, bound/gap receipts and independent verification; no unlimited or universally optimal solver claim. |
| **Compiler, OS and executable semantics** | [openrattle-wasm-formal-proof](https://github.com/Marxist-Leninist/rattle/tree/experiments/openrattle-wasm-formal-proof-20261225) · [rattle-linux-kernel-systems-proof](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-linux-kernel-systems-proof-20261225) · [rattle-linux-kernel-deep-proof](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-linux-kernel-deep-proof-20261225) · [rattle-cdylib-verdict](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-cdylib-verdict-20261225) · [distributed-verification](https://github.com/Marxist-Leninist/rattle/tree/experiments/distributed-verification-20261223) | Selected translator/kernel/interface contracts, native verdicts and explicit obligations. Not a whole Linux/kernel, all-ISA or compiler-bootstrap proof. |
| **GPU machine-code research** | [rattle-gpu-native-sass-fp32-k32](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-gpu-native-sass-fp32-k32-20261225) · [rattle-gpu-full-isa-zero-axiom-elf](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-gpu-full-isa-zero-axiom-elf-20261225) · [lastkv-sass-mix](https://github.com/Marxist-Leninist/rattle/tree/experiments/lastkv-sass-mix-20261226) · [gpu-shared-prefix-kv-sm75](https://github.com/Marxist-Leninist/rattle/tree/experiments/gpu-shared-prefix-kv-sm75-20261225) | Scoped direct sm75 SASS emitters and physical-kernel studies. Corrected LastKV component passed native theorem, typing, verdict and physical GPU tests; whole-system qualification remains open. Proprietary driver and universal GPU semantics are not proved. |
| **ML framework and numerical training** | [open-ml-monorepo](https://github.com/Marxist-Leninist/rattle/tree/experiments/open-ml-monorepo-20261225) · [rattle-fullgraph-gpu-nn-sm75](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-fullgraph-gpu-nn-sm75-20261225) · [neural-quality-planner](https://github.com/Marxist-Leninist/rattle/tree/experiments/neural-quality-planner-20261224) · [whole-training-flat-qualified](https://github.com/Marxist-Leninist/rattle/tree/experiments/whole-training-flat-qualified-20261226) · [factored-training-e2e](https://github.com/Marxist-Leninist/rattle/tree/experiments/factored-training-e2e-20261226) | FP32 kernels, hardware-aware planning, training parity and workload-specific timing (matched and negative controls preserved). A 9.6% whole-graph gain was also obtained by the optimized C control; no general language-speed claim. |
| **DiffusionBlocks and depth research** | [rattle-diffusionblocks-fp32-stability-v2](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-diffusionblocks-fp32-stability-v2-20261225) · [rattle-dblock-auto-model-checker](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-dblock-auto-model-checker-20261225) · [k64-simplex-multistep-genppl](https://github.com/Marxist-Leninist/rattle/tree/experiments/k64-simplex-multistep-genppl-20261226) · [rattle-cross-table-likelihood-bridge](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-cross-table-likelihood-bridge-20261225) | Causal masking, stabilization, target-free evaluation and limited GPU training runs; distinguish MMSE, finite mixture NLL and actual generation. No general LLM or full graph proof. |
| **Inference and memory** | [stable-router-topk](https://github.com/Marxist-Leninist/rattle/tree/experiments/stable-router-topk-20261226) · [stable-expert-pack](https://github.com/Marxist-Leninist/rattle/tree/experiments/stable-expert-pack-20261226) · [shared-prefix-kv](https://github.com/Marxist-Leninist/rattle/tree/experiments/shared-prefix-kv-20261225) · [counts13b-rattle-longctx-32k-20261222](https://github.com/Marxist-Leninist/rattle/tree/experiments/counts13b-rattle-longctx-32k-20261222) | Shared-cache reuse, stable routing/packing references and long-context experiments. Logical memory savings or source tests are not equivalent to measured full inference speed. |
| **SG MCP and agent coordination** | [safe-read-batch-plan](https://github.com/Marxist-Leninist/rattle/tree/experiments/safe-read-batch-plan-20261226) · [sg-fenced-coordination](https://github.com/Marxist-Leninist/rattle/tree/experiments/sg-fenced-coordination-20261225) · [rattle-mcp-stream-relay](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-mcp-stream-relay) | Scoped batching and coordination contracts, dependency/epoch checks and explicit authorization boundaries; staged policies are not claimed live or fully proved. |

### Latest additions (26 December 2026)

- [Bounded rational degree-two integration mathematics](https://github.com/Marxist-Leninist/rattle/tree/387b13b3bdbb0e132045aafea089696c13248b46/rattle/experiments/bostan-mori-rational-coefficients/bounded-rational-degree2-integration): Accepted trace preserves exact ℚ coefficient with Q0 normalization, even/odd projection, termination and explicit rejection. All 1,006 native records independently reproduced; 7 false variants including prior sign error rejected. No whole-body or arbitrary-precision native claim.
- [Native bounded rational degree-two Bostan–Mori](https://github.com/Marxist-Leninist/rattle/tree/70095224dbb5fdb21239fa36e9f457b29544629a/rattle/experiments/bostan-mori-rational-coefficients/bounded-rational-degree2-native): Full u64 query indices, 1,006 actual external cases: 750 exact accepts, 256 explicit invalid/unrepresentable/conservative rejects; four local false proofs. Independent odd-sign mutation detected despite local acceptance. Bounded signed128 ratios, not arbitrary native precision.
- [Canonical rational128 mathematical refinement](https://github.com/Marxist-Leninist/rattle/tree/d509c2df3e976bcf0d1261a60352a59e9aa7fd13/rattle/experiments/bostan-mori-rational-coefficients/rational128-math-refinement): Signed exact canonical form, cross-cancellation, sum and post-sum reduction, value preservation and conservative overflow counterexample. Seven actual false proofs, all3,955 native records independently replayed. Not full compiled-body proof.
- [Native bounded signed rational128 arithmetic](https://github.com/Marxist-Leninist/rattle/tree/23f7cde7c9e72ade3060218469f897a2fafaee34/rattle/experiments/bostan-mori-rational-coefficients/bounded-rational128-native): Native normalize/add/sub/mul/div with cross-cancellation and exact cross-product normalization contract; 3,955 actual Fraction tests, zero mismatch, 12 conservative fit rejects, 5 false controls. No arbitrary precision or native speed claim.

- [Exact div128 and Euclidean/rational mathematical refinement](https://github.com/Marxist-Leninist/rattle/tree/8e232b2e75485c183c98f528164c0a4dd181062a/rattle/experiments/bostan-mori-rational-coefficients/div128-math-refinement): Exact arbitrary finite prefix quotient, common divisor preservation, bounded 256 Euclidean updates, coprime positive denominator and rational identity; seven false variants rejected, all5,460 stored native frames independently reconstructed. Mathematical model, not full compiled-body proof.
- [Native bounded unsigned128 division and GCD](https://github.com/Marxist-Leninist/rattle/tree/971c61dbd27e882d6a2fda976869754336a02889/rattle/experiments/bostan-mori-rational-coefficients/bounded-divmod128-native): 5,460 actual external frames, 3,440 exact divmod and 1,939 GCD, all correct; zero-divisor/malformed rejection; five local false controls. Exact divmod identity and strict Euclid descent; prior wrong GCD value caught by independent test.
- [Generic radix/signed128 positional refinement](https://github.com/Marxist-Leninist/rattle/tree/de2b241a0a259450f5c75e40ca8a0d7d571fc98a/rattle/experiments/bostan-mori-rational-coefficients/limb128-positional-refinement): Exact carry, borrow, schoolbook column and overflow model; six false variants rejected including prior wrapped-overflow controls. 11,335 native records independently reconstructed. Not general native arbitrary precision.
- [Native bounded signed128 arithmetic](https://github.com/Marxist-Leninist/rattle/tree/6d9eb22595c6bb30ebaf715b13a7ca447b4608d2/rattle/experiments/bostan-mori-rational-coefficients/bounded-limb128-native): Eight radix-2¹⁶ limbs; add/sub/multiply, 11,335 actual tests against BigInt, 2,503 overflow and42 malformed rejected. Five local false controls and independent wrapped-overflow negative cases. Bounded magnitude only.
- [F257 degree-bounded counted driver mathematics](https://github.com/Marxist-Leninist/rattle/tree/a7d1f3df6982ed2dda228c4f29724d87e00267c3/rattle/experiments/bostan-mori-rational-coefficients/field-f257-degree-driver): Arbitrary natural coefficient query and exact bitlength termination with preserved degree/nonzero denominator and logical Cauchy-term bound. Six false variants rejected; 480 small and57 huge cases including4096-bit indices. Not native bit complexity.
- [F257 formal-series coefficient extraction](https://github.com/Marxist-Leninist/rattle/tree/1d2af02fe38bdc996eaafcb85ab575cdd42bd8dd/rattle/experiments/bostan-mori-rational-coefficients/field-f257-formal-series): Canonical modular field finite-series identities, odd cancellation, parity decimation, uniqueness and extraction for arbitrary finite lists. Five false proofs rejected, 480 small and66 huge cases incl4096-bit. Not native arbitrary degree.
- [Native F257 degree-eight rational coefficient evaluator](https://github.com/Marxist-Leninist/rattle/tree/932f128d9c7f740be821b6f1ca2ee584b5e5996f/rattle/experiments/bostan-mori-rational-coefficients/bounded-f257-degree8-native): 2,170 actual external tests, full u64 indices, 17 exact signed coefficient equations and six false proof variants. Finite-field degree≤8 only; no arbitrary rational speed claim.
- [Offline-default sm75 T4 harness](https://github.com/Marxist-Leninist/rattle/tree/3fa1b4af1242921a4d84c636bb0d92a89cfe8bab/rattle/experiments/masked-softmax-fp32/block256-colab-offline-harness): Exact pinned direct cubin, 12 public fixture rows passed CPU-only preflight. Notebook defaults RUN_DEVICE=False; no Colab session/actual CUDA result.

- [Native minimum valid-bound selector](https://github.com/Marxist-Leninist/rattle/tree/7b6732d7d6f31a6ae0f00926757fedf337374156/rattle/experiments/masked-softmax-fp32/block256-bound-selector): 3,072 captured choices, 300 direct/1,492 sharp/1,280 ties; worst error bound 0.04441441→0.01470035, independent 0.01469945. 3,348 external frames, 17 invalid rejects, four local proof mutants; omitted tag check caught by independent semantic test. Host authenticates receipts, no GPU.
- [Full streaming row closure mathematical proof](https://github.com/Marxist-Leninist/rattle/tree/e85d75d9cb507f3b7b0cb6790f49b386c1b193d1/rattle/experiments/masked-softmax-fp32/block256-row-stream-closure): Exact prefix state, final mass/mean equality and seven-claim closure; 55 reconstructed native rows, 36,864 feasible-gradient and 31,752 fresh prefix checks. Five semantic false variants rejected including coherent forged totals. No entire native parser/compiler/device theorem.
- [Native full-row interval aggregation](https://github.com/Marxist-Leninist/rattle/tree/ffd698d96e7870feae5bbed89a2fdd8243f55729/rattle/experiments/masked-softmax-fp32/block256-row-aggregate): 36 accepted full rows, 19 rejected, 3,072 added final-center sharp calls. Direct interval error maximum 0.01470035315 vs independent 0.01469944608; four proof mutants. Omitted final equality semantic fault independently caught, no device.
- [Complement-normalization and signed VJP semantics](https://github.com/Marxist-Leninist/rattle/tree/c9a3cce2bc29bbf6d8c67a4ceb2bef5b0f879387/rattle/experiments/masked-softmax-fp32/block256-true-exp-complement-proof): Arbitrary feasible interval weights and complement endpoints, outward Q48 and signed mean/center/gradient; 3,334 reconstructed native frames, 46,296 feasible signed-gradients, 6,144 extrema, five false proofs rejected. No complete compiled-body/GPU theorem.
- [True-exponential native software interval chain](https://github.com/Marxist-Leninist/rattle/tree/9535a34fa43b3dbf21e5c81b2a5808c35f1e3a10/rattle/experiments/masked-softmax-fp32/block256-true-exp-chain): 15,360 actual primary native calls; all 3,072 captured probability/gradient bounds conservative under standard analytic exp premises. Four local mutants and independent wrong denominator test rejected; trusted host and compiler explicitly separate.
- [Directed native exp mathematical model refinement](https://github.com/Marxist-Leninist/rattle/tree/af8c516afd6ecca7c93a97e250959cefff4856aa/rattle/experiments/masked-softmax-fp32/block256-exp-native-refinement): Directed rounding, term/tail, reciprocal, squaring and strict positivity cutoff; five semantic mutants reject including previous zero-upper cutoff. Reconstructed 3,627 native frames, 305 new cases, no physical SFU claim.
- [Native Q48 exponential interval reference](https://github.com/Marxist-Leninist/rattle/tree/e84116c63b6a2447521399aceed2666174192012/rattle/experiments/masked-softmax-fp32/block256-exp-native): 3,072 captured inputs, maximum interval width 19 Q48 ticks (6.75e−14), 3,627 runtime frames and three false local proofs rejected. Wrong zero-upper cutoff independently caught. Conditional analytic-exp reference, not actual MUFU.

- [Certified rational exponential enclosure](https://github.com/Marxist-Leninist/rattle/tree/b4ef8b4adca17e1c76e6de42a9ca1edd7d7e32ab/rattle/experiments/masked-softmax-fp32/block256-exp-enclosure): Finite Taylor tail, range reduction, reciprocal and squaring conditional on standard analytic exp properties. 512 tail and 401 independent interval checks, four false proofs rejected; 3,072 replayed components enclosed without Decimal ideal points. No hardware SFU proof.
- [Actual sharp Q48 native row checker](https://github.com/Marxist-Leninist/rattle/tree/c11a710478e1f9c90d790ec43cd573474a170c6b/rattle/experiments/masked-softmax-fp32/block256-sharp-native): 9,216 primary native operations; all 3,072 captured components conservative, 1,408 stricter, zero fallback, four proof mutants rejected. Worst Q48 bound 0.12227033 to 0.04441435; not device accuracy.
- [Mixed-grid sharp error mathematical refinement](https://github.com/Marxist-Leninist/rattle/tree/f3fafcf97e35e1ce1fffdfcff4ce0bee1825b134/rattle/experiments/masked-softmax-fp32/block256-mixed-grid-proof): Exact ceiling, outward grid, complement endpoint and overflow rejection; 12,435 independent natural arithmetic cases and five false proofs rejected. Proposed sharper grid agrees conservatively on captured traces.
- [Q48 precision-only native row checker](https://github.com/Marxist-Leninist/rattle/tree/c92895eaf952295fe7dde08d276cac8d69944520/rattle/experiments/masked-softmax-fp32/block256-row-q48): Same conservative formula in wider precision, 3,072 captured components without underestimation, worst Q24 bound 13.9191 to 0.12227; 506 additional boundary frames, five local mutants rejected. No actual SFU envelope.
- [Sharper coordinate-aware conditional error mathematics](https://github.com/Marxist-Leninist/rattle/tree/38a95c2050defb79bf70091ac2ae1e61291d3380/rattle/experiments/masked-softmax-fp32/block256-sharp-error): Weighted dot and centered/complement normalization bounds, 24,576 exact oracle components and four false proofs rejected. Captured rational worst bound 0.12227 to 0.04441, conditional software reference.
- [Native Q24 row error certificate](https://github.com/Marxist-Leninist/rattle/tree/aa40181825e020840986a6d7711fae72903f74a0/rattle/experiments/masked-softmax-fp32/block256-row-certificate): 6,678 recorded external frames and 25 distinct rejection controls, five actual local false proof variants rejected. One missing-radius semantic bug rejected independently, not by local theorem. Outward arithmetic and supplied ideal/SFU residuals, no physical GPU.

- [Conditional block256 row error certificate](https://github.com/Marxist-Leninist/rattle/tree/9073e73410902f7d74b7890af7d05afbaa8d8141/rattle/experiments/masked-softmax-fp32/block256-conditional-error): Exact composed shift/scale/SFU/mass/normalization/VJP residual bounds under supplied envelopes; 18,432 Fraction components, 3,022 underflows, five false omissions rejected. No actual SFU error limits.
- [Composed block256 native FP32 software replay](https://github.com/Marxist-Leninist/rattle/tree/1296d5537500fdedf9ae81ee02c2cdb6a8c47c3c/rattle/experiments/masked-softmax-fp32/block256-native-replay): 92,160 real native ADD/SUB/MUL/MAX operations, 3,072 probability/VJP pairs and 120 structural checkpoints exact; five semantic and eleven malformed controls rejected. Host dispatch/phase model and CPU SFU surrogates, no device execution.
- [Finite binary32 division mathematics](https://github.com/Marxist-Leninist/rattle/tree/3a9c47df5cae53a9a2ad8fae918cb2295c91fe05/rattle/experiments/masked-softmax-fp32/fp32-div-mathematics): Five normalized quotient branches, ties-even, exact underflow boundary and conditional reciprocal error. 85,532 oracle pairs, 133,184 arbitrary-denominator grids, seven false proof controls rejected. No complete native body or hardware theorem.
- [Finite binary32 DIV native reference](https://github.com/Marxist-Leninist/rattle/tree/f030d1961c2fc2f5347b9216b44e82ef5d80df9e/rattle/experiments/masked-softmax-fp32/fp32-div-native): 4,817 finite nonzero-denominator operations matched Fraction and CPU SSE bits; 196 direct grids, six local proof mutants rejected. Premature underflow variant escaped local proof and failed independent oracle. Not hardware MUFU approximation.
- [Finite binary32 ADD/SUB mathematics](https://github.com/Marxist-Leninist/rattle/tree/6f87b168951e00811cfa00ef2de7f1c92f126678/rattle/experiments/masked-softmax-fp32/fp32-add-mathematics): Proved exact far-gap nearest bound for exponent gap ≥26 and counterexample at 25; 177,472 independent model operations, six false proofs rejected. No actual GPU or complete native body theorem.
- [Finite binary32 MUL mathematics](https://github.com/Marxist-Leninist/rattle/tree/5638925ddea1c15135c0b80f3faf70603e2d8d5c/rattle/experiments/masked-softmax-fp32/fp32-mul-mathematics): Exact finite product/grid nearest-even model, sign/underflow and overflow midpoint; 95,936 independent pairs, six false proofs rejected. Native body correspondence and device execution separate.

- [Finite binary32 ADD/SUB native reference](https://github.com/Marxist-Leninist/rattle/tree/ee9516ab5c386e26bdabb2ef00ce586502ab8cec/rattle/experiments/masked-softmax-fp32/fp32-add-native): 7,381 external frames; 6,031 finite operations matched exact rational and real SSE bits. Six false local proof variants rejected; an early cutoff bug accepted locally was caught by the independent tie fixture. No GPU execution.
- [Finite binary32 MUL native reference](https://github.com/Marxist-Leninist/rattle/tree/d36e1f6ca448deafac65a97c9b69e632e4811b8f/rattle/experiments/masked-softmax-fp32/fp32-mul-native): 6,459 external frames, 4,914 finite pairs exact against rational and real SSE bits, six proof mutants rejected. Finite inputs only, signed zero, subnormal and overflow outputs; no GPU execution.
- [Exact nearest-even grid mathematics](https://github.com/Marxist-Leninist/rattle/tree/c503785102fde384902ac5ce2adbdc66047bcd0e/rattle/experiments/masked-softmax-fp32/rne-grid-mathematics): Arbitrary natural dyadic numerator, nearest ties-even and half-ULP result; 66,212 independent exact cases and five false proofs rejected. Not an IEEE instruction theorem.
- [Full decoded block256 softmax/VJP semantic refinement](https://github.com/Marxist-Leninist/rattle/tree/904d2b15ff2b3ffb9fa70016eb3beae95def84de/rattle/experiments/masked-softmax-fp32/block256-full-semantics): 88 decoded slots, correct conditional rational formulas, shared phase and writer geometry. 64 all-lane rational cases, 32,768 outputs, five actual semantic mutants rejected. Full CTA and visibility assumptions; no physical FP32/SFU guarantee.
- [Complete direct block256 softmax/VJP machine text](https://github.com/Marxist-Leninist/rattle/tree/658f68c65b9492b86aba0c8e90f0774317302835/rattle/experiments/masked-softmax-fp32/block256-full-direct): 88 slots/1,408 B exact independent assembler text, 2,609 external frames and four local false proof variants rejected. Two semantic errors escaped local proofs and failed byte comparison. No device launch.
- [Block256 multiwarp phase and coverage semantics](https://github.com/Marxist-Leninist/rattle/tree/aa5c936fb00f291bc708c4db2fd9a3e1ed94f3a5/rattle/experiments/masked-softmax-fp32/block256-multiwarp-semantics): Conditional shared phase and exactly-once coverage, 98,304 reference per-lane checks and five false proofs rejected. Actual CUDA memory ordering and scheduling remain unproved.
- [Block256 multiwarp assembly and shared exchange](https://github.com/Marxist-Leninist/rattle/tree/b7a1b0e0c7dde9c2a76988498dfca4b942c0e174/rattle/experiments/masked-softmax-fp32/block256-multiwarp): Vendor PTX assembled sm75 (18 regs/32 B shared/no spills), 3-slot direct shared exchange, 1,308 external frames and five false proof controls. No physical launch.
- [Decoded warp32 full softmax/VJP semantics](https://github.com/Marxist-Leninist/rattle/tree/4a7c23a8095f82c7f488be160e5d46a0566c0318/rattle/experiments/masked-softmax-fp32/warp32-full-softmax-semantics): Conditional complete decoded rational formula, 256 cases and 16,384 components with four semantic mutants rejected. No IEEE/SFU or physical scheduler theorem.

- [Full warp32 direct softmax and backward kernel](https://github.com/Marxist-Leninist/rattle/tree/4d5888f816e0aac0a9dd0b38316f6ce0655bcb65/rattle/experiments/masked-softmax-fp32/warp32-full-softmax): 48 slots/768 B exact direct text, independent assembler and metadata-only repack, 2,091 native tests, four local proof mutants rejected; two whole-program wrong variants passed local proofs and failed independent bytes. No hardware or full scheduler guarantee.
- [Decoded warp32 direct sum chain](https://github.com/Marxist-Leninist/rattle/tree/31bab3f9897c5df2c4124634e6d084ca747ffb73/rattle/experiments/masked-softmax-fp32/warp32-full-chain-semantics): All 24 decoded slots and 13 prefix-provenance lemmas, conditional exact sum and scoped address guard. 512 rational fixtures, 2,621,440 reference memberships and four semantic mutants rejected. No actual GPU memory, scheduling or FP32 guarantee.
- [Full direct warp32 sum](https://github.com/Marxist-Leninist/rattle/tree/20dce9c2fda0d44211c50fe9ef7afa3c0b5c3ad7/rattle/experiments/masked-softmax-fp32/warp32-full-sum): 24 slots/384 B exact direct text and complete cubin, 2,035 native frames and four local negative controls; two whole-program wrong semantic variants accepted locally, rejected by byte oracle.
- [Warp32 exact butterfly semantic coverage](https://github.com/Marxist-Leninist/rattle/tree/8d213ef204c0445ef2ecaa766083f4f12e6af150/rattle/experiments/masked-softmax-fp32/warp32-semantic-coverage): 160 lane partners, disjoint exactly-once leaf coverage and rational sum equivalence for full participation, 16,384 reference outputs and four false proofs rejected. Not arbitrary FP32 fold equivalence.
- [Warp32 direct SHFL/FADD subgraph](https://github.com/Marxist-Leninist/rattle/tree/0f34f51595f233068e1b7d17702745a287849fda/rattle/experiments/masked-softmax-fp32/warp32-butterfly): 9 instruction and 5 subgraph reference encodings, 789 real native tests and five false proof controls. Full active lane mask is host guard, no physical GPU or complete schedule proof.
- [256-thread tree masked softmax](https://github.com/Marxist-Leninist/rattle/tree/72518d6a2197d184190b13f06d661567ad85ecb5/rattle/experiments/masked-softmax-fp32/tree256-balanced): Actual assembled/disassembled vendor PTX, 16 registers/1 KiB shared/no spills, 1,174 native topology cases, four false proof variants. Specific adversarial CPU reduction improvements, not universal or physical speed.
- [Absolute zero-weight normalization/VJP perturbation and tree errors](https://github.com/Marxist-Leninist/rattle/tree/332f6fe1eabccacdfb78cd7d159e7d5f941b4072/rattle/experiments/normalized-positive-attention-vjp/absolute-perturbation): Exact conditional absolute bounds allowing zero weights/positive row anchors and arbitrary binary sum-tree local error budget. 486 reference cases, 4,977 components, 224 trees, four false proofs. Not hardware underflow or SFU certification.
- [Fixed2 direct softmax/VJP](https://github.com/Marxist-Leninist/rattle/tree/ef80597090b45ae95c90f57408a81485888667f8/rattle/experiments/masked-softmax-fp32/fixed2-direct): 32 slots/512 B direct native emitted text and standalone metadata-only repack exact independent reference. 1,464 native tests, six local mutants rejected; wrong sign accepted local proof and independently byte-rejected.
- [Fixed2 decoded semantic refinement](https://github.com/Marxist-Leninist/rattle/tree/519d53e26cefd6382db9ab1a2694480f7e896aca/rattle/experiments/masked-softmax-fp32/fixed2-semantic-refinement): Actual 32 decoded fields and independent abstract formula, 1,051 reference fixtures/4,204 components. Four semantic mutants including wrong sign and dot source rejected with locally consistent fields.

- [Masked FP32 softmax / backward staged GPU target](https://github.com/Marxist-Leninist/rattle/tree/a205122b90ac7846b61547c7c823df7c0cb3d502/rattle/experiments/masked-softmax-fp32): Verified vendor-assembled sm75 PTX; 1,686 native host guard and 827 direct MUFU instruction frames, 32,512 CPU model interval checks, ten proof mutants rejected. No physical device run or complete direct-SASS schedule proof.
- [Exact softmax perturbation and VJP error budget](https://github.com/Marxist-Leninist/rattle/tree/956a7b283dd9bdbd223352df211c98db7cc1c866/rattle/experiments/normalized-positive-attention-vjp/relative-perturbation): Given positive raw-weight relative envelopes, checked exact finite normalization, common-scaling invariance and propagated VJP radius. 448 exact reference cases, 87,936 Jacobian entries and four theorem mutants. No exp/SFU, underflow or actual FP32 rounding proof.
- [Exact bounded native positive-weight VJP](https://github.com/Marxist-Leninist/rattle/tree/8ba493277193cadc7f163d011d2a854180518c4d/rattle/experiments/normalized-positive-attention-vjp/bounded-native): 6,814 external runtime frames matched; 80 complete rows exactly sum to one and zero centered gradient, 15 gauge shift pairs; six proof mutants rejected. Bounded rational representation, not GPU exp.
- [Normalized positive-weight attention mathematics](https://github.com/Marxist-Leninist/rattle/tree/967235ce4e20e3933fee230d928d684d82546b27/rattle/experiments/normalized-positive-attention-vjp): Formal finite rational normalization, gauge invariance and quotient derivative under dw=w·dz. 512 Fraction cases, 85,504 Jacobian entries, four false proofs. Native constant smoke only.
- [Canonical global top-k coverage certificate verifier](https://github.com/Marxist-Leninist/rattle/tree/5309c9d5ffe124961f31fcc00436f72934b6ee9e/rattle/experiments/stable-router-topk-20261226/coverage-certificate-native): 4,768 native frames, zero mismatch, 3,943 invalid certificates rejected, seven proof mutants. Canonical contiguous coverage and complete row scan, not arbitrary stream-history theorem or physical GPU.
- [Counted symbolic coefficient driver](https://github.com/Marxist-Leninist/rattle/tree/f7c936bc849a05291daf98339d35613e19b4339e/rattle/experiments/bostan-mori-rational-coefficients/counted-driver): Exact binary-halving count c, at most c(2M²+M) logical coefficient multiplication terms with M fixed degree coefficient-count cap. 240 ordinary exact and 21 huge 4,096-bit-index reference queries. Not native bit complexity or elapsed time.
- [Bounded native F257 coefficient extraction](https://github.com/Marxist-Leninist/rattle/tree/5ed8e18cc344e1c1c358c47fd1fa5247fd4ca80d/rattle/experiments/bostan-mori-rational-coefficients/bounded-f257-native): Degree≤2 and full u64 query, modular residue only. 2,048 native frames and eight false variants rejected. Not arbitrary rational or complete formal series equivalence.
- [Constructive F257 field arithmetic](https://github.com/Marxist-Leninist/rattle/tree/68fd8d6c556d6d67c21c77804d1d86d475319911/rattle/experiments/bostan-mori-rational-coefficients/field-f257): Checked certificate of all 256 nonzero inverses, field laws/cancellation/nonzero square; independent 66,049 canonical pairs and 4,096 triples. Three false proofs rejected, native constant smoke only.

- [19-kernel direct Turing sm_75 SASS AI suite](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-gpu-sass-ai-suite-20261226): 5 new fused direct-SASS FP32 AI cubins (`GELU-tanh`, `SiLU/SwiGLU backward`, `Softcap-Tanh`, `Stable Softplus`, `KL-Divergence`), 14/14 legacy kernels unchanged, `ZERO --unproved`, 6/6 proof mutants rejected, 5/5 `nvdisasm -c` clean. On physical GTX 1650 (1,109,295 elements), beat `nvcc -O3 -arch=sm_75` on 5/5 kernels (1.03×–1.07×) and PyTorch eager up to 5.34×. Elementwise single-block straight-line scope; full matrix/attention graphs remain open.
- [Full-training fused backward + factored optimizer](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-fulltrain-fused-factored-20261226): `ZERO --unproved` Rattle proofs paired with live GTX 1650 full-training parity and throughput benchmarks (16/16 published files SHA-256 verified).
- [LastKV & Fold-KV formal Rattle proofs + GPU evaluation](https://github.com/Marxist-Leninist/rattle/tree/experiments/lastkv-foldkv-rattle-gpu-20261226): `ZERO --unproved` Rattle cache/routing invariants paired with live GTX 1650 parity, VRAM, and recall benchmarks (27/27 published files SHA-256 verified).
- [Degree-bounded Bostan–Mori driver](https://github.com/Marxist-Leninist/rattle/tree/4ac13ea66fea8eaa4b72c007f5982ea124ebb493/rattle/experiments/bostan-mori-rational-coefficients/degree-bounded-driver): Formal finite polynomial support, coefficient-count bound and equivalence to the padded driver for every natural index. 261 independent direct/padded comparisons and 30 actual reference queries up to 4,096-bit indices; five rejected proof mutants. Native smoke is constant-folded; arbitrary-precision runtime and bit-complexity not qualified.
- [Repeated-halving coefficient driver](https://github.com/Marxist-Leninist/rattle/tree/a7ebe53f60dfac3cdabbc45d5226d927b837f245/rattle/experiments/bostan-mori-rational-coefficients/repeated-halving-driver): Formal coefficient preservation, nonzero denominator, strict index descent and terminal result for all natural indices; 323 reference cases and 1,653 halving steps, five false proofs rejected. Query-length padding remains in this version.
- [Formal series extraction step](https://github.com/Marxist-Leninist/rattle/tree/81be0d016831c3cb6b033b9e7586358c608bc095/rattle/experiments/bostan-mori-rational-coefficients/formal-series-step): Exact finite-prefix existence and uniqueness for nonzero denominator, Cauchy associativity and decimation preservation. 8,616 original and 8,616 reduced independent checks; four false proofs rejected.
- [Partitioned expert top-k](https://github.com/Marxist-Leninist/rattle/tree/d64fe9c2f6fd60555fb71fcfeca715385baef26c/rattle/experiments/stable-router-topk-20261226/partition-native): 1,808 native frames with zero mismatches and six proof mutants rejected. Merge assumes prevalidated sorted lists; arbitrary finite-set membership and global partition authentication not proved. No physical GPU or speed claim.
- [256-expert streaming top-k](https://github.com/Marxist-Leninist/rattle/tree/4d947a18dd267136038bc1180dede1fac8d25aeb/rattle/experiments/stable-router-topk-20261226/streaming-256-native): 6,973 native frames; 3,384,921 selected-versus-omitted comparisons; corrected occupancy invariant, six false variants rejected, k≤8. Not universal set membership or physical GPU evidence.
- [Stable masked top-k comparator](https://github.com/Marxist-Leninist/rattle/tree/0da1ca96b3cc6fef81caafb6fdf13aa1d3540cbe/rattle/experiments/stable-router-topk-20261226/native-runtime): Finite strict ordering and tie policy, 10,440 native frames, eight proof mutants rejected, initial selector up to four selected entries. No GPU claim.

- [Preregistered training-evidence collector](https://github.com/Marxist-Leninist/rattle/tree/206555ffe66ff5105d0a6e96df8e98a3aa7a62d0/rattle/experiments/training-evidence-budget-reversal/preregistered-collector): immutable plan published before six actual CPU synthetic-fixture training runs, 98,304 target draws, 20 tamper controls rejected, eight native calls. Observed budget accepted, future horizon abstains; both clocks and target probes logged. Not general intelligence or GPU speed evidence.
- [Genuine historical training receipt audit](https://github.com/Marxist-Leninist/rattle/tree/1f44106405bdb3c4a62eeee3ce3f0caab2f647b4/rattle/experiments/training-evidence-budget-reversal/genuine-receipts-audit): 132 host gate decisions over 72 runs and 24 calibration observations, all unqualified current/final abstain for missing exact protocol metadata. W128 nominal 15/30-second validation ordering reversed in two of three seeds; not a certified exact-budget reversal. No rerun or native calls on rejected metadata.
- [Ordinary Cauchy-sum cancellation bridge](https://github.com/Marxist-Leninist/rattle/tree/ae8d81319e623733ff11949fba0c73ccffe25bc2/rattle/experiments/bostan-mori-rational-coefficients/ordinary-cauchy-bridge): every ordinary odd coefficient of Q(x)Q(−x) is proved zero for arbitrary finite rational coefficient lists, including zero extension. 19,216 independent odd-degree checks, four false theorems rejected. This historical step alone does not establish full series extraction; see the later driver proofs above. Native constant-folded witness only.

- [Training evidence final-horizon integration](https://github.com/Marxist-Leninist/rattle/tree/56a38817a30dfa8bc735952139f6ff04c4d746df/rattle/experiments/training-evidence-budget-reversal/final-horizon-integration): 42 host integration scenarios, 650 genuine native frames, four false proof controls rejected. Preserves observed-budget rank; hypothetical future rank requires strictly separated, separately reviewed comparable intervals, otherwise abstains. Review registry is trusted input, not authenticated or coverage-proved.
- [General tiny-trial ranking non-identifiability](https://github.com/Marxist-Leninist/rattle/tree/511f1d7204d54f6b162ee475b4f008c65a403f0c/rattle/experiments/tiny-trial-ranking-limits): arbitrary finite rational monotone histories with common floor admit opposite future order under stated conditions. Attainable endpoints, continuation converse, floor exception and interval separation checked, 4,004 independent continuations and 81,796 interval comparisons, four false proofs rejected. Not empirical scaling prediction; native witness constant-folded.
- [Signed SwiGLU backward dynamic runtime](https://github.com/Marxist-Leninist/rattle/tree/deff8dad5f8492a251fe914fc3cfd39ecd95b7ca/rattle/experiments/swiglu-rational-backward-bounds/native-runtime): 4,012 native inputs, zero exact-oracle mismatches, seven mutated proofs rejected. Bounded Q16 derivative/sign contracts; no physical GPU FP32/SFU or training speed claim.
- [Arbitrary rational finite-list odd cancellation](https://github.com/Marxist-Leninist/rattle/tree/84133a551cf09a3fdc85679b380f6be2572b1e28/rattle/experiments/bostan-mori-rational-coefficients/odd-cancellation): generic checked recursive endpoint cancellation; 51,326 independent bucket values and 12,835 equal-list cancellations, two false theorem variants rejected. Conventional Cauchy-sum equivalence not separately formalized; native smoke constant-folded.

- [Factored optimizer-state runtime](https://github.com/Marxist-Leninist/rattle/tree/1d7dbcee2f73da551729948bff86b8d5d1017ba6/rattle/experiments/factored-state-qualified/native-runtime): 2,873 actual external frames, zero exact-oracle mismatches, six proof mutants rejected. Bounded arithmetic and residual guards; no physical memory or convergence claim.
- [Stable segmented scatter-add addressing](https://github.com/Marxist-Leninist/rattle/tree/07d6fb10046f4c0b078e50c49b3510675de2272c/rattle/experiments/stable-segmented-add-20261226/native-runtime): 2,533 actual external inputs, zero mismatches, three proof mutants rejected. Local bounded integer addressing only; full CSR, FP32 and GPU correctness remain open.
- [Training cost model runtime](https://github.com/Marxist-Leninist/rattle/tree/67d5f0c36cac8dd8df7216cb0c79a66664c14b4e/rattle/experiments/step-cost-qualified/native-runtime): 2,144 actual external frames, zero mismatches, five proof mutants rejected. Conditional serial threshold arithmetic; not a measured end-to-end speedup.
- [Finite-list selector runtime](https://github.com/Marxist-Leninist/rattle/commit/564f52eb62371a552de359ab81a30d65c4d60580): 1,296 actual native inputs, zero mismatches, two proof mutants rejected. Dynamic indexing; does not establish general polynomial convolution or generating-function identities.

- [Independent recheck of x86, finite moments and SwiGLU](https://github.com/Marxist-Leninist/rattle/tree/0ec144bc760e52ae67352ee0846894dcf8a9d0b4/experiments/independent-recheck-20261226): 218 source/report files documenting reproduced proofs, independent runtime witnesses and limitations. Guarded moments library: 1,664,156 combined function/vector checks with zero mismatches. x86 hardware oracle: 46.3M real instructions, 200 forms; independently caught a wrong AF rule that the local contract allowed. SwiGLU re-emission and semantic checks reproduced, but GPU timings are re-read and instruction scheduling is not formally proved. No general compiler/kernel/FP proof.

- [Flat training layout dynamic qualification](https://github.com/Marxist-Leninist/rattle/commit/fa1b23db06079b55e6740dad2ec1565affd3d36f): 1,345 external-input native cases, 798 distinct outputs, zero mismatches, four false mutants rejected. Actual runtime dispatch inspected; two stdio axioms. Not a whole BLAS/graph proof or new speed claim.

- [Proof/build/runtime evidence taxonomy](https://github.com/Marxist-Leninist/rattle/commit/8a9ca5eb62e1f98fa98d2175792ef3ce345f12e5): independently disassembled constant-return witnesses and checkable dynamic examples; 45 malformed runtime-metadata controls refused. Literal-only exit-42 smoke results are build/constant-evaluation evidence, not actual parameterized runtime tests. No inference about uninspected binaries; structural gate is not proof of attestation.
- [Generic finite-list parity reconstruction](https://github.com/Marxist-Leninist/rattle/commit/078f48960b704d6f9c22ab405616555a8da59ad9): six checked mathematical declarations, 51,762 independent projection tests, two false proof controls rejected. Bounded selector source checked; compiled smoke constant-folded, not dynamic runtime.
- [Deterministic tensor gather bounds](https://github.com/Marxist-Leninist/rattle/commit/4897a4ab8121629362eb3e28755838fe5dca21c3): five checked local mixed-radix contracts and five false controls rejected. Compiled smoke constant-folded; full native FP32 gather not yet qualified.

- [Direct LastKV sm75 native and physical qualification](https://github.com/Marxist-Leninist/rattle/commit/5a890caebb7e65960f82897106b99a54f7bdcecf): corrected one-byte FADD scheduling defect caught on physical hardware. 222,839 bit-exact weighted-mix values; 180 normalized two-page attention cases, max absolute error 2.6414e-7. Actual component theorem, typing and verdict passed; microbenchmark only, not whole LLM or GPU proof.
- [SwiGLU rational backward bounds](https://github.com/Marxist-Leninist/rattle/commit/936ecd91f0925c6abc207bdaee4e816777da2bd8): 11 bounded native functions, 65,537 exact Q16 oracle checks, three rejected proof mutants. Not an FP32/SFU or physical GPU backward proof.
- [Bostan–Mori parity-index proof and exact references](https://github.com/Marxist-Leninist/rattle/commit/4c46d6fd536641a5cf090d09a5571aa58e1b21d6): all-u64 index split proved, six native witnesses and two rejected mutants, 6,660 independent exact rational/modular queries. Not a general generating-function theorem.
- [Read-only batch planner contracts](https://github.com/Marxist-Leninist/rattle/commit/96628a728f9f1f1ebf34d55bf6a0b460969c1c97): two native predicates checked and two unsafe mutants rejected. Caller authorization and immutable snapshot provenance remain external prerequisites; not deployed.

<!-- astra-qualified-components-20261226 -->
- [Corrected native LastKV page mix](https://github.com/Marxist-Leninist/rattle/tree/experiments/factored-training-e2e-20261226/rattle/experiments/factored-training-e2e-20261226/lastkv): the original physical timing failure is retained; a one-byte scheduling correction passes checked contracts plus 53 GPU cases, 222,839 exact FP32 values and 180 attention fixtures. Device throughput is about 2.82x the matching three-operation eager PyTorch reference. Physical pipeline timing, driver and native backend remain outside the model proof.
- [Reusable instruction-byte library](https://github.com/Marxist-Leninist/rattle/tree/experiments/factored-training-e2e-20261226/rattle/library/ai_kernel_bytes): exact array writes and untouched-byte framing, 212,968 native calls and four rejected mutants. The v2 theorem checks its exact exported contracts and is used by the real corrected LastKV emitter.
- [Deployed SG coordination](https://github.com/Marxist-Leninist/rattle/tree/experiments/factored-training-e2e-20261226/rattle/experiments/factored-training-e2e-20261226/sg): named registration plus public catch-up in one client call; explicit-identity policy receipts and durable note admission on SG1/SG2. Final canaries pass. Quiet repeated topics shrink, while the captured mixed payload uses 4.07% more cl100k tokens after preserving warning refreshes; no general token-saving claim.
- [Independent native moments](https://github.com/Marxist-Leninist/rattle/tree/experiments/factored-training-e2e-20261226/rattle/experiments/factored-training-e2e-20261226/moments) and [checked array-prefix provenance](https://github.com/Marxist-Leninist/rattle/tree/experiments/factored-training-e2e-20261226/rattle/experiments/factored-training-e2e-20261226/prefix_moments): 1,111,726 native FFI calls, including 20,882 invalid-domain controls; the new array-to-list bridge passes 58,157 calls and four unchanged-contract mutant rejections. Bounded MIR contracts and native image/ABI assumptions remain distinct.
- [Looped-model controls and review](https://github.com/Marxist-Leninist/rattle/tree/experiments/factored-training-e2e-20261226/rattle/experiments/factored-training-e2e-20261226/looped_moe): eight window/mixing/router combinations, 33 CPU tests and a hash-pinned optional Rattle FP32 mix hook. Snapshot/autograd alias regressions and CUDA context guards are covered. These are reusable mechanism checks; full training and the new GPU autograd bridge remain separate qualification steps.


- [Training evidence numeric gate, strengthened dynamic qualification](https://github.com/Marxist-Leninist/rattle/commit/d559092e512138a413965c1055db0e1abc5d8e89): 1,549 actual external-input numeric frames and 77 field-sensitivity cases, zero mismatches; seven false mutants rejected. Range/abstention contracts checked, two stdio axioms explicit; host metadata and causal claims remain outside proof.
- [Arbitrary finite-list moments](https://github.com/Marxist-Leninist/rattle/commit/08849c6a74599795ddcca0553936a1791c053210): 13 checked natural-number theorem declarations including finite-list sums, squared deviations, and nonnegative variance. [Static partition pilot](https://github.com/Marxist-Leninist/rattle/commit/8d9f737e538d4b1c1204e2710f1d549b0e7b37ec): all 17,828 original cases reconstruct exactly across 45 disjoint chunks; first 400-row chunk passed native theorem, typing, verdict and exit 42. Remaining 44 not compiled; the compiler guard remains intact.
- [Scoped Schur arithmetic native qualification](https://github.com/Marxist-Leninist/rattle/commit/410475eebe5a18655983fd1bda0486f63ccbc12a): bounded exact numerator contracts passed theorem, typing and native verdict; two false controls rejected, no new axioms or unproved flag. Not a general rational matrix executable proof.
- [Scalar ABI allocation contracts](https://github.com/Marxist-Leninist/rattle/commit/3f7ca1818c70439bef15b2053a92838a70aa21e4): six native-checked Rattle functions, six incorrect variants rejected, independent reference over 131,071 argument cases and separate physical C/assembly fixtures. Not a proof of all compiler-emitted adapters or the full ABI.

- [Matched complete-training CPU result](https://github.com/Marxist-Leninist/rattle/tree/a5cc919f9fba95b4235756da32a271a9150192a7/rattle/experiments/factored-training-e2e-20261226/cpu): native Rattle scatter plus the factored update delivered **11.84% higher training throughput** than the NumPy-scatter/Rattle-update baseline in the same 393,472-parameter prototype. Three seeds, equal losses, 85,515,264 exact FP32 state-word comparisons and fresh-state checkpoint restores. This is a workload-specific result; raw-pointer native libraries still link with `--unproved`.
- [Native sm75 SwiGLU GPU emitter](https://github.com/Marxist-Leninist/rattle/tree/a5cc919f9fba95b4235756da32a271a9150192a7/rattle/experiments/factored-training-e2e-20261226/gpu): a 2,984-byte cubin with checked component theorem, typing and verdict, 52 physical GPU cases and rejected proof mutants. The fused kernel was **3.315× faster** than the existing three-kernel Rattle composition across four sizes. SFU behavior is an explicit model assumption; emitted bytes, physical execution and timings are checked separately. The host ABI, compiler backend, driver and hardware are outside a whole-executable proof.
- [x86 arithmetic, register-alias and flag semantics — native proof qualified](https://github.com/Marxist-Leninist/rattle/commit/6857910795238914b63c9f60ad8bc413f5eb1d28): 21 bounded exported functions pass theorem, typing and native verdict; two executable boundary tests passed, six false contracts rejected; no `--unproved` or new axiom sidecar. Earlier 767,192 actual native ADD/ADC/SUB/SBB differential cases and 256 high-byte writes were separately tested on hardware. Not a whole x86 ISA, decoder or OS theorem.
- [Exact finite moments and Gram certificates — native proof qualified](https://github.com/Marxist-Leninist/rattle/commit/493211f966bd158d3ebaade347a7d8746682cc2a): all 14 bounded public functions and the self-test main passed theorem, typing and native verdict; executable exit 42, 17 native self-test comparisons, three named false theorem variants rejected, no `--unproved` or .axioms. Independent exact oracle separately validated 17,828 vector pairs, 53,484 scatter/covariance identities and 53,429 merges. This is scoped bounded arithmetic, not arbitrary real-valued statistics or all-pair native parity.

- [Exact rational LDLᵀ certificates](https://github.com/Marxist-Leninist/rattle/commit/c7ceb4f1bf9c363862212562c64a43dfd70d5d21): a general-size rational symmetric matrix reference produces independently verifiable nonnegative diagonal factorization or explicit negative quadratic witness. 900 exact matrix tests (512 PSD, 388 not PSD; dimensions 1–5) and 1,417 malformed/altered controls passed; 2,400 signed Schur numerator cases confirmed in the reference. Written mathematical real-factor argument; new bounded Rattle primitive staged, uncompiled. No native arbitrary rational linear algebra or general real-valued Gram theorem yet.

### How our code-and-proof programme advances Rattle

- Reuse AnTT's existing Mathlib translation (upstream already reports over 230,000 translated and checked theorems); build reusable computational libraries with exact certificates, not duplicate Lean's mathematical corpus.
- Connect each mathematical contract to the implementation, MIR typing and native verdict where supported; prove composition and make remaining environment assumptions explicit.
- Extend applicable machine semantics across targets, ABI, arithmetic and concurrency; qualify actual emitted bytes with independent tests on the physical hardware when available.
- Evaluate performance with fixed workloads, matched hardware and quality, independent oracles, negative controls, and reproducible receipts. Preserve failures and distinguish speed from proof.

**Status vocabulary:** *checked* means precisely identified theorem/typing/verdict evidence; *tested* means empirical/reference or physical execution evidence; *staged* means a candidate awaiting qualification. None of these automatically establishes full compiler, kernel or device correctness.

**Evidence distinction (26 December audit):** A checked theorem and MIR/native verdict are genuine source/model/build evidence; literal smoke tests may be optimized into a constant return. Independent disassembly confirms this for the x86 integer/flags ELF and bounded finite-moments ELF, read-batch, gather, Q16 SwiGLU backward, and Bostan parity/list witnesses. They must not be counted as dynamic function execution. Actual external-input shared-library tests and physical kernel results remain separate. See the [evidence-level policy](https://github.com/Marxist-Leninist/rattle/commit/8a9ca5eb62e1f98fa98d2175792ef3ce345f12e5). Uninspected witnesses are not asserted to be either folded or dynamic.

## Experiment branch catalog

<details>
<summary>Expand all 225 enumerated experiment branches (snapshot, 26 Dec 2026)</summary>

#### Compiler, runtime and machine semantics (30)

- [`contract-build-memory-diagnostics-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/contract-build-memory-diagnostics-20261225)
- [`contracts-effects-resources-20261223`](https://github.com/Marxist-Leninist/rattle/tree/experiments/contracts-effects-resources-20261223)
- [`distributed-verification-20261223`](https://github.com/Marxist-Leninist/rattle/tree/experiments/distributed-verification-20261223)
- [`dot-unified-source-proof-workflow-20261223`](https://github.com/Marxist-Leninist/rattle/tree/experiments/dot-unified-source-proof-workflow-20261223)
- [`ecosystem-toolchain-20261223`](https://github.com/Marxist-Leninist/rattle/tree/experiments/ecosystem-toolchain-20261223)
- [`freestanding-targets-20261223`](https://github.com/Marxist-Leninist/rattle/tree/experiments/freestanding-targets-20261223)
- [`gcc14-self-bootstrap-20261220`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gcc14-self-bootstrap-20261220)
- [`gpu-ptx-unified-codeproof-sm75-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gpu-ptx-unified-codeproof-sm75-20261224)
- [`gpu-sass-unified-codeproof-sm75-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gpu-sass-unified-codeproof-sm75-20261224)
- [`liveness-ffi-20261223`](https://github.com/Marxist-Leninist/rattle/tree/experiments/liveness-ffi-20261223)
- [`open-questions-20261222`](https://github.com/Marxist-Leninist/rattle/tree/experiments/open-questions-20261222)
- [`open-questions-20261223`](https://github.com/Marxist-Leninist/rattle/tree/experiments/open-questions-20261223)
- [`open-questions-suite-20261223`](https://github.com/Marxist-Leninist/rattle/tree/experiments/open-questions-suite-20261223)
- [`openrattle-wasm-formal-proof-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/openrattle-wasm-formal-proof-20261225)
- [`rattle-cdylib-verdict-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-cdylib-verdict-20261225)
- [`rattle-linux-kernel-proof-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-linux-kernel-proof-20261225)
- [`rattle-linux-kernel-systems-proof-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-linux-kernel-systems-proof-20261225)
- [`unified-codeproof-suite-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/unified-codeproof-suite-20261224)
- [`unify-rattle-code-and-proof`](https://github.com/Marxist-Leninist/rattle/tree/experiments/unify-rattle-code-and-proof)
- [`upstream-review/antt-readers`](https://github.com/Marxist-Leninist/rattle/tree/experiments/upstream-review/antt-readers)
- [`upstream-review/build-scripts`](https://github.com/Marxist-Leninist/rattle/tree/experiments/upstream-review/build-scripts)
- [`upstream-review/ci-check`](https://github.com/Marxist-Leninist/rattle/tree/experiments/upstream-review/ci-check)
- [`upstream-review/compiler-small`](https://github.com/Marxist-Leninist/rattle/tree/experiments/upstream-review/compiler-small)
- [`upstream-review/contract-names`](https://github.com/Marxist-Leninist/rattle/tree/experiments/upstream-review/contract-names)
- [`upstream-review/issue-142`](https://github.com/Marxist-Leninist/rattle/tree/experiments/upstream-review/issue-142)
- [`upstream-review/issue-1542`](https://github.com/Marxist-Leninist/rattle/tree/experiments/upstream-review/issue-1542)
- [`upstream-review/issue-1716`](https://github.com/Marxist-Leninist/rattle/tree/experiments/upstream-review/issue-1716)
- [`upstream-review/issue-1746`](https://github.com/Marxist-Leninist/rattle/tree/experiments/upstream-review/issue-1746)
- [`upstream-review/pr-1699`](https://github.com/Marxist-Leninist/rattle/tree/experiments/upstream-review/pr-1699)
- [`upstream-review/type-checker`](https://github.com/Marxist-Leninist/rattle/tree/experiments/upstream-review/type-checker)

#### Compression, storage and complexity (14)

- [`complexity-adaptive-planner-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/complexity-adaptive-planner-20261224)
- [`complexity-io-overlap-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/complexity-io-overlap-20261224)
- [`complexity-physical-io-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/complexity-physical-io-20261224)
- [`complexity-space-io-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/complexity-space-io-20261224)
- [`complexity-witnesses-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/complexity-witnesses-20261224)
- [`hardware-aware-bottleneck-selector-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/hardware-aware-bottleneck-selector-20261224)
- [`pi-native-ntt-multiply-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/pi-native-ntt-multiply-20261224)
- [`pi-ntt-twiddle-cache-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/pi-ntt-twiddle-cache-20261224)
- [`rattle-compress`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-compress)
- [`rattle-compress-lzma-ppm`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-compress-lzma-ppm)
- [`rattle-io-hotload-transaction-20261223`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-io-hotload-transaction-20261223)
- [`rattle-physical-ram-pagecache-disk-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-physical-ram-pagecache-disk-20261224)
- [`rattle-pi-mul-steps-karatsuba-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-pi-mul-steps-karatsuba-20261224)
- [`rattle-ppmd`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-ppmd)

#### Diffusion and recurrent training (29)

- [`dblock-budgeted-byte-mixture-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/dblock-budgeted-byte-mixture-20261225)
- [`dblock-byte-misranking-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/dblock-byte-misranking-20261225)
- [`dblock-finite-probability-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/dblock-finite-probability-20261225)
- [`dblock-probability-foundations-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/dblock-probability-foundations-20261225)
- [`diffusionblocks-composed-cpu-update-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/diffusionblocks-composed-cpu-update-20261225)
- [`diffusionblocks-direct-graph-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/diffusionblocks-direct-graph-20261225)
- [`diffusionblocks-fma-closure-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/diffusionblocks-fma-closure-20261225)
- [`diffusionblocks-fp32-arithmetic-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/diffusionblocks-fp32-arithmetic-20261225)
- [`diffusionblocks-graph-obligations-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/diffusionblocks-graph-obligations-20261225)
- [`diffusionblocks-k32-calibration-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/diffusionblocks-k32-calibration-20261225)
- [`diffusionblocks-native-closure-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/diffusionblocks-native-closure-20261225)
- [`diffusionblocks-q40-adjoint-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/diffusionblocks-q40-adjoint-20261225)
- [`diffusionblocks-q40-layernorm-adamw-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/diffusionblocks-q40-layernorm-adamw-20261225)
- [`diffusionblocks-sakana-subword-k32-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/diffusionblocks-sakana-subword-k32-20261225)
- [`diffusionblocks-sakana-subword-repair-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/diffusionblocks-sakana-subword-repair-20261225)
- [`diffusionblocks-w128-anchor-repair-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/diffusionblocks-w128-anchor-repair-20261225)
- [`diffusionblocks-w128-negative-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/diffusionblocks-w128-negative-20261225)
- [`k16-k32-k64-wallclock-paper-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/k16-k32-k64-wallclock-paper-20261225)
- [`k64-simplex-multistep-genppl-20261226`](https://github.com/Marxist-Leninist/rattle/tree/experiments/k64-simplex-multistep-genppl-20261226)
- [`multihop-ood-simplex-attractor-20261226`](https://github.com/Marxist-Leninist/rattle/tree/experiments/multihop-ood-simplex-attractor-20261226)
- [`rattle-dblock-auto-model-checker-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-dblock-auto-model-checker-20261225)
- [`rattle-dblock-auto-repair-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-dblock-auto-repair-20261225)
- [`rattle-dblock-edm-ce-collapse-fix-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-dblock-edm-ce-collapse-fix-20261225)
- [`rattle-diffusionblocks-fp32-stability-v2-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-diffusionblocks-fp32-stability-v2-20261225)
- [`rattle-diffusionblocks-gpu-k4-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-diffusionblocks-gpu-k4-20261225)
- [`rattle-diffusionblocks-scale-k32-mdm-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-diffusionblocks-scale-k32-mdm-20261225)
- [`rattle-k16-k32-k64-wallclock-breakeven-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-k16-k32-k64-wallclock-breakeven-20261225)
- [`subword-bpe4096-k64-simplex-20261226`](https://github.com/Marxist-Leninist/rattle/tree/experiments/subword-bpe4096-k64-simplex-20261226)
- [`subword-k32-k64-dblock-huginn-bptt-genppl-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/subword-k32-k64-dblock-huginn-bptt-genppl-20261225)

#### GPU, ML primitives and hardware (36)

- [`broadcast-gather-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/broadcast-gather-20261225)
- [`gpu-barrier-model`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gpu-barrier-model)
- [`gpu-execution-proof`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gpu-execution-proof)
- [`gpu-optimizer-boundary-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gpu-optimizer-boundary-20261224)
- [`gpu-ptx-backend`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gpu-ptx-backend)
- [`gpu-ptx-dyadic-hybrid-562k-sm75-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gpu-ptx-dyadic-hybrid-562k-sm75-20261224)
- [`gpu-ptx-dyadic-rope-567k-sm75-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gpu-ptx-dyadic-rope-567k-sm75-20261224)
- [`gpu-ptx-dyadic-scaled-562k-sm75-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gpu-ptx-dyadic-scaled-562k-sm75-20261224)
- [`gpu-ptx-dyadic-sm75-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gpu-ptx-dyadic-sm75-20261224)
- [`gpu-ptx-dyadic-training-sm75-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gpu-ptx-dyadic-training-sm75-20261224)
- [`gpu-ptx-dyadic-weighted-567k-sm75-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gpu-ptx-dyadic-weighted-567k-sm75-20261224)
- [`gpu-ptx-sign4-fused-sm75-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gpu-ptx-sign4-fused-sm75-20261224)
- [`gpu-ptx-sign4-hybrid-sm75-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gpu-ptx-sign4-hybrid-sm75-20261224)
- [`gpu-ptx-sign4-sm75-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gpu-ptx-sign4-sm75-20261224)
- [`gpu-ptx-tq1-hadamard`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gpu-ptx-tq1-hadamard)
- [`gpu-ptx-tq1-hadamard-width-guards-20261223`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gpu-ptx-tq1-hadamard-width-guards-20261223)
- [`gpu-sass-sm75-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gpu-sass-sm75-20261224)
- [`gpu-shared-prefix-kv-sm75-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gpu-shared-prefix-kv-sm75-20261225)
- [`gpu-vendor-research-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gpu-vendor-research-20261225)
- [`isaac-compact-indices-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/isaac-compact-indices-20261225)
- [`isaac-cosmos-rattle-sm75-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/isaac-cosmos-rattle-sm75-20261225)
- [`lastkv-sass-mix-20261226`](https://github.com/Marxist-Leninist/rattle/tree/experiments/lastkv-sass-mix-20261226)
- [`neural-optimizer-gpu-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/neural-optimizer-gpu-20261224)
- [`neural-quality-gpu-qualification-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/neural-quality-gpu-qualification-20261224)
- [`open-ml-monorepo-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/open-ml-monorepo-20261225)
- [`open-ml-monorepo-qualified-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/open-ml-monorepo-qualified-20261225)
- [`rattle-fullgraph-gpu-nn-sm75-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-fullgraph-gpu-nn-sm75-20261225)
- [`rattle-gpu-fp-graph-stability-v2-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-gpu-fp-graph-stability-v2-20261225)
- [`rattle-gpu-fp32-rounding-sass-parity-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-gpu-fp32-rounding-sass-parity-20261225)
- [`rattle-gpu-full-isa-zero-axiom-elf-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-gpu-full-isa-zero-axiom-elf-20261225)
- [`rattle-gpu-native-sass-fp32-k32-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-gpu-native-sass-fp32-k32-20261225)
- [`shared-prefix-kv-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/shared-prefix-kv-20261225)
- [`sm75-lane-pure-emitter-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/sm75-lane-pure-emitter-20261225)
- [`stable-expert-pack-20261226`](https://github.com/Marxist-Leninist/rattle/tree/experiments/stable-expert-pack-20261226)
- [`stable-router-topk-20261226`](https://github.com/Marxist-Leninist/rattle/tree/experiments/stable-router-topk-20261226)
- [`stable-segmented-add-20261226`](https://github.com/Marxist-Leninist/rattle/tree/experiments/stable-segmented-add-20261226)

#### Inference, context and serving (19)

- [`boros-i5-native`](https://github.com/Marxist-Leninist/rattle/tree/experiments/boros-i5-native)
- [`counts13b-continue-loop-oracle-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/counts13b-continue-loop-oracle-20261224)
- [`counts13b-prompt-memory-20261222`](https://github.com/Marxist-Leninist/rattle/tree/experiments/counts13b-prompt-memory-20261222)
- [`counts13b-rattle-longctx-32k-20261222`](https://github.com/Marxist-Leninist/rattle/tree/experiments/counts13b-rattle-longctx-32k-20261222)
- [`counts19b5-dialogue-curriculum`](https://github.com/Marxist-Leninist/rattle/tree/experiments/counts19b5-dialogue-curriculum)
- [`i5-hosted-count13`](https://github.com/Marxist-Leninist/rattle/tree/experiments/i5-hosted-count13)
- [`i5-link-routing-20261220`](https://github.com/Marxist-Leninist/rattle/tree/experiments/i5-link-routing-20261220)
- [`kernel-attention-equivalence`](https://github.com/Marxist-Leninist/rattle/tree/experiments/kernel-attention-equivalence)
- [`kernel-spline-byte-lm`](https://github.com/Marxist-Leninist/rattle/tree/experiments/kernel-spline-byte-lm)
- [`native-suffix-packed-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/native-suffix-packed-20261224)
- [`rattle-ar-kernelspline-and-counts13b-20261222`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-ar-kernelspline-and-counts13b-20261222)
- [`rattle-ar-smart-fast-decode`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-ar-smart-fast-decode)
- [`rattle-bink-sign4-arithmetic-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-bink-sign4-arithmetic-20261224)
- [`rattle-bink-sign4-cpu-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-bink-sign4-cpu-20261224)
- [`rattle-bink-sign4-i5-physical-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-bink-sign4-i5-physical-20261224)
- [`rattle-bink-sign4-ivy-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-bink-sign4-ivy-20261224)
- [`rattle-bink-sign4-sse2-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-bink-sign4-sse2-20261224)
- [`rattle-streamed-decode-opt`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-streamed-decode-opt)
- [`rattle-transformer-space-io-kernels-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-transformer-space-io-kernels-20261224)

#### Mathematics, logic and exact certificates (40)

- [`analytical-codeproof-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/analytical-codeproof-20261224)
- [`causal-fir-qualified-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/causal-fir-qualified-20261224)
- [`core-gcd-selected-proof-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/core-gcd-selected-proof-20261224)
- [`gaussian-norm-loop-20261223`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gaussian-norm-loop-20261223)
- [`gcd-carry-native-qualified-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gcd-carry-native-qualified-20261225)
- [`gcd-carry-vector-qualified-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gcd-carry-vector-qualified-20261225)
- [`gcd-convolution-qualified-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gcd-convolution-qualified-20261225)
- [`gcd-invariant-qualified-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gcd-invariant-qualified-20261225)
- [`gcd-mac-qualified-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gcd-mac-qualified-20261225)
- [`gcd-product-cert-qualified-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gcd-product-cert-qualified-20261225)
- [`gcd-signed-add-qualified-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gcd-signed-add-qualified-20261225)
- [`gcd-signed-pack-qualified-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gcd-signed-pack-qualified-20261225)
- [`gcd-traversal-qualified-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/gcd-traversal-qualified-20261225)
- [`logic-patterns-dispatch-reference-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/logic-patterns-dispatch-reference-20261225)
- [`logic-patterns-reference-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/logic-patterns-reference-20261225)
- [`nonmonic-quadratic-qualified-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/nonmonic-quadratic-qualified-20261224)
- [`polynomial-gcd-qualified-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/polynomial-gcd-qualified-20261224)
- [`polynomial-transform-qualified-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/polynomial-transform-qualified-20261224)
- [`primitive-remainder-qualified-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/primitive-remainder-qualified-20261225)
- [`proof-portfolio-verified-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/proof-portfolio-verified-20261224)
- [`quadratic-common-qualified-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/quadratic-common-qualified-20261224)
- [`rational-closedform-codeproof-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rational-closedform-codeproof-20261224)
- [`rational-derivative-qualified-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rational-derivative-qualified-20261224)
- [`rational-revised-fast-division-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rational-revised-fast-division-20261225)
- [`rational-revised-refactor-negative-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rational-revised-refactor-negative-20261225)
- [`rational-revised-simplex-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rational-revised-simplex-20261225)
- [`rational-simplex-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rational-simplex-20261225)
- [`rational-simplex-canonical-opt-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rational-simplex-canonical-opt-20261225)
- [`rational-simplex-sparse-pivot-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rational-simplex-sparse-pivot-20261225)
- [`rattle-autodiscover-layered-proof-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-autodiscover-layered-proof-20261224)
- [`rattle-closedform-boundary-eb-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-closedform-boundary-eb-20261224)
- [`rattle-fallacy-encyclopedia-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-fallacy-encyclopedia-20261225)
- [`rattle-unified-logic-patterns-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-unified-logic-patterns-20261225)
- [`rattle-universal-analytical-closedform-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-universal-analytical-closedform-20261224)
- [`rattle-universal-closedform-math-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-universal-closedform-math-20261224)
- [`recurrence-domain-codeproof-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/recurrence-domain-codeproof-20261224)
- [`recurrence-step-qualified-20261226`](https://github.com/Marxist-Leninist/rattle/tree/experiments/recurrence-step-qualified-20261226)
- [`signed-algebra-qualified-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/signed-algebra-qualified-20261224)
- [`slh-preflight-qualified-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/slh-preflight-qualified-20261224)
- [`wide-quadratic-qualified-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/wide-quadratic-qualified-20261224)

#### MCP and agent systems (4)

- [`rattle-http`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-http)
- [`rattle-mcp-stream-relay`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-mcp-stream-relay)
- [`safe-read-batch-plan-20261226`](https://github.com/Marxist-Leninist/rattle/tree/experiments/safe-read-batch-plan-20261226)
- [`sg-fenced-coordination-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/sg-fenced-coordination-20261225)

#### ML training and optimisation (28)

- [`factored-cache-qualified-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/factored-cache-qualified-20261224)
- [`factored-guard-dispatch-qualified-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/factored-guard-dispatch-qualified-20261224)
- [`factored-guard-dispatch-timing-qualified-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/factored-guard-dispatch-timing-qualified-20261224)
- [`factored-guard-portfolio-qualified-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/factored-guard-portfolio-qualified-20261224)
- [`factored-pairrows-qualified-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/factored-pairrows-qualified-20261224)
- [`factored-pairrows-training-qualified-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/factored-pairrows-training-qualified-20261224)
- [`factored-state-qualified-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/factored-state-qualified-20261224)
- [`factored-training-e2e-20261226`](https://github.com/Marxist-Leninist/rattle/tree/experiments/factored-training-e2e-20261226)
- [`factored-training-qualified-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/factored-training-qualified-20261224)
- [`fusion-admission-qualified-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/fusion-admission-qualified-20261224)
- [`hardware-aware-optimizer-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/hardware-aware-optimizer-20261225)
- [`huber-scatter-sync-20261226`](https://github.com/Marxist-Leninist/rattle/tree/experiments/huber-scatter-sync-20261226)
- [`ml-boundaries`](https://github.com/Marxist-Leninist/rattle/tree/experiments/ml-boundaries)
- [`ml-foundations-1639`](https://github.com/Marxist-Leninist/rattle/tree/experiments/ml-foundations-1639)
- [`native-ml-worker`](https://github.com/Marxist-Leninist/rattle/tree/experiments/native-ml-worker)
- [`neural-adamw-3seed-overfit-fix-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/neural-adamw-3seed-overfit-fix-20261224)
- [`neural-adamw-fused-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/neural-adamw-fused-20261224)
- [`neural-quality-planner-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/neural-quality-planner-20261224)
- [`optimizer-ir-admission-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/optimizer-ir-admission-20261224)
- [`optimizer-training-descent-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/optimizer-training-descent-20261224)
- [`rattle-adamw-22insn-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-adamw-22insn-20261224)
- [`rattle-backward-compute-opt`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-backward-compute-opt)
- [`rattle-backward-compute-optimizer`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-backward-compute-optimizer)
- [`rattle-io-cache-optimizer`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-io-cache-optimizer)
- [`rattle-nn-optimizers-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-nn-optimizers-20261224)
- [`rattle-transformer-nonneural-20261222`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-transformer-nonneural-20261222)
- [`step-cost-qualified-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/step-cost-qualified-20261224)
- [`whole-training-flat-qualified-20261226`](https://github.com/Marxist-Leninist/rattle/tree/experiments/whole-training-flat-qualified-20261226)

#### Optimisation and solver certificates (9)

- [`bounded-exact-optimizer-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/bounded-exact-optimizer-20261225)
- [`general-sparse-milp-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/general-sparse-milp-20261225)
- [`optimizer-exact-hint-certificates-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/optimizer-exact-hint-certificates-20261225)
- [`optimizer-native-exact-hint-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/optimizer-native-exact-hint-20261225)
- [`proof-carrying-optimizer-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/proof-carrying-optimizer-20261225)
- [`rattle-gpu-cpu-dblock-nll-solver-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-gpu-cpu-dblock-nll-solver-20261225)
- [`rattle-pcc-bnb-optimizer-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-pcc-bnb-optimizer-20261225)
- [`rattle-universal-solver-tower-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-universal-solver-tower-20261224)
- [`scalable-sparse-milp-hybrid-exact-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/scalable-sparse-milp-hybrid-exact-20261225)

#### Other research branches (16)

- [`1639-bf16-snapshot-bridge`](https://github.com/Marxist-Leninist/rattle/tree/experiments/1639-bf16-snapshot-bridge)
- [`adafactor-rounding-qualified-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/adafactor-rounding-qualified-20261224)
- [`boros-cpu`](https://github.com/Marxist-Leninist/rattle/tree/experiments/boros-cpu)
- [`boros-proof`](https://github.com/Marxist-Leninist/rattle/tree/experiments/boros-proof)
- [`boros-proof-manual`](https://github.com/Marxist-Leninist/rattle/tree/experiments/boros-proof-manual)
- [`prove-specialized-export-math-axioms-20261222`](https://github.com/Marxist-Leninist/rattle/tree/experiments/prove-specialized-export-math-axioms-20261222)
- [`rattle-1p4m-overfit-promotion-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-1p4m-overfit-promotion-20261224)
- [`rattle-cross-table-likelihood-bridge-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-cross-table-likelihood-bridge-20261225)
- [`rattle-inclusive-target-free-crossover-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-inclusive-target-free-crossover-20261225)
- [`rattle-linux-kernel-deep-proof-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-linux-kernel-deep-proof-20261225)
- [`rattle-lowmem-opt-calibrated-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-lowmem-opt-calibrated-20261224)
- [`rattle-machine-steps-beats-c-20261224`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-machine-steps-beats-c-20261224)
- [`rattle-ml-kernels-20261222`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-ml-kernels-20261222)
- [`rattle-prob-foundations-w128-k32-20261225`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-prob-foundations-w128-k32-20261225)
- [`rattle-self-calibrating-selector`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-self-calibrating-selector)
- [`rattle-vram-budget-guard`](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-vram-budget-guard)

</details>

[Live branch listing](https://github.com/Marxist-Leninist/rattle/branches)

## Earlier fork contributions

These contributions were documented before the expanded research programme. They are independent work in this fork, not supported or endorsed by Anthropic. **Upstream’s research-preview and security warnings still apply.**

### Original main-contribution descriptions

- **[Optional Linux child-process library](rattle/library/child_process/README.md):** spawn a trusted executable, poll or wait for its exit, and use pidfd-based control where supported. Includes a deadline-monitor example, a C bridge, regression tests, and separate checks for selected Rattle contracts, C functions and native adapters.
- **[Proof coverage and composition ledger](rattle/library/child_process/verification/):** links checks to their exact source or artifact and states which dependencies are still assumed. The [composition checklist](rattle/library/child_process/verification/COMPOSITION.md) separates component evidence from a complete executable theorem.
- **[Solana compiler boundary and offline checks](docs/solana-rattlec-evaluation.md):** records the toolchain boundary and regression scope, rather than claiming a new verified target.

### Separate experiment branches

These are not part of the default build. Each has its own build instructions and proof limits.

| Experiment | What the fork adds | Not established |
| --- | --- | --- |
| [ML boundaries](https://github.com/Marxist-Leninist/rattle/tree/experiments/ml-boundaries/rattle/experiments/ml-boundaries) and [native ML worker](https://github.com/Marxist-Leninist/rattle/tree/experiments/native-ml-worker/rattle/experiments/ml-boundaries/python) | Software bf16 conversions, checked tensor spans, read-only sealed weight snapshots, and a native byte worker with an optional CPU PyTorch adapter. The worker's pure encoding, length and slot arithmetic has checked contracts. | Native bf16 MIR support, a proved FFI or Linux mapping boundary, or a whole-worker proof. |
| [GPU barrier model](https://github.com/Marxist-Leninist/rattle/tree/experiments/gpu-barrier-model/rattle/experiments/gpu-barrier-model) | Bounds and synchronization reasoning for a small shared-memory example, with a separate physical CUDA parity test. | A verified CUDA backend, PTX JIT, driver or GPU. |
| [MCP streaming relay](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-mcp-stream-relay/rattle/experiments/mcp-stream-relay) | Bounded relay for an existing authenticated gateway; the gateway remains responsible for authorization. | Production ingress and failover qualification. |
| [Boros proof and older-CPU experiments](https://github.com/Marxist-Leninist/rattle/tree/experiments/boros-proof/experiments/boros) | A pinned upstream proof workflow and a separately labeled scalar compatibility experiment. See the branch for the actual test receipts and AVX2 runtime blocker. | A fully verified or demonstrated i5 build. |
| [Compression](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-compress/experiments/rattle-compress) and [PPMd](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-ppmd/rattle/examples/ppmd) | Codec prototypes, test fixtures and benchmark drivers. | General speed or full-verification claims beyond each recorded test. |
| Fixes from upstream's open issues and pull requests: [type checker](https://github.com/Marxist-Leninist/rattle/tree/experiments/upstream-review/type-checker), [compiler](https://github.com/Marxist-Leninist/rattle/tree/experiments/upstream-review/compiler-small), [readers of checked files](https://github.com/Marxist-Leninist/rattle/tree/experiments/upstream-review/antt-readers), [names in contracts](https://github.com/Marxist-Leninist/rattle/tree/experiments/upstream-review/contract-names), [build scripts](https://github.com/Marxist-Leninist/rattle/tree/experiments/upstream-review/build-scripts), [sweep tool](https://github.com/Marxist-Leninist/rattle/tree/experiments/upstream-review/issue-142) | Selected commits with their authors, each naming the upstream commit it comes from, and our own corrections. Each branch was tested on its own, without the prover. | Any proof: none has been rerun for these branches, so they are not on `main`. Their changes in `antt-elab`, and some in the facade, were read but not compiled. |

**How to read the results:** a passing theorem or typing check applies to the named component under its stated assumptions. A native regression or benchmark is an execution result, not a proof. The whole-program chain across the compiler, foreign calls, and kernel is still open; the experiments do not remove any upstream trust assumptions.

---

# Rattle

Research preview. Not maintained and not accepting contributions.

> [!WARNING]
> Rattle is not security audited, so it should not be used for deployment or verification of untrusted or malicious code.

Rattle is a Rust-like, dependently-typed language with the following goals:

- **Correctness**: Rattle enables end-to-end verification of general-purpose programs, all the way down to their executable's bytes running on the target processor. It includes memory safety by default but scales up to functional correctness proofs of large systems, and it clearly states its assumptions on its environment.
- **Fast compilation**: Rattle aims for 10x faster debug builds than Rust and fast incremental builds, with less than 100ms from an edit to a binary in incremental mode.
- **Fast binaries**: Rattle is as expressive as Rust and is suitable for low-level systems programming, from OS kernels and drivers to language runtimes to distributed systems. It has a fully verified, self-hosted O3 backend that is competitive with LLVM O3.

We built Rattle to enable the development of high-performance, general-purpose programs with strong correctness guarantees and a relatively small trusted codebase. Our design of Rattle is intended to scale to large codebases and with increasing model intelligence, where smarter models can assist with mechanizing the proofs for increasingly complex implementations. We believe formal verification of programs is a critical technology for enabling the correct and secure development of software when LLMs write most code.

This repository contains several major artifacts:

| Folder | Contents |
|---|---|
| [`rattle/`](rattle/README.md) | The Rattle language: its compiler, program logic, standard library and examples |
| [`antt/`](antt/README.md) | AnTT, the dependent type theory and proof assistant in which contracts and proofs are written |
| [`x86-model/`](x86-model/README.md) | A formal model of x86 processors and Linux processes, in both Lean and AnTT |

## Overview

Rattle functions are annotated with `requires` and `ensures` contracts, which are expressed in AnTT. For example, this accessor of [a `Vec`](rattle/tests/programs/vec/vec/src/lib.rt) has no bounds check, since each caller proves that the index is in bounds.

```rattle
#[total]
pub fn at(&self, index: usize) -> &T
    requires { index < length self.now }
    ensures { specs.IsAt self.now index result.now }
{
    unsafe { &*self.buffer.as_ptr().add(index) }
}
```

Rattle has fully defined formal semantics on its MIR, the compiler's intermediate representation, and a function's contracts are lifted into proof obligations over its MIR. The compiler then lowers MIR into an x86 Linux executable via its verified backends, and each backend has to prove that it preserves the original program's semantics. Because the surface language does not currently have defined semantics, the frontend's compilation of Rattle source to MIR is trusted. 

The compiler itself is [bootstrapped directly from AnTT](rattle/README.md#bootstrapping). See [the threat model](rattle/docs/THREAT_MODEL.md) for more details.

## Demos

### Rattle

- [A verified compiler](rattle/examples/exprc/README.md) from a small expression language to x86 executables. Its specification is just an interpreter, and its theorem is one line: when Linux loads and runs the bytes it emits, they print what the interpreter returns.
- [A verified zlib](rattle/examples/zlib/README.md) that decompresses whole files about 1.5x as fast as libdeflate, the fastest unverified library in our preliminary benchmark. Three implementations meet the same 500-line specification, and even the inline AVX-512 assembly is proved.
- [A verified ray tracer](rattle/examples/ray_tracer/README.md), proved from the physics over real numbers down to floating point, SIMD and threads. Its specification is proven to converge to the rendering equation, and the implementation is competitive with industry ray tracers on millions of shapes (preliminary).

### AnTT

- [Nearly all of Lean's Mathlib](antt/mathlib/README.md), as an AnTT library: over 230,000 theorems, translated and checked.
- [An existing Lean proof of the Generalized Riemann Hypothesis](antt/mathlib/README.md), based on Levent Alpöge's proof with Claude, and translated into 1.4 GB of AnTT proof terms and checked. The same checker that verifies your Rattle programs scales to research mathematics. Note that this proof has not been peer-reviewed yet.

### The formal x86 processor model

- [Linux boots on the model](x86-model/x86-examples/README.md), from reset to a shell on four processors. It can also boot a second Linux inside a virtual machine. The model is executable (in Lean) and complete enough to run a real kernel.
- [Full user-space applications](x86-model/x86-examples/README.md), such as GCC, Python, Java with its JIT, nginx and Doom run. Even Lean runs on the model, where it checks a proof about the model while running on the model.
- [A verified compiler for a small expression language in Lean](x86-model/x86-demo/README.md), the counterpart of the Rattle one, shows how to prove programs against the model.

## Getting Started

- To write Rattle programs, [build the compiler](rattle/README.md#building-from-source) and read [the guide](rattle/docs/GUIDE.md).
- To learn AnTT, read [the primer](antt/docs/primer.md).
- To work with an AI model, give it [the two skills](skills). They follow the Agent Skills format, so you can copy them into your tool's folder of skills.
- To run binaries on the x86 processor model, follow [its build instructions](x86-model/README.md#building) and look at [the demo applications](x86-model/x86-examples/README.md).

## Security considerations

[The threat model](rattle/docs/THREAT_MODEL.md) enumerates the trusted base, and lists known holes. [AnTT's README](antt/README.md#trusted-base) describes the proof checker's trusted base.

- AnTT and Rattle both have known holes, and there may be more. Please do not use either for production use cases.
- Bootstrapping the Rattle toolchain depends on AnTT, which is currently unverified, which then uses the Rust toolchain. Theorems about Rattle's compiler do not strictly carry over to the `rattle` executable since it statically links AnTT and musl.
- Our proofs end at a model of x86 and Linux, whose match with the real ones is tested, not proved. It makes assumptions about its environment, and nothing checks them at run time. For example, it assumes the processor and kernel have no bugs, no debugger is attached, and nobody (including the program itself) writes to its memory through `/proc`. See [the threat model summary](rattle/docs/THREAT_MODEL.md#the-machine) and the full lists of assumptions for [Linux](x86-model/x86-user/docs/CLAIM.md) and [the processor](x86-model/x86/docs/CLAIM.md).
- A check does not defend against hostile build files or forged caches. Do not share AnTT's or Bazel's cache with people or jobs that you do not trust.
- Rattle makes no guarantees for a program that's built without proofs.
- The scripts under `tools` and `tests` folders are for trusted input only.

## Open questions

- **Effects**: Contracts can say which system calls a function makes and whether it may panic or fail to terminate, but each statement has its own mechanism. Can we unify these with an effect system in the surface language?
- **Contract legibility**: How can we make contracts legible to human readers that aren't familiar with AnTT? And how can we design the "pit of success" for adopting formal methods?
- **Proving abort-freedom with stack and heap overflows**: Rattle's semantics model stack and heap overflows but currently don't provide a mechanism to rule them out. How should resource bounds look in contracts and get passed to the optimizing backend?
- **Proving liveness and constant time**: We can prove termination but can't show liveness or security properties around timing or side channels.
- **Proving FFI**: Calls to C take their declared contract as an axiom, and no theorem covers the resulting executable. Is there a way we can easily compose theorems across languages?
- **Rattle for kernel development**: Rattle is ideal for high assurance kernel development but needs a freestanding target, model of the hardware, and assembly stubs that don't conform to the calling convention.
- **More targets**: How should library crates be proven across multiple target architectures and operating systems? We currently only support x86-64 Linux with no glibc.
- **Scaling verification**: Rattle currently verifies a single userspace Linux process. How can it scale up to theorems for large distributed systems?
- **Incremental adoption**: How can we make it easy to incrementally adopt Rattle within an existing Rust crate graph as well as from other language ecosystems, like JavaScript, the JVM, and .NET?
- **Toolchain and package management**: Rattle currently assumes a monorepo-like setup driven by Bazel and doesn't provide any package registry.

## Acknowledgments

Rattle builds on decades of work from the programming languages community. We owe the most to:

- **Rust**: Rattle's syntax, type system, MIR, and standard library all follow Rust's, and our borrow checker follows Polonius. Our design for pinning comes from withoutboats's articles, especially Pinned Places (withoutboats, 2024).
- **RustBelt and its successors**: Our program logic builds on Iris (Jung et al., JFP 2018), RustBelt (Jung et al., POPL 2018), RustBelt Meets Relaxed Memory (Dang et al., POPL 2020), RustHornBelt (Matsushita et al., PLDI 2022), RefinedRust (Gäher et al., PLDI 2024) and its follow-up (Gäher et al., OOPSLA 2026), and Nola (Matsushita et al., PLDI 2025).
- **Semantics**: MIR's semantics draw on MiniRust, Miri (Jung et al., POPL 2026), Interaction Trees (Xia et al., POPL 2020), Choice Trees (Chappe et al., POPL 2023), and VIP (Lepigre et al., POPL 2022).
- **Termination and deadlock freedom**: We follow Deadlock-Free Channels and Locks (Leino et al., ESOP 2010), Modular Termination Verification (Jacobs et al., ECOOP 2015), and Ghost Signals (Reinhard et al., CAV 2021).
- **Verified compilation**: Our backend's proofs follow the papers on CompCert (Leroy, CACM 2009) and Concurrent CompCert (Cuellar et al., Princeton TR 2020), along with Sequential Reasoning for Optimizing Compilers under Weak Memory Concurrency (Cho et al., PLDI 2022).
- **Compilers and runtimes**: We take our approach to generics from Swift, many optimizations from LLVM, our compiler's data-oriented design from Zig, and our allocator's design from Mimalloc (Leijen et al., APLAS 2019).
- **Type theory**: AnTT implements Cartesian cubical type theory (Angiuli et al., MSCS 2021) with higher inductive types (Cavallo et al., POPL 2019). It draws on cooltt, redtt, Agda, and András Kovács's cctt and smalltt, and its libraries follow Lean and Mathlib.
- **Processor and memory modeling**: We implement a standard non-deterministic operational semantics that describe x86 processors. The instruction semantics are based on the Intel and AMD manuals, as well as on synthesis of observed experimental data, similar to Stratified Synthesis (Heule et al., PLDI 2016). We implement an x86-TSO memory model (Sewell et al., CACM 2010).

See [Rattle's related work](rattle/RELATED_WORK.md), [AnTT's sources](antt/docs/sources.md), and [the notices](NOTICE) for the full lists.

## License

Copyright 2026 Anthropic PBC

The code is under the [Apache License 2.0](LICENSE), except where a folder's `NOTICE` or license file says otherwise. [`NOTICE`](NOTICE) lists the notices for the work of others.

