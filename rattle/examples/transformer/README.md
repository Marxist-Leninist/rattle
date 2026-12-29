# Rattle Transformer LM Example (Pure-Rattle CPU Reference + SM 7.5 GPU Backend)

A self-contained causal Transformer language model (**531,015 parameters**: `L=3`, `D=128`, `H=4`, `HD=32`, `D_FF=384`, `T=128`, `V=71`) written in Rattle with:

- **Pure-Rattle CPU reference** ([`src/cpu_ref.rt`](src/cpu_ref.rt)): full IEEE-754 `f32` causal self-attention, pre-LayerNorm residual blocks, SiLU feed-forward layers, cross-entropy loss, and analytical backpropagation, validated exhaustively against central finite differences.
- **Rattle training harness & tokenizer** ([`src/main.rt`](src/main.rt)): deterministic character tokenizer, pinned TinyStories train/validation split loading, causal masking verification, CPU-vs-GPU numerical parity gates, cosine-schedule AdamW training loop, checkpoint persistence, and greedy/top-k generation.
- **Zero-install SM 7.5 GPU backend** ([`gpu/rattle_lm_gpu.c`](gpu/rattle_lm_gpu.c), [`gpu/rattle_lm_gpu.h`](gpu/rattle_lm_gpu.h)): compiles its kernel suite to `.target sm_75` PTX via `OpenCL.dll` and executes natively through `nvcuda.dll` (no CUDA toolkit installation required), featuring 4-slot ring-buffered CUDA Graphs, register-blocked `128×64` FP32 SGEMMs, `64×64×32` Turing Tensor Core `mma.sync.aligned.m16n8k8` GEMMs, Zero-Shuffle FP32 and Tensor Core FlashAttention-2, and fused LayerNorm/SiLU/bias backward kernels.

---

## Measured Performance (`B=32, S=128 = 4,096 tok/step`, `fwd + bwd + clip + AdamW`)

Measured on Windows 11 with an NVIDIA GeForce RTX 2060 (mobile, CUDA driver 13.3) and Rattle `-O3 --unproved` on pinned `roneneldan/TinyStories` (`f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`, license `cdla-sharing-1.0`). Raw logs are checked in under [`results/`](results/run_v2_fullboost_bench.log).

| Backend / Precision Mode | Step Time (ms) | Throughput (tok/s) | vs Rattle `-O3` CPU (`5,218.8 ms`) | VRAM |
|---|---:|---:|---:|---:|
| Rattle `-O3` CPU reference (`src/cpu_ref.rt`) | `5,218.78` | `784.9` | `1.0×` | — |
| v1 OpenCL FP32 baseline | `36.14` | `113,328` | `144.4×` | `155.09 MiB` |
| **v2 Pure IEEE-754 FP32 (CUDA Graph, synced/step)** | **`8.583`** | **`477,197`** | **`608.0×`** | **`121.14 MiB`** |
| **v2 Pure IEEE-754 FP32 (CUDA Graph, 4-slot pipelined)** | **`7.407`** | **`553,026`** | **`704.6×`** | **`121.14 MiB`** |
| **v2 Turing TC-FP16 MMA (CUDA Graph, synced/step)** | **`3.839`** | **`1,066,820`** | **`1,359.4×`** | **`121.14 MiB`** |
| **v2 Turing TC-FP16 MMA (CUDA Graph, 4-slot pipelined)** | **`3.898`** | **`1,050,759`** | **`1,338.8×`** | **`121.14 MiB`** |

---

## Verification & 1,500-Step TinyStories Training

Recorded in [`results/run_v2_1500_steps.log`](results/run_v2_1500_steps.log):

1. **CPU Finite-Difference Gradient Check** (all 1,400 parameters of compact `V=8, T=6, L=2, D=8, H=2, D_FF=16, B=2`):
   - `max_abs_err = 1.191e-7`, `max_rel_err = 2.794e-4` -> **PASS**.
2. **Strict Causal Masking (`S=32`, perturb `t=16`)**:
   - CPU, v2 Pure FP32, and v2 TC-FP16 MMA all report `past_diff(t<16) = 0.000000e0` and `max_upper_tri_attn = 0.000000e0` -> **PASS**.
3. **CPU-vs-GPU Forward & Analytical Backward Parity (531,015 params, `B=2, S=128`)**:
   - `v2 Pure FP32`: `loss abs_diff = 0.000e0`, `logits max_abs = 1.371e-6`, `grads rel_L2 = 4.119e-7`, `cosine = 1.000000000` -> **PASS**.
   - `v2 TC-FP16 MMA`: `loss abs_diff = 2.384e-6`, `logits max_abs = 4.327e-4`, `grads rel_L2 = 4.389e-4`, `cosine = 0.999999904` -> **PASS**.
4. **Full 1,500-Step TinyStories Training (6,144,000 tokens, cosine LR `3e-3 -> 3e-4`, AdamW)**:
   - `v2 Pure FP32`: held-out validation loss `4.2900 (ppl 72.97) -> 1.1054 (ppl 3.02)`.
   - `v2 TC-FP16 MMA`: held-out validation loss `4.2900 (ppl 72.97) -> 1.1051 (ppl 3.02)`.
   - Post-training CPU-vs-GPU eval parity on held-out validation batches: `abs_loss_diff = 5.960e-8` for both trained checkpoints -> **PASS**.

---

## Reproducing

1. **Fetch & verify the pinned TinyStories subset** (downloads a deterministic 2 MiB train + 256 KiB validation slice matching [`data/dataset_manifest.json`](data/dataset_manifest.json)):

   ```powershell
   python scripts/prepare_dataset.py
   ```

2. **Build the GPU DLL and Rattle executable** (Windows x64 with MSVC Build Tools and a Rattle Windows compiler package):

   ```powershell
   .\build.ps1 -RattleRoot 'C:\path\to\rattle-x86_64-windows'
   ```

3. **Run verification, benchmarks, and training**:

   ```powershell
   .\bin\rattle_lm.exe --root . --steps 1500 --train-mode both
   ```

   Optional standalone GPU throughput benchmark:

   ```powershell
   python -u scripts/bench_v1_vs_v2.py
   ```

---

## Unproved Status, FFI & Limitations

- **Nothing in this example is formally proved.** The Rattle executable is compiled with `--unproved` (no AnTT contracts or soundness verdict) and crosses `unsafe extern "C"` into `rattle_lm_gpu.dll`.
- **Trusted GPU stack:** The GPU backend trusts `OpenCL.dll`, `nvcuda.dll`, the NVIDIA PTX compiler, and the hardware.
- **Precision tradeoff:** `v2 Pure FP32` (`--train-mode fp32`) preserves IEEE-754 FP32 arithmetic throughout; `v2 TC-FP16 MMA` (`--train-mode tc-fp16`) rounds GEMM and attention `Q/K/V/P/dS` inputs to FP16 while keeping FP32 accumulators, master weights, LayerNorm, softmax, cross-entropy, and AdamW state.
- **Scope:** This is a 531K-parameter character-level model trained on a 2 MiB TinyStories subset (`T=128`) as a verifiable Rattle ML workload and GPU optimization testbed, not a general-purpose LLM.
