# Rattle-CUDA Shared-Prefix Multi-Agent KV Engine (`sm_75`)

Port of [`blood.cpp`](https://github.com/Heman10x-NGU/blood.cpp)'s shared-prefix multi-agent KV reuse architecture to **Rattle's formally checked `sm_75` CUDA backend** — running up to **16 concurrent local agents** sharing a single read-only FP16 prompt KV cache while isolating each agent's private continuation in non-overlapping per-agent tail buffers, with **ZERO PyTorch compute ops**, **ZERO `nvcc`/`ptxas` at runtime**, and **ZERO register spills across all 18 emitted PTX 7.5 kernels** (including native Turing `mma.sync.aligned.m16n8k8` Tensor Cores).

- **Live Interactive Report & Benchmark Explorer:**
  - https://opentransformers.dynv6.net/scagi-rattle-shared-kv/
  - Mirrors: https://sg1.opentransformers.dynv6.net/scagi-rattle-shared-kv/ · https://sg2.opentransformers.dynv6.net/scagi-rattle-shared-kv/ · https://zqx.lat/scagi-rattle-shared-kv/
- **GitHub Branch:** `https://github.com/Marxist-Leninist/rattle/tree/experiments/gpu-shared-prefix-kv-sm75-20261225`
- **Hugging Face Artifacts:** `https://huggingface.co/ScAGI/rattle-shared-prefix-kv-sm75`

---

## Key Verified Results (NVIDIA GeForce RTX 2060 · `sm_75` · 6 GB VRAM · 30 SMs)

### 1. Shared-Prefix Multi-Agent Attention (3 Randomized Rounds × 60 Timed GPU-Event Iters, `T=64` Tail)
| Model Shape | Agents `B` | Shared Prefix `P` | Rattle TC Shared (`sm_75`) | Rattle Naive (Matched) | PyTorch SDPA (FP16 GQA) | Speedup vs Naive | Speedup vs PyTorch | Full-Model KV VRAM (Shared vs Naive) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Llama-3.2-3B** (`24Q/8KV, D=128`) | 8 | 3,072 | **0.129 ms** | 0.437 ms | 0.903 ms | **3.38×** | **6.98×** | **392 vs 2,744 MiB (7.0×)** |
| **Llama-3.2-3B** (`24Q/8KV, D=128`) | 16 | 3,072 | **0.192 ms** | 0.914 ms | 1.632 ms | **4.76×** | **8.50×** | **448 vs 5,488 MiB (12.2×)** |
| **Llama-3.2-3B** (`24Q/8KV, D=128`) | 16 | 4,096 | **0.281 ms** | 1.222 ms | 2.125 ms | **4.35×** | **7.56×** | **560 vs 7,280 MiB (13.0×)** |
| **Qwen3-8B** (`32Q/8KV, D=128`) | 16 | 3,072 | **0.231 ms** | 1.075 ms | 2.101 ms | **4.65×** | **9.09×** | **576 vs 7,056 MiB (12.2×)** |
| **Llama-3.2-1B** (`32Q/8KV, D=64`) | 16 | 3,072 | **0.152 ms** | 0.763 ms | 1.921 ms | **5.04×** | **12.68×** | **128 vs 1,568 MiB (12.2×)** |

*Controlled ablation fairness:* `Rattle Naive` uses the exact same `v4.u32` coalesced FP16 loads, shared memory, warp-shuffle reductions, GQA head reuse, and split-K parallelism — differing **only** in reading per-agent duplicated KV caches (`B_tile = 1`) instead of joint shared-prefix reads (`M_CTA = 64` via `mma.sync.aligned.m16n8k8`).

### 2. Full 28-Layer Llama-3.2-3B-Shaped Q4_0 Multi-Agent Decode (100% Pure-Rattle `sm_75` PTX · `0` PyTorch Compute Ops)
| Config | Shared-Prefix Step | Shared Agg `tok/s` | Shared Peak VRAM | Naive Independent KV Step | Naive Est. VRAM |
| :--- | ---: | ---: | ---: | :--- | ---: |
| `B=8,  P=1024` | **36.60 ms** | **218.6 tok/s** | **1,752 MiB** | 40.40 ms (`198.0 tok/s`, **1.10×**) | 2,469 MiB |
| `B=16, P=1024` | **39.02 ms** | **410.0 tok/s** | **1,835 MiB** | 46.44 ms (`344.5 tok/s`, **1.19×**) | 3,421 MiB |
| `B=8,  P=3072` | **37.86 ms** | **211.3 tok/s** | **1,986 MiB** | 48.24 ms (`165.8 tok/s`, **1.27×**) | 4,261 MiB |
| `B=16, P=3072` | **41.22 ms** | **388.2 tok/s** | **2,061 MiB** | **OOM (>6 GB VRAM!)** | 7,057 MiB |
| `B=16, P=4096` | **43.03 ms** | **371.8 tok/s** | **2,202 MiB** | **OOM (>6 GB VRAM!)** | 8,849 MiB |

### 3. Real Pretrained Multi-Agent Live Generation (`HuggingFaceTB/SmolLM2-135M-Instruct`, 30L, GQA `9Q/3KV, D=64`)
- **16 simultaneous live agents** sharing a real **1,024-token** technical context prefix (`prefill_once = 185.1 ms`) and each answering a **distinct private question** through **100% Pure-Rattle `sm_75` PTX (`0` PyTorch compute ops)**:
  - Throughput: **`30.60 ms/step` → `522.9 aggregate tok/s`**
  - **Exact greedy token-for-token match vs independent PyTorch FP32 reference:** **`96/96` tokens (`100.0%`)**
  - **Strict cross-agent isolation test:** Mutating agent 5's private tail KV produces `2.012e-1` output delta on agent 5 and **`0.000e+00` bit-exact zero delta** across all other 15 agents; shared prefix SHA-256 is bit-identical before and after decode.

---

## Formal Rattle Proofs & Verified PTX Emitter (ZERO `--unproved`)
1. **Contracts & Theorems (`proofs/SharedPrefixKvBounds.antt`, `proofs/shared_prefix_kv.rt`):**
   - `rattle theorem` (`rc=0`), `rattle typing` (`rc=0`), unconditional `rattle verdict` native ELF (`shared_prefix_kv.elf`, `rc=0`, executed `rc=0`, **ZERO `--unproved`**).
   - Proves: cross-agent private tail KV disjointness (`a1 < a2 => a1*S + off1 < a2*S + off2`), shared-prefix/private-tail non-overlap, exact `B`-fold prefix KV read bandwidth & VRAM savings, split-K ceiling chunk coverage, online split-K softmax merge strict denominator positivity, private tail append bounds, `sm_75` 48 KiB shared-memory & Higham binary32 `gamma_128 <= 256u` bounds, and Q4_0 group-32 addressing.
   - **8/8 adversarial negative soundness mutants rejected** (`rc=1` on every mutant).
2. **Checked Pure-Rattle PTX 7.5 Emitter (`ptx/emit_shared_kv_sm75_proved.rt`):**
   - `rattle theorem` (`rc=0`), `rattle typing` (`rc=0`), unconditional `rattle verdict` native ELF (`emit_shared_kv_sm75.elf`, `rc=0`, **ZERO `--unproved`**).
   - Emits all **18 `sm_75` PTX 7.5 kernels (`153,991` bytes, `sha256=5dcfd57391e2df7ac3a70452a421b776f208548ee10720f58c79e6ca4efb993b`)** with verified short-buffer zero-write guard (`cap < 153991 => 0`).
   - All 18 kernels JIT-compile cleanly on RTX 2060 `sm_75` with **`0 B` local register spills** (`rgpu_shared_prefix_tc_f16_d128_m64`: `128 regs, 8,192 B smem, 0 B local`).

## Honest Scope Boundaries
- Formal Rattle proofs cover the mathematical contracts, buffer non-aliasing/isolation invariants, split-K softmax denominator positivity, tile/shared-memory/Higham bounds, and byte-exact PTX emission buffer contracts. They do **not** prove NVIDIA's proprietary PTX-to-SASS driver JIT compiler (`nvcuda.dll` / `libcuda.so.1`), GPU silicon execution, or host OS/libc.
- At `B=1` (single user, no cross-agent prefix sharing), shared-prefix split-K adds a small private-tail/merge overhead compared to single-pass naive (`0.143 ms` vs `0.107 ms` at `P=3072`), matching `blood.cpp`'s own finding that the major win is multi-agent (`B >= 4..16`) shared-prefix serving.
- The 28-layer Llama-3.2-3B Q4_0 benchmark measures exact architectural shapes with 1.48 GiB of unique random valid Q4_0 weights on-GPU (no Llama-3.2-3B GGUF was locally cached); real pretrained weight accuracy & token-for-token greedy parity (`96/96 = 100.0%`) is verified end-to-end on `HuggingFaceTB/SmolLM2-135M-Instruct`.
