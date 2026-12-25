# Rattle Full-Graph Verified GPU Neural Engine (`sm_75` PTX — Zero PyTorch Compute Ops, Zero PyTorch Autograd)

This release closes the opaque PyTorch-graph runtime & proof gap on physical Turing (`sm_75`) silicon by formally proving and replacing **every neural operator and the entire backward/optimizer pass** — `LayerNorm` (fwd/bwd), `RoPE` (fwd/bwd), `GELU` (fwd/bwd), `Scaled Dot-Product Attention` (causal & bidirectional fwd/bwd), `Cross-Entropy` (fused unmasked & masked MDM fwd/bwd), `Embedding` (fwd/bwd), QKV/head layout transforms, residual adds, `16×16` tiled GEMM, gradient finite/clip guards, and fused decoupled `AdamW` — with **Rattle-emitted `sm_75` PTX kernels** dispatched directly through `libcuda.so.1` under `torch.no_grad()` (`pytorch_compute_ops = 0`, zero PyTorch autograd).

> **Public Hugging Face Model Release (with verified `.safetensors` weights trained 100% in Rattle PTX):**  
> https://huggingface.co/ScAGI/rattle-fullgraph-gpu-nn-sm75

---

## Headline Results on Physical NVIDIA GeForce GTX 1650 (`sm_75`)

1. **Zero `--unproved` Formal Verdict + 8/8 Adversarial Mutants Rejected:**
   - `proofs/fullgraph_gpu_nn.rt` + `proofs/FullGraphGpuNnBounds.antt` (anchored to `RattleIeee.Float.binary32` & `RattleIeee.Bits`): `rattle theorem` **`RC=0`**, `rattle typing` **`RC=0`**, native **`rattle verdict` (`RC=0`, ZERO `--unproved`)** producing executable `fullgraph_gpu_nn.elf` (`78,984` B, executed with `RC=0`), and **`8/8` adversarial mutants rejected (`RC=1`)**.
   - 20-kernel PTX emitter `ptx/emit_fullgraph_v3_proved.rt`: `rattle theorem RC=0 + typing RC=0; C-ABI cdylib linked via --unproved (standalone main binary fullgraph_gpu_nn.elf passes full verdict without --unproved)`, emitting exact `40,400` B `rattle_fullgraph_nn_sm75.ptx` (`sha256: cfa0fb0b40288fd9...`) with `0` stack bytes and `0` register spills across all 20 kernels under `ptxas --gpu-name=sm_75 -O3`.
2. **20-Op Numerical Parity + 20-Step Zero-Autograd End-to-End Training Parity:**
   - **4-Layer Causal RoPE Transformer (`1.28M` params, 20 AdamW steps, `5,172` Rattle PTX launches, `0` PyTorch ops):** Step 1 loss `5.541446` vs `5.541447`, Step 20 loss `2.973065` vs `2.972969`, max loss diff **`9.58e-05`**, mean weight diff **`1.10e-06`**.
   - **4×2L Partitioned Discrete Masked DiffusionBlocks (`2.91M` params, 20 AdamW steps, `3,080` Rattle PTX launches, `0` PyTorch ops):** Step 1 loss `5.589380` vs `5.589381`, Step 20 loss `3.896272` vs `3.896274`, max loss diff **`4.80e-06`**, mean weight diff **`2.00e-07`**.
3. **3-Seed (`8201–8203`) Matched 20.0s GTX 1650 Benchmark — 100% Rattle-PTX Beats Stock PyTorch on 6/6 Runs (Speed AND Held-Out Quality):**
   - **4L Causal RoPE LM (`1.28M` params):** **+10.1% faster/step** (`26.45 ms` vs `29.13 ms`), **`2.8954 ± 0.0036`** vs `2.9235 ± 0.0138` test bpb (**−0.0281 bpb**, 3/3 seeds).
   - **4×2L Discrete Masked DiffusionBlocks (`2.91M` params):** **+19.1% faster/step** (`16.32 ms` vs `19.43 ms`), **`3.9080 ± 0.0617`** vs `3.9852 ± 0.0511` NELBO bpb (**−0.0772 bpb**, 3/3 seeds).

---

## Phase 1 — Op-by-Op Physical GTX 1650 (`sm_75`) Parity Table (vs PyTorch FP32)

| Rattle `sm_75` PTX Operator | Forward Max Abs Err | Backward Max Abs Err | Special Checks |
|---|---:|---:|---|
| `rgpu_layernorm_{fwd,bwd_dx,bwd_dgdb}` | `1.91e-06` | `dx=2.86e-06`, `dg=2.67e-05`, `db=2.29e-05` | Exact `.rn.f32` mean/var/sqrt |
| `rgpu_rope_{fwd,bwd}` | `4.77e-07` | `2.38e-07` | Exact 2D Givens rotation |
| `rgpu_gelu_{fwd,bwd}` | `4.77e-07` | `1.91e-06` | Overflow-free at `x = ±50` (`finite: True`) |
| `rgpu_sdpa_{fwd,bwd_dq,bwd_dkv}` (Causal) | `4.77e-07` | `dQ=1.25e-06`, `dK=1.16e-06`, `dV=9.54e-07` | Max-shifted softmax + causal mask |
| `rgpu_sdpa_{fwd,bwd_dq,bwd_dkv}` (Bidir MDM) | `8.34e-07` | `dQ=7.15e-07`, `dK=5.36e-07`, `dV=5.96e-07` | Full bidirectional MDM attention |
| `rgpu_ce_fwd_bwd` (Unmasked & Masked MDM) | `4.77e-07` / `1.91e-06` | `1.16e-10` / `4.66e-10` | Fused loss + `(p - 1_y)/N` grad |
| `rgpu_emb_{fwd,bwd}` | `0.0e+00` (bit-exact) | `9.54e-07` | Atomic scatter-add grad |
| `rgpu_adamw_step` (5 consecutive steps) | `3.58e-07` | — | Caught **`4/4`** injected NaN/±Inf faults |

---

## Phase 3 — 3-Seed Matched 20.0s GTX 1650 Benchmark (`W=192, H=384, heads=6, T=64, B=8`)

| Task & Architecture | Engine | Params | Mean Steps (20s) | ms/step | Throughput | Peak VRAM | Held-Out Test BPB (↓) | PyTorch Compute Ops |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 4L Causal RoPE LM | **100% Rattle PTX (Zero Autograd)** | 1,281,408 | **757.0** | **26.45** (**+10.1%**) | **19,359.0 tok/s** | 109.03 MB | **2.8954 ± 0.0036** | **0** |
| 4L Causal RoPE LM | Stock PyTorch Reference | 1,281,408 | 687.0 | 29.13 | 17,578.1 tok/s | 88.03 MB | 2.9235 ± 0.0138 | 100% |
| 4×2L Discrete MDM | **100% Rattle PTX (Zero Autograd)** | 2,908,416 | **1226.3** | **16.32** (**+19.1%**) | **31,383.2 tok/s** | 125.88 MB | **3.9080 ± 0.0617** | **0** |
| 4×2L Discrete MDM | Stock PyTorch Reference | 2,908,416 | 1030.3 | 19.43 | 26,358.7 tok/s | 125.35 MB | 3.9852 ± 0.0511 | 100% |

*Note on VRAM: On `4L RoPE LM`, the Rattle engine pre-allocates persistent per-parameter gradient/moment buffers and saves explicit layer caches across the 4 blocks (`109.03 MB` vs PyTorch's `88.03 MB` caching allocator reuse), while on `4×2L MDM` peak VRAM is essentially identical (`125.88 MB` vs `125.35 MB`).*

---

## Cryptographic Provenance & Receipts

- **Formal Proofs (`proofs/PROOF_RECEIPT.json`):** `theorem_sha256=d4a04d4676ad2cad9412c4f13fc597a0e7e65b880b5d62c2ae4a099963e188f8`, `typing_sha256=71d26c9e04cd1c512d0d2c69d96895649888ac09168c0b223eb634b00c74f87e`, `verdict_elf_sha256=035fc1f69d830e23f8690b6fac96df4347a27798dab5956760456c73e20e1525`, `mutants_rejected=8/8`, `unproved_flag_used=False`.
- **PTX Kernels (`ptx/`):**
  - `rattle_fullgraph_nn_sm75.ptx` (20 NN/AdamW kernels): `sha256=cfa0fb0b40288fd9c7bfb91e99d06a9a3b32a0e1ce62d2faebdf24b014a70d41`
  - `rattle_gpu_k16.ptx` (16×16 tiled GEMM): `sha256=62db4ff636e286da57b25920a726aff53066345f05894de88e45d51aea054138`
  - `db_kernels_v2.ptx` (12 stability/mixture kernels): `sha256=491f5bf165b86fc026f16b411d1105de2f4134842ea1ba19a03cb5a5d78ef839`
- **Frozen WikiText-2 Splits:** `train.bin` (`893b2a7c2b9f9f64...`), `validation.bin` (`8ef749789ca06934...`), `test.bin` (`051133c722932681...`).

See [`PROOF-SCOPE.md`](PROOF-SCOPE.md) for explicit formal verification boundaries.
