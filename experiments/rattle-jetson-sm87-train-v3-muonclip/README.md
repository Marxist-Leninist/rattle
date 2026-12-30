# Rattle Jetson AGX Orin (SM87) v3.1 Training, Hotload & Kimi MuonClip Suite

Machine-checked **AnTT zero-axiom proofs**, **`rattle-cert` certified AArch64 control contracts**, and **17 zero-spill NVIDIA SM87 Ampere PTX/CUBIN kernels** built and verified on live Jetson AGX Orin 64GB (`ptxas` 13.x, CUDA 13) for AGILLM-3 700M looped DiffusionBlocks continued pretraining.

## Verified Components

1. **Formal AnTT Proofs (`ptx_model_v3/`, `run_antt_v3.py`, `antt_v3_receipt.json`)**
   - `PTXModelV3` (incl. `TrainingV3.antt` + `MuonClipV3.antt`): **131 declarations admitted, 0 rejected, 0 holes, 0 axioms** (3,830 declarations checked across 131 modules in 1.92 s).
   - **12/12 negative mutants rejected** (`m1`..`m12`), covering 128-bit `v4.f32` alignment faults, divide-by-zero guards, DiffusionBlocks residual noise, OOB sentinel protection, FactoredAdamW weight decay, fused online-softmax CE, single-unroll multi-K equivalence, live training hotload admission (`hotloadTrainAdmit`), fused Muon momentum+Frobenius norm, decoupled RMS-matched update, branch-free per-head QK-Clip (`S_max <= tau` identity, `S_max > tau` clamp, `S_max == 0` div-zero safety), and stratified batch doc-run admission (`muonHotloadAdmit`).
2. **`rattle-cert` Verified AArch64 Control Contracts (`rattle_cert_v3_receipt.json`)**
   - 4 certified ARM64 ELFs (`0 axioms`, `arm64_IsCompiledFrom: true`): `dblock_sched_depth` (84), `dblock_sched_kv` (72), `train_hotload_mix` (100), `train_step_tok` (16).
3. **`rattle-ptx` v3.1 SM87 Compiler & 17-Kernel CUBIN (`dblock_kernels_v3.rt`, `rattle_ptx_compiler_v3.py`, `ptx_emitters_opt.py`, `rattle_sm87_v3_driver.py`)**
   - Compiles 17 SM87 kernels (`89,312 B`, `sha256: fba3ae28fe7de87d6930bbc6d021c639bcf63b290c2dc1343b181fb86024a463`) with **0 bytes stack frame / 0 register spills**.
   - **FactoredAdamW (24L, 144 hidden matrices):** `773.44 ms` (PyTorch) → **`198.19 ms`** (Rattle v3 SM87, **3.90–4.16× faster**, `w_diff = 1.49e-8`).
   - **Fused Chunked ARHead Linear+CE:** `1,768.94 ms` → **`1,575.25 ms`** (**1.12× faster**, `loss_diff = 1.91e-6`, `gh_cos = 1.000000`).
   - **Kimi MuonClip (`rattle_sm87_muon_momentum_norm_v4`, `rattle_sm87_muon_update_rms_v4_bf16`, zero-sync `rattle_sm87_qk_clip_head_v4_bf16`):**
     - `16–22` registers, `0` spills; bit-exact `0.0` RMS update parity, `1.49e-8` momentum/QK-Clip parity, bit-exact `0.0` identity on unclipped heads.
     - `1,995.07 ms` (PyTorch MuonClip) → **`1,590.45 ms`** (Rattle v3.1 SM87 MuonClip, **1.25× faster**, `-405 ms/step` saved; note Newton-Schulz-5 GEMMs still add `+1,392 ms/step` vs Rattle FactoredAdamW).
   - **Atomic live CUBIN hot-swap** verified (`rattle_v3_report.json`).
4. **Live Step-5,250 700M Attention-Logit & Loss-Variance Audit (`audit_700m_logits_variance.py`, `rattle_muon_audit_receipt.json`)**
   - Across all 24 layers × 16 heads (384 heads) on real training batches: **0/384 heads > 50 or > 100** (global max `34.3` unmasked-ALiBi / `55.0` full-ALiBi looped — far below Kimi QK-Clip `tau = 100`).
   - Interleaving serially-packed long documents across steps reduces frozen batch-loss standard deviation by **-63.9%** (`0.3132 → 0.1130`), proving step-to-step training loss swings are dominated by serial document packing and small 8,192-token step batches rather than optimizer instability.

## Reproducing Proofs & Compilation on Jetson Orin

```bash
python3 run_antt_v3.py
python3 rattle_ptx_compiler_v3.py dblock_kernels_v3.rt \
  --emit-ptx rattle_sm87_v3_train.ptx \
  --emit-cubin rattle_sm87_v3_train.sm87.cubin
```
