# Jetson + MSI + Vast 3-Node Coupled DiffusionBlocks Rattle Suite

Formally verified Rattle PTX kernels, AnTT proof suite, and CUDA driver wrappers for 3-node heterogeneous coupled DiffusionBlocks training across:

- **Hub (`sm_87`, Jetson AGX Orin 64 GB)**: 5 PTX kernels in `sm_87.ptx` (`src/lib.rt`)
  - `rattle_clb_int4_stats_sm87` — warp-reduced alignment inner product & norms directly on packed 4-bit INT4 worker deltas
  - `rattle_clb_int4_merge_bf16_sm87` — single-worker FP32 master + BF16 weight fused INT4 update
  - `rattle_clb_pack_bf16_to_fp16_sm87` — 128-bit vectorized BF16 -> FP16 core sync packer
  - `rattle_clb_int4_peer_dot_sm87` — inter-worker cosine consensus (`cos(d_worker1, d_worker2)`) directly on packed INT4
  - `rattle_clb_int4_dual_merge_bf16_sm87` — single-pass fused 2-worker FP32 master + BF16 weight merge (halves global memory traffic vs. two passes)
- **Worker (`sm_75`, Turing GTX 1660 SUPER / RTX 2060)**: 2 PTX kernels in `sm_75.ptx` (`src/sm75.rt`)
  - `rattle_clb_pack_int4_sm75` — 8-wide packed INT4 delta quantizer (`0.126 ms` / 4M params, bit-exact)
  - `rattle_clb_inv_edm_weight_sm75` — inverse-EDM SNR weighting `u / (u + c^2)` (`c^2 = 0.0625`, `max_err = 0.0`)

## Formal Verification (`proof/src/CLBThreeNode.antt`)

Checked by AnTT with **0 holes**, **0 axioms**, **0 trust postulates**, and **10/10 adversarial negative mutants rejected**:

- Fused dual-merge PTX semantics (`dualMergeFusedExact`) and OOB thread-guard safety (`oob_guard_removed`, `dual_fma_dropped`)
- 128-bit `ld.global.v4.f32` alignment safety (`vec128Exact`, `vec128MisalignedFaults`)
- 3-node consensus boost admission (`consensusAcceptsAlignedTriad`, rejecting zero-hub-motion, peer disagreement, and `alpha > 50%`)
- Per-tensor positive-alignment rescue gate (`perTensorAcceptsPositive`, rejecting negative dot products and excessive step scales)
- Exhaustive coverage of all 8 partial-node connectivity states `(J, M, V) in {0, 1}^3` (`allEightClusterStatesCovered`, `fallbackMVUsesRelayWhenJetsonDown`, `fallback3MeshOffWhenVastDown`)
- Bounded offline replay cap (`offlineCapEnforcedAt64`) and worker inference-yield / VRAM-floor admission guards (`vastYieldsWhenInferBusy`, `vastYieldsWhenVramLow`, `vastAdmitsWhenSafe`)

## Verification Commands

Source integrity check (no GPU, binaries, or network required):

```sh
python3 -B rattle/examples/jetson_multinode_3node/check_release.py
```

Host-side PTX contract check (and optional silicon verification on compiled local CUBINs):

```sh
python3 -B rattle/examples/jetson_multinode_3node/test_driver.py
python3 -B rattle/examples/jetson_multinode_3node/test_driver.py --sm87-dir /path/to/sm87_build
python3 -B rattle/examples/jetson_multinode_3node/test_driver.py --sm75-dir /path/to/sm75_build
```

AnTT formal proof and 10/10 negative-mutant verification:

```sh
python3 -B rattle/examples/jetson_multinode_3node/check_proof.py --antt /path/to/antt
```

Compiled `.cubin` binaries are excluded from this source package; rebuild locally with `ptxas -arch=sm_87 -O3 sm_87.ptx` or `ptxas -arch=sm_75 -O3 sm_75.ptx` and verify digests against `manifest.json`.
