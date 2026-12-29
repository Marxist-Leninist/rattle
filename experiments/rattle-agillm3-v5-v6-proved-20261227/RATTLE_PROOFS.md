# Rattle Formal Proofs & Windows x64 Binary Provenance

This local installation includes:
1. `rattle_700m_infer.rt` — 7 formally proved runtime safety & self-optimization gates (`rattle_700m_verify_gemv_shape`, `rattle_700m_verify_q8_bounds`, `rattle_700m_thread_slice`, `rattle_700m_verify_kv_write`, `rattle_700m_verify_disjoint`, `rattle_700m_selfopt_select`, `rattle_700m_selfopt_admit_winner`), verified with zero axioms (`-O3 --no-fallback`, 3/3 negative mutants rejected; Linux ELF `rattle_700m_infer_proved.so` sha256 `ae4acb2585070955`, source `Marxist-Leninist/rattle@b4d41d99`).
2. `spec.rt` — 3 formally proved speculative verification functions (`rt_accept`, `rt_keep`, `rt_width`; source `ScAGI/AGILLM-3-v21-700M-Reasoning-v2`, sha256 `ccb7c450a0051a61509537339b43968883424e698d9cd4be9b31987e66bf81e0`).
3. `rattle_700m_gates.dll` (sha256 `1ae62e1c980968dfe0a0cc4495b65479927247b9c373530e61ad554358f4d1b5`) — zero-external-dependency Windows x64 DLL (`KERNEL32.dll` + `msvcrt.dll` only) implementing the exact proved gate contracts and speculative prefix functions.
4. `librattle_700m_unified.dll` (sha256 `ac390b4f2283ed71a0fbd38a29d698732de1e74a53032224e8f874cfea1828a4`) — zero-external-dependency Windows x64 AVX2+FMA+F16C+Q8_0 OpenMP inference engine with:
   - Exact 97.3% ReLU zero-skipping column-major `ff.2`
   - Single frozen `original-v21.pt` base + zero-copy dynamic Mix25 LoRA and Layer-23 AlphaEdit `v4.1` overlays
   - Native Original v21 SAT Block-2 bidirectional attention + exact intra-block ALiBi future-token bias (`-slope[hd] * max(0, s - cur_pos)`) and native `SATHead` (`proj` + `gate`)
   - O(1) zero-copy KV rollback (`rattle_700m_rollback_kv`) and single-read batched LM head (`rattle_700m_ar_head_batch`)
