# Pure-Rattle Backward-Compute Optimizer (906B)

Formally proved pure-Rattle (`#![dialect(Rattle)]`, `#[total]`) module at
`rattle/experiments/backward-compute-opt/` covering three core backward-pass
optimizations for `906B` `bin8 top-1 MoE` training (`560 layers`, `d = 8192`,
`2–3 experts/layer`, `body_bytes = 452,313,743,360`).

## Verified 906B Context (2026-12-23)

- Step `#10,283` (`2,048` tokens): `70.2 min` (`4,212 s`)
- Step `#10,308` (`8,192` tokens, committed `11:47 UTC`, loss `5.9155`): `72.8 min` (`4,368 s`)
- Exact affine integer timing model in nanoseconds (zero rounding error):
  - `fixed_ns = 4,160,000,000,000` (`4,160 s`)
  - `per_tok_ns = 25,390,625` (`25.390625 ms/token`)
  - `2,048` tokens: `4,212 s` (`0.4862 tok/s`)
  - `8,192` tokens: `4,368 s` (`1.8755 tok/s`, **3.86×** vs `2,048`)
  - `16,384` tokens (projected): `4,576 s` (`76.27 min`, `3.5804 tok/s`, **7.36×** vs `2,048`)

## Modules & Proofs (`22` `#[total]` functions, `49` `ensures` theorems)

1. **Selective activation checkpointing / rematerialization planner** (`usable_activation_budget`, `stored_layers_count`, `recomputed_layers_count`, `checkpoint_peak_bytes`, `checkpoint_memory_safe`, `checkpoint_monotone_recompute`)
   - Proves `peak_bytes + reserve_bytes <= vram_budget + ram_offload_budget`, exact layer conservation (`stored + recomputed == 560`), and universal monotonicity (more memory never forces more recomputation).
   - Example 906B activation stack (`64 MiB/layer`, `35 GiB` full stack, `2 GiB` reserve):
     - `8 GiB` VRAM only (`6 GiB` usable): `96` stored / `464` recomputed (`6 GiB` peak)
     - `8 + 8 = 16 GiB` (`14 GiB` usable): `224` stored / `336` recomputed
     - `8 + 24 = 32 GiB` (`30 GiB` usable): `480` stored / `80` recomputed
     - `8 + 56 = 64 GiB` (`62 GiB` usable): `560` stored / `0` recomputed (`35 GiB` peak)

2. **Exact sparse MoE backward expert-skip guard (top-1 routing)** (`moe_should_execute_expert`, `moe_skip_exact_zero_grad`, `moe_executed_3`, `moe_skipped_3`, `moe_partition_conserved_3`, `moe_executed_2`, `moe_skipped_2`, `moe_partition_conserved_2`, `moe_layer_work_saved_bytes`)
   - Proves active experts (`routed_tokens > 0`) are never skipped, only `routed_tokens == 0` experts are skipped (exact zero gradient), `executed + skipped == total_experts` for both 2- and 3-expert layers, and exact backward-work byte conservation.

3. **Micro-batch & token-accumulation amortization scheduler** (`microbatch_full_count`, `microbatch_remainder`, `microbatch_tokens_conserved`, `step_time_ns`, `amortization_throughput_strictly_better`, `microbatch_memory_admitted`)
   - Proves exact token conservation (`full_batches * micro_tokens + remainder == target_tokens`), universal strict throughput monotonicity when amortizing fixed overhead, and peak micro-batch memory admission.

## Verification

- `rattle theorem`: `RC=0` (`sha256: 51aafea27a545f647165599999d9a7e6f062fe0168e201e1e45611526e2660ed`)
- `rattle typing`: `RC=0` (`sha256: 6284a1d954053c1ebb114fcb9f9ca5e56448ba24d123ca1a9a2643328f95b67d`)
- Negative mutants: `7/7` rejected (`RC=1`)
  - `skip_active_expert`
  - `drop_layer_from_conservation`
  - `exceed_memory_reserve`
  - `break_token_conservation`
  - `invert_checkpoint_monotonicity`
  - `zero_expert_claims_one_token_zero_grad`
  - `understate_step_time_fixed`
- Pure-Rattle CPU binary (`build.sh` -> `src/main.rt`): `EXIT=0`
