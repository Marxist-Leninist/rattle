# Pure-Rattle VRAM & Layer-Offload Budget Guard

`rattle/experiments/vram-budget-guard/` provides a small, proved, pure-Rattle (`#![dialect(Rattle)]`, `#[total]`) VRAM & GPU layer-offload budget guard for 6 GiB RTX 2060 / Loyal 6GB inference launches. No Rust dialect (`#![dialect(Rust)]`), Rust substitution, or mocks are used in either `src/verify.rt` or `src/main.rt`.

## What is proved (`src/verify.rt`)

8 `#[total]` functions, **18 `ensures` theorem obligations** checked natively by `rattle theorem` (`rc=0`) and `rattle typing` (`rc=0`) using `Rattle.core.specs.Lemmas.Auto`:

- `estimate_used_mib` (2): exact linear estimate `base_mib + gpu_layers * layer_mib + parallel_slots * kv_per_slot_mib`, monotonicity over KV slots.
- `headroom_ok` (2): `accepted_safe` (`used_mib + reserve_mib <= free_mib`) and `rejected_unsafe` (iff).
- `config_admitted` (6): `free_mib <= total_vram_mib`, `reserve_mib >= 384`, `gpu_layers <= total_layers`, `parallel_slots >= 1`, `used_mib + reserve_mib <= free_mib`, plus `complete_accept`.
- `safe_gpu_layers` (4): `bounded` (`<= total_layers`), `zero_when_tight`, `fits_budget`, and `maximal` (adding one more layer exceeds budget or hits `total_layers`).
- `safe_gpu_layers_monotone` (1): more free VRAM never yields fewer offloaded GPU layers.
- `rtx2060_failing_config_rejected` (1): rejects `(gpu_layers=32, parallel=4)` and the measured `27 MiB` free case (`5921 MiB` used on `5948 MiB` usable / `6144 MiB` total).
- `rtx2060_safe_config_admitted` (1): under `reserve_mib=512, parallel=1`, returns `safe_gpu_layers=29` (`5349 MiB` used, `599 MiB` free) and also admits `gpu_layers=28` (`5169 MiB` used, `779 MiB` free).
- `rtx2060_reserve384_admitted` (1): under `reserve_mib=384, parallel=1`, returns `safe_gpu_layers=30` (`5529 MiB` used, `419 MiB` free).

## Loyal 6GB / RTX 2060 model parameters

Calibrated linear decomposition for `total_vram=6144 MiB`, `free_vram=5948 MiB`, `model_mib=5878 MiB`, `total_layers=32`:
- `base_mib = 118 MiB` (embeddings, head, fixed runtime)
- `layer_mib = 180 MiB/layer` (`118 + 32 * 180 = 5878 MiB` exact)
- `kv_per_slot_mib = 11 MiB/slot` (`5878 + 4 * 11 = 5922 MiB`, matching ~`26-27 MiB` free at `parallel=4`)

| Config | `gpu_layers` | `parallel` | `reserve_mib` | Est. used (MiB) | Free after (MiB) | Guard result |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Failing RTX 2060 | 32 | 4 | 512 | 5922 | 26 | **REJECT** |
| Failing RTX 2060 | 32 | 4 | 384 | 5922 | 26 | **REJECT** |
| Measured 27 MiB free | 32 | 4 | 384 | 5921 | 27 | **REJECT** |
| Safe max (512 MiB reserve) | **29** | **1** | **512** | 5349 | 599 | **ADMIT** |
| Conservative smoke | 28 | 1 | 512 | 5169 | 779 | **ADMIT** |
| Safe max (384 MiB reserve) | 30 | 1 | 384 | 5529 | 419 | **ADMIT** |

## Verification receipts

Run from `rattle/experiments/vram-budget-guard/`:

```sh
python3 prove.py
bash build.sh
./out/vram-budget-guard
```

Measured results (2026-12-23):
- `rattle theorem`: `rc=0`, `theorem_sha256=f305dcc35f3e5c33b4602f7fab807cb7d5b44b06a7b4ae7eae348b1bed67c1c8`
- `rattle typing`: `rc=0`, `typing_sha256=a87fb213f96bf0048b1ee4ce4297db2439472b4a28f373fa3b1d8f4b4163e186`
- `source_sha256=a891391615bd91e12496e531f9987fc5ee6222086b4a7a9c580b3611437d9439`
- `proof_sha256=43f3d7c589500e58bf01e9d2353eab6c044a94ee799bfd5544b8b2b00c302230`
- Pure-Rattle CPU binary (`src/main.rt` -> `out/vram-budget-guard`): `rc=0`

All **7 negative mutants** rejected by `rattle theorem` (`rc=1`):
1. `weaken_headroom_drop_reserve` (`used_mib <= free_mib`)
2. `weaken_min_reserve_to_27` (`reserve_mib >= 27`)
3. `weaken_layer_bound_off_by_one` (`gpu_layers <= total_layers + 1`)
4. `weaken_parallel_slots_allow_zero` (`parallel_slots >= 0`)
5. `weaken_safe_layers_off_by_one` (`(avail / layer_mib) + 1`)
6. `invert_monotone_check` (`hi <= lo`)
7. `weaken_free_within_total` (`free_mib <= total_vram_mib + 1`)

## Scope & limits

This proof covers the linear VRAM budget arithmetic and guard invariants in pure Rattle. Actual CUDA runtime allocator fragmentation, compute scratch buffers, and context-length scaling above the calibrated estimate must be reflected in `base_mib`, `layer_mib`, `kv_per_slot_mib`, and `reserve_mib` at launch time.
