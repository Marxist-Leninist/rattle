# Pure-Rattle Training I/O, Inference Cache, Dynamic RAM & Mid-Step Hotload Optimizer

Formally proved pure-Rattle (`#![dialect(Rattle)]`, `#[total]`) module on branch `experiments/rattle-io-cache-optimizer` (branched cleanly from `experiments/rattle-vram-budget-guard` commit `44e2d83621869fcc74d87bf56c82cd889adf15a9`).

No `#![dialect(Rust)]`, no Rust substitution, no mocks. Does not modify `main`, `experiments/gpu-ptx-tq1-hadamard`, `experiments/rattle-vram-budget-guard`, live trainer `vast:58892275`, or serving host `vast:63403177`.

## Layout

- `src/verify.rt` — 28 `#[total]` pure-Rattle functions with 73 `ensures` theorem obligations across 4 parts.
- `proofs/Lib.antt` — proof library importing `Rattle.core.specs.Lemmas.Auto`.
- `src/main.rt` — standalone pure-Rattle CPU binary exercising every invariant and live 906B witness.
- `build.sh` — compiles `io_cache_optimizer_verify` and `io_cache_optimizer_cli` into `out/io-cache-optimizer`.
- `prove.py` — runs native `rattle theorem` + `rattle typing` and 19 negative mutants (each required to fail with `RC=1`).

## 1. Training WAL-Coalescing & I/O Budget Guard (`compact-symlog4-906b`, `vast:58892275`)

Live baseline observed at `2026-12-23T11:44:08Z`:

| Metric | Live Value | Notes |
| --- | --- | --- |
| Legacy int8 step time | `1610.4s` (`26.8 min`) | Reference |
| Compact `symlog4-906b` `body_bytes` | `452,313,743,360` (~421 GiB) | Model body |
| Old hardcoded `ram_budget_bytes` | `8,589,934,592` (8 GiB) | Replaced by dynamic sizing (Part 3) |
| Step `10307` duration | `3711.71s` (~61.9 min) | Live |
| Step `10308` `backward_wal_commit` | `19,210.3s` (~320.2 min) | Live bottleneck |
| `read_gb` / `write_gb` | `7870.73` / `1085.525` | `17.40x` read amp / `2.40x` write amp vs `body_bytes` |
| Fragmented `wal_files` | `3939` | Avg shard `275,583,904` bytes |

Coalesced sequential slab counts (`ceil(bytes / slab_bytes)`):

| Slab Size | `body_bytes` Slabs | `write_bytes` Slabs | Reduction vs `3939` |
| --- | --- | --- | --- |
| 1 GiB | `422` | `1011` | `3.90x` fewer files |
| 4 GiB | `106` | `253` | `15.57x` fewer files |
| 8 GiB | `53` | `127` | `31.02x` fewer files |

Proved functions: `wal_shard_merge_bytes`, `coalesce_wal_files`, `wal_files_bounded`, `wal_files_monotone_slab`, `ram_pin_admitted`, `wal_io_guard_admitted`, `train_906b_live_witness`.

## 2. Inference Hot-Expert Cache Pinning (`63403177`, RTX 2080 Ti)

Live baseline observed at `2026-12-23T11:44:08Z`:

| Metric | Live Value |
| --- | --- |
| `packed_total_bytes` | `113,892,092,928` |
| `cache_budget_bytes` | `8,412,528,640` |
| `resident_bytes` | `206,466,048` (`466` cached matrices, `1` pinned) |
| `cache_hits` / `cache_misses` | `943` / `4010` (`4953` total, `1903` bps ≈ `19.04%`) |
| `uploaded_bytes` | `106,178,150,400` (`13.756s` prefill for 1 prompt token, `0.034 tok/s`) |
| Witness PCIe savings (19% → 80% hit rate) | `79,963,750,400` bytes avoided (`26,214,400,000` bytes remaining) |

Proved functions: `cache_budget_ok`, `cache_admit_slot`, `can_evict_slot`, `cache_access_conserved`, `hit_rate_bps`, `pcie_upload_bounded`, `pcie_savings_bytes`, `infer_63403177_live_witness`.

## 3. Dynamic Host-RAM Offload Sizing (No Hardcoded 8 GiB Cap)

`dynamic_ram_offload_budget(total_ram_bytes, available_ram_bytes, os_reserve_bytes, configured_cap_bytes, body_bytes)` returns `min(available_ram_bytes - os_reserve_bytes, body_bytes)` (0 when `available_ram_bytes <= os_reserve_bytes`), respecting an explicit caller `configured_cap_bytes > 0` without any hardcoded 8 GiB ceiling.

With `os_reserve_bytes = 8 GiB` and `body_bytes = 452,313,743,360` (~421 GiB):

| Host RAM | Effective Budget | Bytes | vs Old 8 GiB Cap |
| --- | --- | --- | --- |
| 16 GiB | `8 GiB` | `8,589,934,592` | `1.0x` |
| 32 GiB | `24 GiB` | `25,769,803,776` | `3.0x` |
| 64 GiB | `56 GiB` | `60,129,542,144` | `7.0x` |
| 128 GiB | `120 GiB` | `128,849,018,880` | `15.0x` |
| 128 GiB (explicit 32 GiB cap) | `32 GiB` | `34,359,738,368` | `4.0x` |
| Tight RAM (`avail == os_reserve`) | `0 GiB` | `0` | Safe OOM floor |

Proved functions: `dynamic_ram_offload_budget`, `dynamic_ram_budget_monotone`, `dynamic_ram_examples_witness`.

## 4. Mid-Step Safe-Point, Live Config Hot-Reload & Artifact Hotloading

Phases encoded as `u64`: `0=FORWARD`, `1=BACKWARD_LAYER`, `2=WAL_STAGE`, `3=WAL_COMMIT`, `4=SAFE_POINT`, `5=OPTIMIZER_STEP`, `6=RELOADED`, `7=ROLLED_BACK`.

Proved invariants:
- Config reloads and artifact hotloads are admitted **only** at `SAFE_POINT` (`phase == 4`), never during `WAL_COMMIT` (`3`) or `OPTIMIZER_STEP` (`5`).
- `completed_layers` and `committed_wal_segments` are strictly monotone across reloads and rollbacks.
- Invalid mid-step config updates (e.g., `60 GiB` on a `64 GiB` host violating the `8 GiB` OS reserve) transition atomically to `ROLLED_BACK` (`7`), preserving the previous valid budget (`8 GiB`) and all committed progress (`layer=42`, `wal_segments=128`).
- Live artifact hotloading requires exact ABI match (`candidate_abi == active_abi`), content verification (`verified == 1`), and passing smoke check (`smoke_ok == 1`).
- Old in-flight handles may only be reclaimed/unloaded after a committed swap at `SAFE_POINT` (`4`) with `active_refcount == 0`.

CPU trace verified in `src/main.rt`:
- `SAFE_POINT` (`4`) upgrade `8 GiB -> 56 GiB` on 64 GiB host → `RELOADED` (`6`), active budget `56 GiB`.
- Reload attempted during `WAL_COMMIT` (`3`) or `OPTIMIZER_STEP` (`5`) → blocked, phase and budget unchanged.
- Bad `60 GiB` reload at `SAFE_POINT` (`4`) → `ROLLED_BACK` (`7`), keeps `8 GiB`, preserves layer `42` and `128` WAL segments.
- Hotload `handle 1 -> 2` (`ABI=1`, `verified=1`, `smoke_ok=1`) at `SAFE_POINT` (`4`) → active handle `2`; ABI mismatch, unverified hash, or failed smoke check atomically preserves handle `1`.
- Unload blocked when `active_refcount > 0`; allowed when `active_refcount == 0`.

Proved functions: `is_valid_phase`, `can_apply_midstep_reload`, `midstep_progress_preserved`, `midstep_ram_reload_valid`, `midstep_reload_next_phase`, `midstep_reload_active_budget`, `can_hotload_artifact`, `can_unload_old_handle`, `hotload_active_handle`, `midstep_hotload_witness`.

## Verification Receipts

- `theorem_rc`: `0`
- `typing_rc`: `0`
- `theorem_sha256`: `3dbba0c1bdbd6f116f19164547e3a6bbdf280e4c13a488ac9082c7b9efc525eb`
- `typing_sha256`: `444328a635872b948089858b9bb9e57f9e5a6015217ccb8541783b3290c3658f`
- `source_sha256`: `4c8ade41581dce5d383ce846d0e8e48c148144764b258ca8088b3db974b51ecf`
- `proof_sha256`: `43f3d7c589500e58bf01e9d2353eab6c044a94ee799bfd5544b8b2b00c302230`
- Negative mutants: `19/19` rejected with `RC=1`
- Pure-Rattle CPU binary (`out/io-cache-optimizer`): `CLI_RC=0`

## Running

```bash
python3 prove.py
bash build.sh
./out/io-cache-optimizer
```

## 5. Native C-ABI Shared Library & Trainer Mid-Step Hotload Integration

- `src/export.rt` — thin `extern "C"` exports for 14 proved functions from `src/verify.rt` (enforcing `requires` bounds before delegating).
- `build_shared.py` — compiles `librattle_io_cache.so` via Rattle (`bodies -> object -O3 -> imports -> image.so -> link`), runs 22 C-ABI smoke checks, and emits `out/shared/shared_receipt.json` pinning `verify.rt`, `export.rt`, and `librattle_io_cache.so` SHA-256 hashes.
- `runtime/faa364_midstep_hotload.py` — verified `ctypes` runtime bridge (`RattleIOCacheGate`), cgroup-aware dynamic host-RAM offload sizing (removing hardcoded 8 GiB offload and 45 GB host limits), `ArtifactSlot` live `.so` hotloading (ABI + SHA-256 + smoke check + refcount-gated unload + atomic rollback), and `MidStepController` for O(1)-idle segment-boundary safe points (`set_ram_budget`, `recompute_ram_budget`, `pause`/`resume`, `hotload_artifact`).
- `runtime/faa364_production.patch` — opt-in patch (`SG_FAA364_DYNAMIC_RAM=1`, `SG_FAA364_RATTLE_MIDSTEP=1`) adding dynamic RAM sizing, transactional coldest-first `Spill.shrink_to_budget(budget)`, and segment safe-point hooks to `activation_offload.py` and `faa364_windows.py`.
- `runtime/test_midstep_hotload.py` — end-to-end verification suite (receipt tamper rejection, dynamic host-RAM sizing, mid-step resize + coldest-first eviction + pause/resume + v1→v2→v3 `.so` hotload + bad-SHA/bad-ABI rollback + WAL/OPT phase blocking + refcount-gated unload, plus optional bit-exact PyTorch multi-segment forward/backward parity check via `FAA364_ISOLATED_DIR`).

```bash
python3 build_shared.py
python3 runtime/test_midstep_hotload.py
```

### Window epochs and I/O failure behavior

The dynamic host limit uses the existing Rattle budget gate with effective
total RAM as the planning ceiling. The legacy 45 GB limit is not a floor in
dynamic mode; reload commands also cap reported availability at effective total.
A step opens an explicit progress epoch before its first forward segment. The
controller retains control sequence and registered slots across steps, but layer
and WAL progress are monotonic only within that step's epoch. Publish control
files after initialization: a file already present at startup is ignored, so a
leftover pause is not replayed. This is not a durable command journal.

A shrink waits for pending saves, writes and fsyncs the selected activations
without releasing their RAM buffers, and links all staged files into place
without replacing existing files. Only then does it update indexing, free the
references, and change the budget. A recoverable I/O failure leaves the old
budget and original RAM activations intact; it removes files it published if
the filesystem still permits cleanup. A failure to write status does not undo
an already-applied command. No continuous or crash-safe trainer recovery is
established: activations are transient, and abandoned staging files may need
ordinary operator cleanup after a process or machine failure.

The patched trainer creates the controller but does **not** register a native
artifact consumer. Library swapping is tested in the standalone harness, not
enabled in the production patch. This patch does not introduce a new proof
claim: Rattle supplies the existing numeric and within-epoch progress gates;
Python and filesystem behavior are tested separately.

```sh
python3 runtime/test_hotload_regressions.py   # contract double; no native theorem claim
python3 runtime/test_midstep_hotload.py       # requires existing verified shared library
# Set FAA364_ISOLATED_DIR to a directory with orig/ and patched/ trainer modules
# to exercise the actual patched Spill writer, ENOSPC rollback, and tensor parity.
```
