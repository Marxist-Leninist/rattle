# Rattle Linux 6.8 Deep Kernel Verification Suite (Phase 2)

Extending our [Phase-1 Linux 6.8 Core Kernel Proof](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-linux-kernel-proof-20261225/experiments/rattle_linux_kernel_proof) (Syscall ABI/`access_ok`, VMA `mmap`/`mprotect`/`munmap`, FD table, Cred/Caps/Seccomp-BPF, EEVDF scheduler), this Phase-2 suite formally verifies **four deeper, high-CVE-density Linux 6.8 x86-64 kernel subsystems** in dependent-typed AnTT + safe Rattle, compiles unconditionally via `rattle-cdylib verdict -O3 --no-fallback` (**zero `--unproved`, zero FFI import axioms**), pairs it with a **0-axiom standalone `RattleLinuxHost` x86-64 ELF**, rejects **10/10 fail-closed adversarial mutants**, and **differentially validates live against running Linux `6.8.0-107-generic x86_64`** (`SYS_bpf`, `SYS_io_uring_*`, `/proc/self/pagemap`, and `SYS_membarrier`).

> **Scope honesty:** This formally proves an executable Rattle/AnTT model of these 4 deep Linux 6.8 subsystems (33 AnTT theorems + 316 MIR/contract goals + 27 standalone ELF goals) and differentially tests it live against Linux 6.8 syscalls and kernel tables; it does **not** formally verify the 35M+ lines of upstream Linux C/assembly source. See [`PROOF-SCOPE.md`](./PROOF-SCOPE.md) for the exact theorem inventory, model boundaries, and Trusted Computing Base (TCB).

---

## Deep Subsystems Verified

| # | Linux 6.8 Subsystem | Upstream Reference | Key AnTT Theorems (`proof/LinuxDeepProof.antt`) | Proved C-ABI Exports (`src/linux_deep_proved.rt`) | Live Linux 6.8 Differential Validation |
|---|---|---|---|---|---|
| 1 | **eBPF Verifier & `tnum` Abstract Domain** | `kernel/bpf/verifier.c`, `kernel/bpf/tnum.c` | `thm_tnum_const_sound`, `thm_tnum_add_sound`, `thm_tnum_intersect_interval_sound`, `thm_tnum_intersect_empty_unsat`, `thm_bpf_stack_access_safe`, `thm_bpf_map_bounds_no_oob`, `thm_bpf_dag_fuel_strict_decrease`, `thm_bpf_uninit_reg_rejected`, `thm_bpf_exit_blocks_ptr_leak` | `rattle_linux_bpf_tnum_op`, `rattle_linux_bpf_verify_prog` | **10,000** binary + **6,000** shift/subreg `tnum` soundness checks (`0` violations) + **36/36** live `SYS_bpf(BPF_PROG_LOAD)` parity (16 valid accepted, 20 adversarial rejected) + **4** stricter-than-root info-leak blocks + 4 map-pointer OOB checks |
| 2 | **`io_uring` Ring Protocol & Fixed-Buffer Safety** | `io_uring/io_uring.c`, `uapi/linux/io_uring.h` | `thm_uring_u32_wrap_distance_exact`, `thm_uring_mask_index_in_bounds`, `thm_uring_submit_preserves_cap`, `thm_uring_complete_conserves_fifo`, `thm_uring_regbuf_bounds_no_wrap`, `thm_uring_unregister_blocks_uaf` | `rattle_linux_uring_step` | Live `SYS_io_uring_setup(8, 16)` + `mmap` kernel rings + `IORING_REGISTER_BUFFERS` + **48** lockstep `NOP`/`WRITE_FIXED`/`READ_FIXED` ops across 6 SQ ring wraparounds + live OOB `-EFAULT` parity + in-flight unregister `-EBUSY` UAF block + explicit `u32` wraparound (`0xfffffffc -> 4`) |
| 3 | **x86-64 4-Level Hardware Page Table Walker** | `arch/x86/include/asm/pgtable_64.h`, `mm/memory.c` | `thm_x86_64_va_decompose_bounds`, `thm_x86_64_user_va_pgd_lower_half` (KPTI root-PGD separation `< 256`), `thm_x86_64_eff_and4_monotonic`, `thm_x86_64_eff_nx_monotonic`, `thm_x86_64_pte_wx_safety`, `thm_x86_64_smep_smap_blocks_user_page` | `rattle_linux_pgtable_walk` | **165/165** live `/proc/self/maps` user VMAs verified in PGD lower half (`< 256`, `[vsyscall]` excluded) + **2** live `/proc/self/pagemap` hardware PFN walks + 6 SMEP/SMAP/W^X/non-canonical `#PF` checks |
| 4 | **Multi-CPU RCU Grace-Period Reclamation** | `kernel/rcu/tree.c`, `kernel/sched/membarrier.c` | **`thm_rcu_no_uaf_soundness`** (inductive SMP zero-UAF over arbitrary finite `CpuList`), `thm_rcu_decide_safe_for_cb`, `thm_rcu_gp_monotonic_reclaim`, `thm_rcu_nested_unlock_preserves_reader`, `thm_rcu_qs_discharges_cpu` | `rattle_linux_rcu_step` | Live `SYS_membarrier(MEMBARRIER_CMD_GLOBAL)` verified + **10,000-step** 16-CPU nested-lock stress test: **391** premature reclaims blocked (`-EAGAIN`), **256** safe reclaims, **`0` UAF**, 100% liveness drain |

*(Plus 6 foundational `min_nat`/`max_nat` total-order lattice lemmas in `proof/LinuxDeepProof.antt`, bringing the total to **33 machine-checked AnTT theorems** with zero axioms.)*

---

## Real Linux 6.8 Verifier Subtleties Caught Live

Live differential testing against `Linux 6.8.0-107-generic` surfaced two real `kernel/bpf/verifier.c` behaviors:

1. **Unreachable dead instructions (`check_cfg`):** Linux 6.8 rejects any program containing an unreachable instruction (e.g., an unconditional `JA +1` skipping an otherwise unreachable slot) with `-EINVAL` (`processed 0 insns`) before symbolic verification starts, whereas diamond `JA` branches over reachable arms succeed.
2. **Privileged `allow_ptr_leaks=true` vs strict unprivileged hardening:** Under root (`CAP_BPF`/`CAP_PERFMON`), Linux 6.8 allows uninitialized stack reads (commit `671209c2b591`) and returning raw `R10`/`R1` pointers in `R0`. Our proved `rattle_linux_bpf_verify_prog` enforces the stricter unprivileged policy (`allow_ptr_leaks=false`) and rejects all 4 stack/pointer info-leak programs with `-13 (-EACCES)`.

---

## Verification Receipts Summary

| Artifact / Check | Result | Key Metrics / SHA-256 | Receipt |
|---|---|---|---|
| **Proved `cdylib` (`linux_deep_proved.so`)** | **PASS (`RC=0`)** | 33 AnTT theorems + 316 MIR/contract goals discharged in 34.487s (`-O3 --no-fallback`); 143,936 B; SHA-256 `307522fee00138ea63000e82ca7054e9411517f9cb8a3ceea57026b602b11240`; 5 safe require-free C-ABI exports; `0` FFI axioms; `0` `--unproved` | [`receipts/BUILD_RECEIPT.json`](./receipts/BUILD_RECEIPT.json), [`receipts/linux_deep_proved.so.axioms`](./receipts/linux_deep_proved.so.axioms) |
| **Standalone `RattleLinuxHost` ELF (`linux_deep_selftest.elf`)** | **PASS (`RC=0`)** | 33 AnTT theorems + 27 MIR goals; **0 axioms** (no `.axioms` emitted); 63,360 B; SHA-256 `0f9586f6e490e4228a79755d99caf41f7d6770463acc41706c304258aabb59b2`; native exit `0` | [`receipts/STANDALONE_ELF_RECEIPT.json`](./receipts/STANDALONE_ELF_RECEIPT.json) |
| **Fail-Closed Mutants** | **10/10 REJECTED** | 6 AnTT theory mutants + 2 `.rt` predicate mutants + 2 C-ABI export soundness mutants (`requires` / `unsafe`) all rejected (`RC=1`, zero artifacts emitted) | [`receipts/MUTANTS_RECEIPT.json`](./receipts/MUTANTS_RECEIPT.json) |
| **Live Linux 6.8 Differential Test** | **4/4 SUITES PASS** | Executed live on `Linux 6.8.0-107-generic x86_64` via [`bench/run_live_linux68_deep_diff.py`](./bench/run_live_linux68_deep_diff.py) | [`receipts/LIVE_LINUX_68_DEEP_DIFFERENTIAL_RECEIPT.json`](./receipts/LIVE_LINUX_68_DEEP_DIFFERENTIAL_RECEIPT.json) |

---

## Reproducing Live Differential Tests

```bash
LINUX_DEEP_SO=./out/linux_deep_proved.so \
  python3 experiments/rattle_linux_kernel_deep_proof/bench/run_live_linux68_deep_diff.py
```

*(Requires Linux 6.8+ x86-64 with `SYS_bpf`, `SYS_io_uring_setup`, `SYS_membarrier`, and `/proc/self/pagemap` read permission for hardware PFN checks.)*

---

## Directory Layout

- [`proof/LinuxDeepProof.antt`](./proof/LinuxDeepProof.antt) — 33 machine-checked AnTT theorems (zero axioms) across all 4 deep Linux 6.8 kernel subsystems
- [`proof/Lib.antt`](./proof/Lib.antt) — 316 discharged MIR/overflow/bounds/predicate proof obligations for `linux_deep_proved.so`
- [`src/linux_deep_proved.rt`](./src/linux_deep_proved.rt) — Safe executable Rattle implementation with 5 unconditional C-ABI exports
- [`standalone_elf/linux_deep_selftest.rt`](./standalone_elf/linux_deep_selftest.rt) & [`standalone_elf/Lib.antt`](./standalone_elf/Lib.antt) — 0-axiom standalone Linux x86-64 ELF verified under checked `RattleLinuxHost`
- [`bench/run_live_linux68_deep_diff.py`](./bench/run_live_linux68_deep_diff.py) — Portable live Linux 6.8 differential harness (`SYS_bpf`, `SYS_io_uring_*`, `/proc/self/pagemap`, `SYS_membarrier` + RCU stress)
- [`receipts/`](./receipts/) — Build, standalone ELF, fail-closed mutant, live differential receipts, and exact `.so.axioms`
- [`PROOF-SCOPE.md`](./PROOF-SCOPE.md) — Explicit proof scope, theorem inventory, model boundaries, and TCB
