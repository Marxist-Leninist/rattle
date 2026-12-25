# Proof Scope, Boundaries, and Trusted Computing Base (TCB)

This document states precisely **what is formally proved**, **what is empirically validated live against Linux 6.8**, and **what remains outside the formal proof** in `experiments/rattle_linux_kernel_systems_proof`.

---

## 1. What IS Machine-Checked (Formal Proof)

### A. Dependent-Typed AnTT Theory (`proof/LinuxSystemsProof.antt` — 45 Theorems, Zero Axioms)
All 45 `pub thm_*` theorems are type-checked by Rattle's AnTT kernel with zero user axioms and zero postulates:

1. **Structural Nat / Modular Arithmetic Helpers (4):**
   - `thm_min_le_left`, `thm_min_le_right`, `thm_pow2_pos`, `thm_tcp_dist32_of_bounded`
2. **Subsystem 1 — Buddy Page Allocator & SLUB Slab Allocator (`mm/page_alloc.c`, `mm/slub.c`) (10):**
   - `thm_buddy_max_order_exact`: exact Linux 6.8 `2^MAX_PAGE_ORDER == 2^10 == 1024 == MAX_ORDER_NR_PAGES`.
   - `thm_buddy_split_conservation`, `thm_buddy_split_disjoint`, `thm_buddy_partner_coalesce`, `thm_buddy_total_pages_conserved`: exact block conservation, zero overlap of left/right buddy halves, exact even/odd partner coalescing to order `k+1`, and total free-page conservation.
   - `thm_slub_slot_no_oob`, `thm_slub_distinct_slots_disjoint`: zero slab-end OOB and zero intra-slab overlap between distinct slots `i < j`.
   - `thm_slub_alloc_conservation`, `thm_slub_free_conservation`, `thm_slub_double_free_impossible`: exact `inuse + free == cap` freelist conservation and impossibility of freeing from an empty slab.
3. **Subsystem 2 — Copy-on-Write, GUP Pinning & Dirty-Pipe (`mm/memory.c`, `mm/gup.c`, `fs/splice.c`) (6):**
   - `thm_cow_fork_write_protect`, `thm_cow_shared_fault_isolation`, `thm_cow_sole_unpinned_reuse`, `thm_cow_gup_pin_forbids_inplace` (`CVE-2020-29374`), `thm_dirty_pipe_bool_safe` (`CVE-2022-0847`), `thm_cow_refcount_conservation`.
4. **Subsystem 3 — `sk_buff` Packet Buffer & TCP 32-bit Modular Window (`skbuff.h`, `net/tcp.h`) (10):**
   - `thm_skb_reserve_preserves`, `thm_skb_put_preserves`, `thm_skb_push_preserves`, `thm_skb_pull_preserves`, `thm_skb_push_pull_inverse`, `thm_skb_budget_conservation`: canonical `head <= skb_data <= tail <= end`, push/pull exact inverse, and exact `headroom + pkt_len + tailroom == end - head` conservation.
   - `thm_tcp_dist32_bounded`, `thm_tcp_window_accept_safe`, `thm_tcp_ack_shrinks_inflight`, `thm_tcp_wscale_max_safe` (`65535 * 2^14 < 2^31`).
5. **Subsystem 4 — Futex Synchronization & Inductive `lockdep` Acyclicity (`kernel/futex/waitwake.c`, `kernel/locking/lockdep.c`) (7):**
   - `thm_futex_wait_atomic_state`, `thm_futex_wake_conservation`, `thm_futex_requeue_conservation`, `thm_futex_distinct_addrs_irrefl` (`CVE-2014-3153`).
   - `thm_lockdep_irrefl`, **`thm_lockdep_chain_monotone`**, **`thm_lockdep_no_deadlock_cycle`**: structural induction over arbitrary-length `LockChain` proving circular lock-wait deadlock cycles are impossible whenever lock ranks strictly increase.
6. **Subsystem 5 — UserNS `uid_map`, POSIX DAC/`CAP_DAC_OVERRIDE` & Cgroup v2 Memory (`kernel/user_namespace.c`, `fs/namei.c`, `mm/memcontrol.c`) (8):**
   - `thm_userns_map_valid_kuid`, `thm_userns_map_injective`, `thm_userns_unpriv_no_host_root`: range validity (`< INVALID_UID`), injectivity (zero host UID aliasing), and unprivileged container root non-aliasing to host `kuid 0`.
   - `thm_dac_zero_mode_denies`, `thm_dac_override_exec_guard`: zero-mode denial and `CAP_DAC_OVERRIDE` regular-file execute bit guard.
   - `thm_cgroup_charge_hierarchy`, `thm_cgroup_uncharge_inverse`, `thm_cgroup_oom_reject`: `child <= parent <= parent_max` conservation, exact charge/uncharge invertibility, and strict OOM rejection.

### B. Proved Executable Rattle Artifacts
- **`linux_systems_proved.so`:** All **108 MIR/overflow/bounds/contract goals** (`proof/Lib.antt`) discharged under `rattle-cdylib verdict -O3 --no-fallback`, zero `--unproved`, zero FFI import axioms, and all **14 C-ABI exports** unconditionally safe and require-free.
- **`linux_systems_selftest.elf`:** All **48 MIR goals** (`standalone_elf/Lib.antt`) + 45 AnTT theorems discharged under checked `RattleLinuxHost` via `rattle-cdylib verdict -O3 --no-fallback`, emitting **0 axioms** (no `.axioms` file) and executing natively with exit `0`.

### C. Fail-Closed CVE Mutants (`receipts/MUTANTS_RECEIPT.json`)
- **14/14 mutants rejected (`RC=1`, zero artifacts emitted):** 6 broken AnTT theorems, 6 concrete `.rt` CVE regressions (SLUB double-free, Dirty COW, `skb_push` underflow, `CVE-2014-3153` futex self-requeue, `CAP_DAC_OVERRIDE` regular-file exec bypass, cgroup parent OOM bypass), and 2 C-ABI export soundness mutants (`requires` and `unsafe`).

---

## 2. What IS Empirically Validated (Not Formally Proved)

[`bench/run_live_linux68_systems_diff.py`](./bench/run_live_linux68_systems_diff.py) executes the compiled proved `linux_systems_proved.so` directly against a live running **Linux `6.8.0-107-generic x86_64`** kernel (cross-checking 14 installed Linux 6.8 header macros, `/proc/buddyinfo`, `/proc/slabinfo`, real `MAP_PRIVATE`+`fork()` CoW isolation, real `pipe()`+`splice()` `CVE-2022-0847` Dirty-Pipe regression, real loopback TCP stream + `TCP_INFO`, raw `SYS_futex(202)` `WAIT`/`WAKE`/`CMP_REQUEUE` with real threads, `unshare(CLONE_NEWUSER)` + `/proc/self/uid_map`, root & unprivileged `nobody` `os.access()` POSIX DAC matrix, and `/sys/fs/cgroup` v2). Differential testing provides strong empirical evidence of semantic alignment with Linux 6.8, **not** a formal proof of upstream Linux C code.

---

## 3. What Is Explicitly OUTSIDE Formal Proof (TCB & Model Boundaries)

1. **Upstream Linux 6.8 C / Assembly Kernel Source:** We did **not** verify upstream Linux's ~35M lines of C and x86-64 assembly (`mm/`, `fs/`, `net/`, `kernel/`). Together across Phases 1–3 (15 core kernel subsystems), our formal proofs verify executable Rattle/AnTT specifications and implementations of those subsystems, not the entire monolithic Linux C kernel.
2. **Compiler, Linker, Runtime & Hardware TCB:** As noted in `receipts/linux_systems_proved.so.axioms`, the `.so` trusts the backend, linker, `libc`, x86-64 hardware, host Linux kernel, and Python `ctypes` driver. The standalone ELF drops `libc`/C-linker FFI assumptions (`0` axioms under checked `RattleLinuxHost`) while still trusting the Rattle checker/codegen and CPU silicon.
3. **Subsystem Model Boundaries:**
   - **Buddy / SLUB:** Models per-zone aligned order `0..10` splitting/coalescing and fixed-capacity (`<= 64` slots in `.rt`) slab geometry/freelist conservation; NUMA zone watermarks, per-CPU PCP magazines, SLUB partial lists, RCU-freed slabs (`SLAB_TYPESAFE_BY_RCU`), and hardware page-struct locking are outside this model.
   - **CoW / GUP / Dirty-Pipe:** Models page `refcount`/`mapcount`/`gup_pins`, `do_wp_page` reuse vs copy policy, and `PIPE_BUF_FLAG_CAN_MERGE` clearing; THP splitting, KSM, swapcache, `folio` compound accounting, and concurrent `mmap_lock`/PTE spinlock races are outside this model.
   - **`sk_buff` / TCP:** Models linear `head/data/tail/end` pointers, 32-bit modular sequence distance, `TCP_MAX_WSCALE=14`, and cumulative ACK advancement; non-linear `skb_shared_info` page frags/GSO/GRO, SACK blocks, PAWS timestamps, and congestion-control algorithms (CUBIC/BBR) are outside this model.
   - **Futex / `lockdep`:** Models discrete hash-bucket waiter counts, atomic `uval==expected`/`val3` checks, anti-self-requeue, and strict static lock-rank hierarchy; priority-inheritance `rt_mutex` chains (`FUTEX_LOCK_PI`), spurious wakeups/signals, dynamic lock-class graph discovery, and hardware weak memory ordering (LKMM) are outside this model.
   - **UserNS / DAC / Cgroup v2:** Models single-extent `uid_map` translation, classic owner/group/other `rwx` + `CAP_DAC_OVERRIDE`, and two-level `child <= parent` `memory.max` accounting; multi-extent binary search (up to 340 extents), POSIX ACLs/LSMs/SELinux/AppArmor, supplementary groups, and cgroup `memory.low`/`memory.high`/PSI reclaim heuristics are outside this model.
