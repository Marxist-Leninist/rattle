# Rattle Linux 6.8 Kernel Systems Verification Suite (Phase 3)

Extending our [Phase-1 Core Kernel Proof](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-linux-kernel-proof-20261225/experiments/rattle_linux_kernel_proof) (Syscall ABI/`access_ok`, VMA `mmap`/`mprotect`/`munmap`, FD table, Cred/Caps/Seccomp-BPF, EEVDF scheduler) and [Phase-2 Deep Kernel Proof](https://github.com/Marxist-Leninist/rattle/tree/experiments/rattle-linux-kernel-deep-proof-20261225/experiments/rattle_linux_kernel_deep_proof) (eBPF `tnum`/verifier, `io_uring` rings/regbufs, x86-64 4-level page tables, SMP RCU grace periods), this Phase-3 suite formally verifies **five additional core Linux 6.8 x86-64 kernel subsystems** in dependent-typed AnTT + safe Rattle, compiles unconditionally via `rattle-cdylib verdict -O3 --no-fallback` (**zero `--unproved`, zero FFI import axioms**), ships a **0-axiom standalone `RattleLinuxHost` x86-64 ELF**, rejects **14/14 CVE-targeted fail-closed adversarial mutants**, and **differentially validates live against running Linux `6.8.0-107-generic x86_64`** (kernel headers, `/proc/buddyinfo`, `/proc/slabinfo`, `mmap`+`fork()` CoW, `splice()` Dirty-Pipe regression, loopback TCP `TCP_INFO`, raw `SYS_futex`, `unshare(CLONE_NEWUSER)` `uid_map`, root & unprivileged POSIX DAC `os.access()`, and `/sys/fs/cgroup` v2).

> **Scope honesty:** This formally proves an executable Rattle/AnTT model of these 5 Linux 6.8 subsystems (**45 zero-axiom AnTT theorems** + **108 MIR/contract goals** + **48 standalone ELF goals**) and differentially tests it live against Linux 6.8 syscalls and installed kernel headers; it does **not** formally verify the 35M+ lines of upstream Linux C/assembly source. See [`PROOF-SCOPE.md`](./PROOF-SCOPE.md) for the exact theorem inventory, model boundaries, and Trusted Computing Base (TCB).

---

## Five Kernel Subsystems Verified

| # | Linux 6.8 Subsystem | Upstream Reference | Key AnTT Theorems (`proof/LinuxSystemsProof.antt`) | Proved C-ABI Exports (`src/linux_systems_proved.rt`) | Live Linux 6.8 Differential Validation |
|---|---|---|---|---|---|
| 1 | **Buddy Page Allocator & SLUB Slab Allocator** | `mm/page_alloc.c`, `mm/slub.c`, `include/linux/mmzone.h` | `thm_buddy_max_order_exact` (`2^10=1024`), `thm_buddy_split_conservation`, `thm_buddy_split_disjoint`, `thm_buddy_partner_coalesce`, `thm_buddy_total_pages_conserved`, `thm_slub_slot_no_oob`, `thm_slub_distinct_slots_disjoint`, `thm_slub_alloc_conservation`, `thm_slub_free_conservation`, `thm_slub_double_free_impossible` | `rattle_linux_buddy_step`, `rattle_linux_slub_step` | **3** live `/proc/buddyinfo` zones (11 orders `0..10`), **182** buddy partner/split/coalesce checks, **25** live `/proc/slabinfo` caches, **1,000** SLUB lockstep ops (**303** double-frees + **210** OOB/misaligned blocked) |
| 2 | **Copy-on-Write (`fork`/`do_wp_page`), GUP Pinning & Dirty-Pipe** | `mm/memory.c`, `mm/gup.c`, `fs/splice.c`, `include/linux/pipe_fs_i.h` | `thm_cow_fork_write_protect`, `thm_cow_shared_fault_isolation`, `thm_cow_sole_unpinned_reuse`, `thm_cow_gup_pin_forbids_inplace` (`CVE-2020-29374`), `thm_dirty_pipe_bool_safe` (`CVE-2022-0847`, `PIPE_BUF_FLAG_CAN_MERGE=0x10`), `thm_cow_refcount_conservation` | `rattle_linux_cow_fork_step`, `rattle_linux_cow_wp_fault`, `rattle_linux_pipe_merge_guard` | Live `MAP_PRIVATE` + `os.fork()` CoW isolation verified, `CVE-2020-29374` GUP forced copy verified, live `pipe()`+`libc.splice()` `CVE-2022-0847` Dirty-Pipe regression (**0 bytes corrupted** in read-only file), **512** exhaustive flag checks |
| 3 | **`sk_buff` Packet Buffer Geometry & TCP 32-bit Modular Window** | `include/linux/skbuff.h`, `net/core/skbuff.c`, `net/ipv4/tcp_input.c`, `include/net/tcp.h` | `thm_skb_reserve_preserves`, `thm_skb_put_preserves`, `thm_skb_push_preserves`, `thm_skb_pull_preserves`, `thm_skb_push_pull_inverse`, `thm_skb_budget_conservation`, `thm_tcp_dist32_bounded`, `thm_tcp_window_accept_safe`, `thm_tcp_ack_shrinks_inflight`, `thm_tcp_wscale_max_safe` (`TCP_MAX_WSCALE=14`) | `rattle_linux_skb_op`, `rattle_linux_tcp_window_check` | Live loopback TCP **65,536 B** stream + `TCP_INFO` (`snd_wscale=13`, `rcv_wscale=13 <= 14`), **500** `skb` ops (**142** `-ENOBUFS` panics prevented), **500** 32-bit wraparound & ACK checks |
| 4 | **Futex (`WAIT`/`WAKE`/`CMP_REQUEUE`) & Inductive `lockdep`** | `kernel/futex/waitwake.c`, `kernel/locking/lockdep.c`, `uapi/linux/futex.h` | `thm_futex_wait_atomic_state`, `thm_futex_wake_conservation`, `thm_futex_requeue_conservation`, `thm_futex_distinct_addrs_irrefl` (`CVE-2014-3153`), `thm_lockdep_irrefl`, **`thm_lockdep_chain_monotone`**, **`thm_lockdep_no_deadlock_cycle`** (inductive acyclicity over arbitrary `LockChain`) | `rattle_linux_futex_wait_step`, `rattle_linux_futex_wake_step`, `rattle_linux_futex_requeue_step`, `rattle_linux_lockdep_acquire_guard` | Live raw `SYS_futex(202)`: `WAIT` `-EAGAIN`, `CVE-2014-3153` self-requeue `-EINVAL`, `val3` `-EAGAIN`, 2-thread `WAKE` exact conservation, 3-thread live `CMP_REQUEUE` (`1` woken + `2` moved to `f2` and woken), **200** `lockdep` inversion checks |
| 5 | **UserNS `uid_map`, POSIX DAC/`CAP_DAC_OVERRIDE` & Cgroup v2 Memory** | `kernel/user_namespace.c`, `fs/namei.c`, `mm/memcontrol.c`, `include/linux/fs.h` | `thm_userns_map_valid_kuid`, `thm_userns_map_injective`, `thm_userns_unpriv_no_host_root`, `thm_dac_zero_mode_denies`, `thm_dac_override_exec_guard`, `thm_cgroup_charge_hierarchy`, `thm_cgroup_uncharge_inverse`, `thm_cgroup_oom_reject` | `rattle_linux_userns_map_uid`, `rattle_linux_posix_dac_check`, `rattle_linux_cgroup_mem_step` | Live `unshare(CLONE_NEWUSER)` + `/proc/self/uid_map` verified, **162** live `os.access()` DAC parity checks (**78** root `CAP_DAC_OVERRIDE` incl. regular-file exec denial + **84** unprivileged `nobody`), live cgroup v2 (`cpuset, cpu, io, memory, hugetlb`) + **200** hierarchy ops (**17** `-ENOMEM` blocked) |

*(Plus **14/14** exact macro values cross-checked directly against installed `/usr/src/linux-headers-6.8.0-107`.)*

---

## Real Linux 6.8 & Proof-Tightening Findings

1. **`CVE-2014-3153` (`FUTEX_CMP_REQUEUE_PI` vs `FUTEX_CMP_REQUEUE`):** Live differential testing against `Linux 6.8.0-107-generic` confirmed that Linux rejects `uaddr1 == uaddr2` with `-EINVAL` specifically on `FUTEX_CMP_REQUEUE_PI` (`op = 12 | 128`, the exact CVE-2014-3153 PI-futex self-requeue path), while non-PI `FUTEX_CMP_REQUEUE` (`op = 4 | 128`) takes the wake-only path. Our proved `futex_requeue_gate` enforces the stricter anti-self-requeue policy unconditionally (`-EINVAL`).
2. **Tight RFC 7323 `TCP_MAX_WSCALE = 14` Quarter-Space Bound:** Adversarial mutant testing (`m05_antt_tcp_wscale15_overflow`) caught that `65535 * 2^15 = 2,147,450,880` is still 32,768 bytes shy of `2^31`, so a loose `< 2^31` bound did not reject `wscale = 15`. Tightening `thm_tcp_wscale_max_safe` to the exact RFC 7323 quarter-space safety bound `2 * (65535 * 2^TCP_MAX_WSCALE) < 2^31` (`1,073,725,440 < 1,073,741,824`) sharply verifies `wscale = 14` and rejects `wscale = 15` (`RC=1`).
3. **Root `CAP_DAC_OVERRIDE` Regular-File Execute Rule (`fs/namei.c`):** Live `os.access()` differential checks as UID `0` confirmed that Linux 6.8 denies `X_OK` even to root on a `0o600` regular file (`any_exec_bit == 0`), permits `X_OK` on a `0o001` regular file, and permits `X_OK` on a `0o000` directory — matching `rattle_linux_posix_dac_check` 100% across all 162 live root + `nobody` checks.

---

## Verification Receipts Summary

| Artifact / Check | Result | Key Metrics / SHA-256 | Receipt |
|---|---|---|---|
| **Proved `cdylib` (`linux_systems_proved.so`)** | **PASS (`RC=0`)** | **45** AnTT theorems + **108** MIR/contract goals discharged in 20.17s (`-O3 --no-fallback`); 141,216 B; SHA-256 `7f9925b58189b41fb931f6f4ba99c545edffbe430067a29c2eed489af0905560`; **14** safe require-free C-ABI exports; `0` FFI axioms; `0` `--unproved` | [`receipts/BUILD_RECEIPT.json`](./receipts/BUILD_RECEIPT.json), [`receipts/linux_systems_proved.so.axioms`](./receipts/linux_systems_proved.so.axioms) |
| **Standalone `RattleLinuxHost` ELF (`linux_systems_selftest.elf`)** | **PASS (`RC=0`)** | **45** AnTT theorems + **48** MIR goals; **0 axioms** (no `.axioms` emitted); 63,360 B; SHA-256 `2ffaa6e3df1d71990233e0a6fdce272049a1a4ffa598b7098137571b340c7e94`; native exit `0` | [`receipts/STANDALONE_ELF_RECEIPT.json`](./receipts/STANDALONE_ELF_RECEIPT.json) |
| **CVE-Targeted Fail-Closed Mutants** | **14/14 REJECTED** | 6 AnTT theory mutants + 6 `.rt` CVE implementation mutants (SLUB double-free, Dirty COW, `skb_push` underflow, `CVE-2014-3153` futex self-requeue, `CAP_DAC_OVERRIDE` exec bypass, cgroup parent OOM bypass) + 2 C-ABI verdict soundness mutants all rejected (`RC=1`, zero artifacts emitted) | [`receipts/MUTANTS_RECEIPT.json`](./receipts/MUTANTS_RECEIPT.json) |
| **Live Linux 6.8 Differential Suite** | **5/5 SUITES PASS** | Executed live on `Linux 6.8.0-107-generic x86_64` via [`bench/run_live_linux68_systems_diff.py`](./bench/run_live_linux68_systems_diff.py) | [`receipts/LIVE_LINUX_68_SYSTEMS_DIFFERENTIAL_RECEIPT.json`](./receipts/LIVE_LINUX_68_SYSTEMS_DIFFERENTIAL_RECEIPT.json) |

---

## Reproducing Live Differential Tests

```bash
LINUX_SYSTEMS_SO=./out/linux_systems_proved.so \
  python3 experiments/rattle_linux_kernel_systems_proof/bench/run_live_linux68_systems_diff.py
```

*(Requires Linux 6.8+ x86-64 with `SYS_futex`, `splice()`, unprivileged user namespaces enabled, and root privileges for the dual root/`nobody` POSIX DAC matrix and `/proc/slabinfo` inspection.)*

---

## Directory Layout

- [`proof/LinuxSystemsProof.antt`](./proof/LinuxSystemsProof.antt) — 45 machine-checked AnTT theorems (zero axioms) across all 5 Linux 6.8 kernel subsystems
- [`proof/Lib.antt`](./proof/Lib.antt) — 108 discharged MIR/overflow/bounds/predicate proof obligations for `linux_systems_proved.so`
- [`src/linux_systems_proved.rt`](./src/linux_systems_proved.rt) — Safe executable Rattle implementation with 12 `#[total]` bi-directional gates and 14 unconditional C-ABI exports
- [`standalone_elf/linux_systems_selftest.rt`](./standalone_elf/linux_systems_selftest.rt) & [`standalone_elf/Lib.antt`](./standalone_elf/Lib.antt) — 0-axiom standalone Linux x86-64 ELF verified under checked `RattleLinuxHost`
- [`bench/run_live_linux68_systems_diff.py`](./bench/run_live_linux68_systems_diff.py) — Portable live Linux 6.8 differential harness across all 5 subsystems
- [`receipts/`](./receipts/) — Build, standalone ELF, fail-closed CVE mutant, live differential receipts, and exact `.so.axioms`
- [`PROOF-SCOPE.md`](./PROOF-SCOPE.md) — Explicit proof scope, theorem inventory, model boundaries, and TCB
- [`RELEASE_RECEIPTS.sha256`](./RELEASE_RECEIPTS.sha256) — SHA-256 manifest of all published text files and receipts
