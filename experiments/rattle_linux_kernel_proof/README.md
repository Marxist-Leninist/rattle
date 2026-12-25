# Rattle Linux 6.8 x86-64 Kernel Core Formal Verification Suite

This experiment delivers two milestones in Rattle + AnTT:

1. **Checked `RattleLinuxHost` Standalone Executable Verdict (0 Axioms):** Resolves the uncovered Linux-host interface blocker for standalone Linux x86-64 ELFs by compiling `standalone_elf/linux_kernel_selftest.rt` with checked `--logic RattleLinuxHost=<rattle>/logic/linux/host/src` via `rattle-cdylib verdict -O3 --no-fallback`. The resulting 63,360-byte native x86-64 ELF (`eccc0e846bf0239eb2eda3dd26fc61f8d642d9402997387087d483db9459c10e`) emits **0 axioms** (no `.axioms` file required, zero `--unproved`, zero FFI imports) and passes natively (`exit 0`) on Linux `6.8.0-107-generic x86_64`.
2. **Formally Proved Core Linux 6.8 Kernel Subsystems Beneath Userspace `RattleLinux`:** Proves **29 dependent-typed AnTT theorems** (`proof/LinuxKernelProof.antt`) and **175 MIR/overflow/bounds/predicate obligations** (`proof/Lib.antt`) for an executable Rattle specification (`src/linux_kernel_proved.rt`) covering 5 foundational Linux 6.8 x86-64 kernel subsystems, compiled unconditionally via `rattle-cdylib verdict -O3 --no-fallback` into `linux_kernel_proved.so` (10 safe require-free C-ABI exports, zero `--unproved`, zero FFI axioms), fail-closed verified against **10/10 rejected mutants**, and **differentially validated live against running Linux `6.8.0-107-generic x86_64`**.

> **Scope honesty:** This formally proves an executable Rattle/AnTT kernel model (and differentially tests it live against Linux 6.8); it does **not** formally verify the 35M+ lines of upstream Linux C/assembly source code. See [`PROOF-SCOPE.md`](./PROOF-SCOPE.md) for the exact theorem inventory, assumptions, and Trusted Computing Base (TCB).

---

## Subsystems Verified

| # | Linux 6.8 Subsystem | Upstream Reference | Key AnTT Theorems (`proof/LinuxKernelProof.antt`) | Proved C-ABI Exports (`src/linux_kernel_proved.rt`) | Live Linux 6.8 Differential Validation |
|---|---|---|---|---|---|
| 1 | **Syscall ABI & `access_ok`** | `arch/x86/entry/entry_64.S`, `uaccess_64.h`, `err.h` | `thm_access_ok_no_wrap_no_kernel_overlap`, `thm_access_ok_byte_in_userspace`, `thm_access_ok_rejects_kernel_ptr`, `thm_access_ok_blocks_wraparound_cve`, `thm_is_err_value_disjoint_from_user_ret`, `thm_errno_encoding_range` | `rattle_linux_access_ok`, `rattle_linux_decode_syscall_ret` | **7/7** live pipe `SYS_write` boundary/CVE probes (user buffer, kernel direct-map, kernel text, non-canonical hole, `TASK_SIZE_MAX` cross, `u64` wraparound -> `-EFAULT`, `SYS_nr=9999` -> `-ENOSYS`) + exhaustive **4,095/4,095** errno decode bijection |
| 2 | **Virtual Memory (`mmap` / `mprotect` / `munmap`)** | `mm/mmap.c`, `mm/mprotect.c` | `thm_vma_wx_forbids_rwx`, `thm_disjoint_no_shared_va`, `thm_vma_mmap_preserves_table`, `thm_vma_table_confines_all_va_to_userspace`, `thm_page_refcount_no_uaf_on_unmap` | `rattle_linux_vma_mmap`, `rattle_linux_vma_mprotect`, `rattle_linux_vma_munmap`, `rattle_linux_vma_verify_invariants` | **163/163** live `/proc/self/maps` user VMAs verified (`[vsyscall]` kernel page excluded) + **117** lockstep real `mmap(MAP_FIXED_NOREPLACE)` / `mprotect` / `munmap` ops (including `-EEXIST` overlap parity) + 3 W^X & boundary rejections |
| 3 | **FD Table & `struct file` Refcounting** | `fs/file.c` (kernel layer beneath `RattleLinuxDescriptors`) | `thm_is_eq_self`, `thm_is_eq_neq`, `thm_fd_slot_update_refcount_exact`, `thm_fd_close_releases_iff_last_ref`, `thm_fd_dup2_same_file_no_spurious_free`, `thm_fd_alloc_lowest_free_minimal` | `rattle_linux_fd_step`, `rattle_linux_fd_check_invariants` | **250** lockstep live Linux syscalls (`pipe2`, `fcntl(F_DUPFD/F_DUPFD_CLOEXEC)`, `libc.dup2`, `libc.open`, `close`, `-EBADF`) in forked child -> bit-for-bit `/proc/self/fd` & `FD_CLOEXEC` parity + invariant `== 0` at every step + `EXECVE_CLOEXEC` verified |
| 4 | **Credentials, POSIX Capabilities & Seccomp-BPF** | `kernel/cred.c`, `kernel/seccomp.c` | `thm_cap_drop_preserves_hierarchy`, `thm_no_new_privs_blocks_setuid_escalation`, `thm_seccomp_stack_monotonic`, `thm_seccomp_denied_cannot_reallow` | `rattle_linux_cred_seccomp_step` | Live `/proc/self/status` `CapEff ⊆ CapPrm ⊆ CapBnd` + forked child verified live `prctl(PR_SET_NO_NEW_PRIVS, 1)` irreversibility (`-EINVAL`) + two real stacked Seccomp-BPF filters (`ERRNO|EPERM` then `ALLOW` on `SYS_getppid`) verified monotonic (`-EPERM`) |
| 5 | **Linux 6.8 EEVDF Scheduler** | `kernel/sched/fair.c` | `thm_eevdf_all_ineligible_sum_strict`, `thm_eevdf_decide_eligible`, **`thm_eevdf_always_exists_eligible`** (Fundamental Existence / Zero-Deadlock over arbitrary non-empty `TaskList`), `thm_eevdf_deadline_advances` | `rattle_linux_eevdf_pick_next` | **1,000/1,000** randomized runqueues (`n ∈ [1, 64]`, official Linux nice weights `15..88761`) zero-deadlock with exact eligibility & min virtual deadline + **10,000-tick** closed-loop fairness simulation (`max_share_error = 0.00000`) |

*(Plus 4 foundational `min_nat` total-order helper lemmas in `proof/LinuxKernelProof.antt`, bringing the total to **29 machine-checked AnTT theorems**.)*

---

## Verification Receipts Summary

| Artifact / Check | Result | Key Metrics / SHA-256 | Receipt |
|---|---|---|---|
| **Proved `cdylib` (`linux_kernel_proved.so`)** | **PASS (`RC=0`)** | 29 AnTT theorems + 175 MIR/contract goals discharged in 23.11s (`-O3 --no-fallback`); 138,672 B; SHA-256 `85c79b7c4462286ee5642ee0515443a7e4ce187646fc03982b0ca079ac1f596e`; 10 safe require-free C-ABI exports; 0 FFI axioms; 0 `--unproved` | [`receipts/BUILD_RECEIPT.json`](./receipts/BUILD_RECEIPT.json), [`receipts/linux_kernel_proved.so.axioms`](./receipts/linux_kernel_proved.so.axioms) |
| **Standalone `RattleLinuxHost` ELF (`linux_kernel_selftest.elf`)** | **PASS (`RC=0`)** | 29 AnTT theorems + 14 MIR goals; **0 axioms** (no `.axioms` emitted); 63,360 B; SHA-256 `eccc0e846bf0239eb2eda3dd26fc61f8d642d9402997387087d483db9459c10e`; native execution exit `0` | [`receipts/STANDALONE_ELF_RECEIPT.json`](./receipts/STANDALONE_ELF_RECEIPT.json) |
| **Fail-Closed Mutants** | **10/10 REJECTED** | 6 AnTT theorem mutants + 2 `.rt` predicate mutants + 2 C-ABI export soundness mutants (`requires` / `unsafe`) all failed (`RC=1`, zero `.theorem`/`.so` emitted) | [`receipts/MUTANTS_RECEIPT.json`](./receipts/MUTANTS_RECEIPT.json) |
| **Live Linux 6.8 Differential Test** | **5/5 SUITES PASS** | Tested on live `Linux 6.8.0-107-generic x86_64` via [`bench/run_live_linux68_diff.py`](./bench/run_live_linux68_diff.py) | [`receipts/LIVE_LINUX_68_DIFFERENTIAL_RECEIPT.json`](./receipts/LIVE_LINUX_68_DIFFERENTIAL_RECEIPT.json) |

---

## Real Linux 6.8 Kernel Subtleties Observed During Live Differential Testing

Live differential testing against `6.8.0-107-generic` surfaced three real Linux ABI behaviors that naive mock tests miss:

1. **`/dev/null` skips `copy_from_user`:** `drivers/char/mem.c:write_null` returns `count` immediately without touching the user buffer, so `SYS_write` to `/dev/null` accepts non-canonical addresses like `0x0000800000000000`. Testing against a real kernel pipe (`os.pipe()`) exercises `copy_from_user` / `access_ok` directly and reproduces `-EFAULT` cleanly.
2. **Legacy `[vsyscall]` kernel page in `/proc/self/maps`:** On x86-64 Linux 6.8 (4-level paging, `la57=False`, `TASK_SIZE_MAX = 0x00007ffffffff000`), `/proc/self/maps` lists one fixed legacy kernel page `[vsyscall]` at `0xffffffffff600000` above `TASK_SIZE_MAX`, while all 163 user VMAs lie strictly below `TASK_SIZE_MAX` and satisfy `rattle_linux_vma_verify_invariants`.
3. **Python PEP-446 `O_CLOEXEC` override:** Python's `os.open` / `os.dup2` silently force `FD_CLOEXEC`. Calling `libc.open` and `libc.dup2` via `ctypes` tests the true Linux 6.8 syscall ABI bit-for-bit against `rattle_linux_fd_step`.

---

## Reproducing

### 1. Build the Proved `cdylib` (`-O3 --no-fallback`)
Run Rattle's 7-step `rattle-cdylib` pipeline (`theorem`, `typing`, `bodies`, `object -O3`, `imports`, link base `.so`, `verdict -O3 --no-fallback`) on `src/linux_kernel_proved.rt` with `--antt Lib.antt=proof/Lib.antt` and `--antt LinuxKernelProof.antt=proof/LinuxKernelProof.antt` (using checked `RattleLinux` / `RattleLinuxDescriptors` logic bundles and `core.rti` / `core.contracts`).

### 2. Build the Standalone `RattleLinuxHost` ELF (0 Axioms)
Run `theorem`, `typing`, and `verdict -O3 --no-fallback` on `standalone_elf/linux_kernel_selftest.rt` with `--antt Lib.antt=standalone_elf/Lib.antt`, `--antt LinuxKernelProof.antt=proof/LinuxKernelProof.antt`, and `--logic RattleLinuxHost=<rattle-repo>/rattle/logic/linux/host/src`. Execute the emitted ELF directly on Linux x86-64.

### 3. Run Live Linux 6.8 Differential Verification
```bash
LINUX_KERNEL_SO=./out/linux_kernel_proved.so   python3 experiments/rattle_linux_kernel_proof/bench/run_live_linux68_diff.py
```

---

## Directory Layout

- [`proof/LinuxKernelProof.antt`](./proof/LinuxKernelProof.antt) — 29 machine-checked AnTT theorems across 5 Linux 6.8 kernel subsystems
- [`proof/Lib.antt`](./proof/Lib.antt) — 175 discharged MIR/overflow/bounds/predicate proof obligations for the proved `cdylib`
- [`src/linux_kernel_proved.rt`](./src/linux_kernel_proved.rt) — Executable safe Rattle kernel model with 10 unconditional C-ABI exports
- [`standalone_elf/linux_kernel_selftest.rt`](./standalone_elf/linux_kernel_selftest.rt) & [`standalone_elf/Lib.antt`](./standalone_elf/Lib.antt) — Standalone Linux x86-64 ELF proved with checked `RattleLinuxHost` (0 axioms)
- [`bench/run_live_linux68_diff.py`](./bench/run_live_linux68_diff.py) — Live Linux 6.8 differential test harness (syscalls, `/proc/self/maps`, `mmap`/`mprotect`/`munmap`, `/proc/self/fd`, `prctl`, stacked Seccomp-BPF, EEVDF)
- [`receipts/`](./receipts/) — Build, standalone ELF, fail-closed mutant, live differential receipts, and exact `.so.axioms`
- [`PROOF-SCOPE.md`](./PROOF-SCOPE.md) — Explicit scope, theorem inventory, model boundaries, and TCB
