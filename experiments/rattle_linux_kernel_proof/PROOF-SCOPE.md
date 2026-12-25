# Proof Scope, Boundaries, and Trusted Computing Base (TCB)

This document states precisely **what is formally proved**, **what is empirically validated**, and **what remains outside the formal proof** in `experiments/rattle_linux_kernel_proof`.

---

## 1. What IS Machine-Checked (Formal Proof)

### A. Dependent-Typed AnTT Theory (`proof/LinuxKernelProof.antt` — 29 Theorems, Zero Axioms)
All 29 theorems are type-checked by Rattle's AnTT kernel with zero user axioms and zero `sorry`/postulates:

1. **Foundational `min_nat` total-order lemmas (4):**
   - `thm_min_nat_le_left`, `thm_min_nat_le_right`, `thm_min_nat_eq_left`, `thm_min_nat_eq_right`
2. **Syscall ABI & `access_ok` (6):**
   - `thm_access_ok_no_wrap_no_kernel_overlap`: valid `[addr, addr + len)` neither wraps `2^64` nor overlaps `>= TASK_SIZE_MAX` (`0x00007ffffffff000`).
   - `thm_access_ok_byte_in_userspace`: every byte offset `off < len` lies strictly below `TASK_SIZE_MAX`.
   - `thm_access_ok_rejects_kernel_ptr`: any `addr >= TASK_SIZE_MAX` is rejected.
   - `thm_access_ok_blocks_wraparound_cve`: any `addr + len >= 2^64` is rejected.
   - `thm_is_err_value_disjoint_from_user_ret`: Linux `-4095..-1` (`[2^64 - 4095, 2^64 - 1]`) is strictly disjoint from valid user pointers `< TASK_SIZE_MAX`.
   - `thm_errno_encoding_range`: `1 <= e <= 4095` bijects uniquely into `[2^64 - 4095, 2^64 - 1]`.
3. **Virtual Memory (`mm/mmap.c`, `mm/mprotect.c`) (5):**
   - `thm_vma_wx_forbids_rwx`: W^X invariant rules out `PROT_WRITE | PROT_EXEC`.
   - `thm_disjoint_no_shared_va`: disjoint intervals share no virtual address.
   - `thm_vma_mmap_preserves_table`: inserting a valid, disjoint VMA preserves all table invariants.
   - `thm_vma_table_confines_all_va_to_userspace`: induction over arbitrary `VmaTable` proves every mapped virtual address lies `< TASK_SIZE_MAX`.
   - `thm_page_refcount_no_uaf_on_unmap`: if `mapped >= 2` and `mapped <= refs`, unmapping one reference leaves `refs - 1 >= 1` (no premature free / UAF).
4. **FD Table & `struct file` Refcounting (`fs/file.c`) (6):**
   - `thm_is_eq_self`, `thm_is_eq_neq`
   - `thm_fd_slot_update_refcount_exact`: updating one FD slot changes the exact reference count of any target `struct file` by `new_matches - old_matches`.
   - `thm_fd_close_releases_iff_last_ref`: closing a slot decrements refcount to `0` if and only if `old_ref == 1`.
   - `thm_fd_dup2_same_file_no_spurious_free`: `dup2` replacing a slot referencing the same file never drops refcount to `0`.
   - `thm_fd_alloc_lowest_free_minimal`: allocating at `k` when all `< k` are occupied yields the unique minimal free FD.
5. **Credentials, Capabilities & Seccomp-BPF (`kernel/cred.c`, `kernel/seccomp.c`) (4):**
   - `thm_cap_drop_preserves_hierarchy`: dropping bounding-set bits preserves `CapEff ⊆ CapPrm ⊆ CapBnd`.
   - `thm_no_new_privs_blocks_setuid_escalation`: with `no_new_privs == 1`, `execve` cannot escalate a non-root `euid` or grant effective capabilities outside `CapPrm`.
   - `thm_seccomp_stack_monotonic`: composing stacked Seccomp filters via `min` never weakens an existing action.
   - `thm_seccomp_denied_cannot_reallow`: once a filter denies a syscall (`act < SECCOMP_RET_ALLOW`), appending an `ALLOW` filter cannot re-allow it.
6. **Linux 6.8 EEVDF Scheduler (`kernel/sched/fair.c`) (4):**
   - `thm_eevdf_all_ineligible_sum_strict`: if all tasks in a non-empty positive-weight `TaskList` were strictly ineligible (`v_i * W > S`), then `sum(w_i * v_i) * W > S * W`, contradicting `S = sum(w_i * v_i)`.
   - `thm_eevdf_decide_eligible`: decidability of existence of an eligible task.
   - `thm_eevdf_always_exists_eligible`: **Fundamental Existence / Zero-Deadlock Theorem** — for every non-empty `TaskList` with strictly positive weights, at least one task is guaranteed eligible (`v_i * W <= S`).
   - `thm_eevdf_deadline_advances`: advancing `vruntime` strictly advances virtual deadline `vd = ve + vslice`.

### B. Proved Executable Rattle Code (`src/linux_kernel_proved.rt` & `standalone_elf/linux_kernel_selftest.rt`)
- **`linux_kernel_proved.so`:** All **175 MIR/overflow/bounds/predicate obligations** (`proof/Lib.antt`) are discharged with `rattle-cdylib verdict -O3 --no-fallback`, zero `--unproved`, zero FFI import axioms, and all **10 C-ABI exports** unconditionally safe and require-free.
- **`linux_kernel_selftest.elf`:** All **14 MIR goals** (`standalone_elf/Lib.antt`) plus the 29 AnTT theorems are discharged under checked `RattleLinuxHost` logic via `rattle-cdylib verdict -O3 --no-fallback`, emitting **0 axioms** (no `.axioms` file) and executing natively with exit code `0`.

### C. Fail-Closed Negative Verification (`receipts/MUTANTS_RECEIPT.json`)
- **10/10 mutants rejected (`RC=1`, zero artifacts emitted):** 6 weakened/broken AnTT theorems, 2 off-by-one/W^X `.rt` implementation mutants, and 2 C-ABI boundary soundness mutants (exporting a `requires`-guarded or `unsafe` function).

---

## 2. What IS Empirically Validated (Not Formally Proved)

[`bench/run_live_linux68_diff.py`](./bench/run_live_linux68_diff.py) executes the compiled proved `linux_kernel_proved.so` in lockstep against a live running **Linux `6.8.0-107-generic x86_64`** kernel across all 5 subsystems (real syscalls, `/proc/self/maps`, `/proc/self/fd`, `/proc/self/status`, `prctl`, real stacked Seccomp-BPF filters, and randomized + closed-loop EEVDF runs). Differential testing provides high empirical confidence that our formal model matches Linux 6.8's observable semantics, **not** a formal proof of upstream Linux C code.

---

## 3. What Is Explicitly OUTSIDE Formal Proof (TCB & Model Boundaries)

1. **Upstream Linux 6.8 C / Assembly Kernel Source:** We did **not** verify Linux's ~35M lines of C and x86-64 assembly (`arch/x86`, `mm`, `fs`, `kernel`). Our proofs cover our Rattle/AnTT executable model of those 5 core subsystems.
2. **Compiler, Linker, Runtime & Hardware TCB:** As explicitly recorded at the bottom of `receipts/linux_kernel_proved.so.axioms`:
   > *"No theorem covers the executable. It also trusts the backend, the link, libc and all other code in the image."*
   The TCB includes `rattle-cdylib` (MIR lowering, AnTT kernel, codegen backend), the C linker (`cc`/`ld`), `libc`, x86-64 hardware, the host Linux 6.8 kernel, and Python `ctypes` when invoking the `.so`.
3. **C-ABI Foreign Caller Contract:** For `linux_kernel_proved.so`, foreign callers (e.g. C or Python `ctypes`) must pass valid, properly sized, aligned pointers/buffers matching each exported function's C signature. (By contrast, `standalone_elf/linux_kernel_selftest.elf` has no foreign caller and emits 0 axioms.)
4. **Fixed Model Capacities & Paging Mode:**
   - The executable `.rt` tables use fixed static capacities (`256` VMAs, `256` FDs / `256` file objects, `64` EEVDF runqueue tasks), whereas the abstract AnTT theorems (`VmaTable`, `TaskList`) quantify over arbitrary finite lists.
   - `TASK_SIZE_MAX = 0x00007ffffffff000` models x86-64 **4-level paging (`la57=False`)**, matching the live test kernel (`6.8.0-107-generic` with 4-level paging). 5-level paging (`LA57`) uses a larger userspace cutoff.
   - Capability bitmasks in `rattle_linux_cred_seccomp_step` model `u64` capability sets (`CapEff`, `CapPrm`, `CapBnd`); full Linux LSM hooks, namespaces, SMP lock ordering, and page-table hardware walks are not modeled here.
