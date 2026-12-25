# Proof Scope, Boundaries, and Trusted Computing Base (TCB)

This document states precisely **what is formally proved**, **what is empirically validated live against Linux 6.8**, and **what remains outside the formal proof** in `experiments/rattle_linux_kernel_deep_proof`.

---

## 1. What IS Machine-Checked (Formal Proof)

### A. Dependent-Typed AnTT Theory (`proof/LinuxDeepProof.antt` — 33 Theorems, Zero Axioms)
All 33 theorems are type-checked by Rattle's AnTT kernel with zero user axioms and zero postulates:

1. **Foundational `min_nat` / `max_nat` lattice lemmas (6):**
   - `thm_min_nat_le_left`, `thm_min_nat_le_right`, `thm_min_nat_glb`, `thm_max_nat_ge_left`, `thm_max_nat_ge_right`, `thm_max_nat_lub`
2. **Linux 6.8 eBPF Verifier & `tnum` Abstract Domain (`kernel/bpf/verifier.c`, `kernel/bpf/tnum.c`) (10):**
   - `thm_tnum_const_sound`, `thm_tnum_const_mem`: exact singleton concretization of `tnum_const(c) = (c, 0)`.
   - `thm_tnum_add_sound`: interval soundness of `tnum` addition over-approximation.
   - `thm_tnum_intersect_interval_sound`, `thm_tnum_intersect_empty_unsat`: sound interval narrowing and dead-branch pruning.
   - `thm_bpf_stack_access_safe`: FP-relative stack access (`neg_off ∈ [1, 512]`, `sz ≤ neg_off`) guarantees every accessed byte lies inside `[0, 512)`.
   - `thm_bpf_map_bounds_no_oob`: map/packet pointer-offset bounds guarantee zero OOB access for every concrete offset in `[lo, hi]`.
   - `thm_bpf_dag_fuel_strict_decrease`: strict forward progress (`pc < next_pc ≤ n`) strictly decreases fuel `n - pc`, guaranteeing CFG termination.
   - `thm_bpf_uninit_reg_rejected`, `thm_bpf_exit_blocks_ptr_leak`: rules out reading `NOT_INIT` registers and leaking kernel pointers in `R0` at `BPF_EXIT`.
3. **Linux 6.8 `io_uring` Ring Protocol & Fixed-Buffer Safety (`io_uring/io_uring.c`) (6):**
   - `thm_uring_u32_wrap_distance_exact`: exact unsigned 32-bit modular wraparound ring distance `(2^32 - head) + tail`.
   - `thm_uring_mask_index_in_bounds`: modular/power-of-two ring slot index strictly `< cap`.
   - `thm_uring_submit_preserves_cap`, `thm_uring_complete_conserves_fifo`: capacity safety and exact FIFO conservation `submitted == completed + pending`.
   - `thm_uring_regbuf_bounds_no_wrap`: fixed-buffer `(off, len)` access has zero OOB and zero `u64` wraparound.
   - `thm_uring_unregister_blocks_uaf`: `IORING_UNREGISTER_BUFFERS` is impossible while `inflight_refs >= 1`.
4. **x86-64 4-Level Hardware Page Table Walker (`arch/x86/include/asm/pgtable_64.h`) (6):**
   - `thm_x86_64_va_decompose_bounds`: valid lower-half 4-level indices reconstruct canonical `va < 2^47 < 2^48`.
   - `thm_x86_64_user_va_pgd_lower_half`: every canonical user VA `< TASK_SIZE_MAX` (`0x00007ffffffff000`) MUST have `pgd < 256` (hardware KPTI / root-PGD separation).
   - `thm_x86_64_eff_and4_monotonic`, `thm_x86_64_eff_nx_monotonic`: hierarchical monotonicity of `US`, `RW`, and `NX` across all 4 levels (`PGD -> PUD -> PMD -> PTE`).
   - `thm_x86_64_pte_wx_safety`: W^X invariant forces any writable page (`eff_rw == 1`) to have `eff_nx == 1`.
   - `thm_x86_64_smep_smap_blocks_user_page`: SMEP/SMAP supervisor isolation rules out accessing/executing a user page (`eff_us == 1`).
5. **Linux 6.8 Multi-CPU RCU Grace-Period Reclamation (`kernel/rcu/tree.c`) (5):**
   - **`thm_rcu_no_uaf_soundness`**: inductive proof over arbitrary finite `CpuList` — if `AllSafeForCb cb_gp cs` holds, NO CPU can hold a pre-existing RCU read lock from `epoch <= cb_gp` (zero RCU UAF).
   - `thm_rcu_decide_safe_for_cb`: constructive decidability of SMP reclamation safety over arbitrary `CpuList`.
   - `thm_rcu_gp_monotonic_reclaim`: completing `gp_done` makes every older callback `cb_gp <= gp_done` safe across all CPUs.
   - `thm_rcu_nested_unlock_preserves_reader`, `thm_rcu_qs_discharges_cpu`: nested `rcu_read_unlock` preservation and quiescent-state discharge.

### B. Proved Executable Rattle Artifacts
- **`linux_deep_proved.so`:** All **316 MIR/overflow/bounds/predicate obligations** (`proof/Lib.antt`) discharged under `rattle-cdylib verdict -O3 --no-fallback`, zero `--unproved`, zero FFI import axioms, and all **5 C-ABI exports** unconditionally safe and require-free.
- **`linux_deep_selftest.elf`:** All **27 MIR goals** (`standalone_elf/Lib.antt`) + 33 AnTT theorems discharged under checked `RattleLinuxHost` via `rattle-cdylib verdict -O3 --no-fallback`, emitting **0 axioms** (no `.axioms` file) and executing natively with exit `0`.

### C. Fail-Closed Mutants (`receipts/MUTANTS_RECEIPT.json`)
- **10/10 mutants rejected (`RC=1`, zero artifacts emitted):** 6 broken AnTT theorems, 2 off-by-one/W^X `.rt` implementation mutants, and 2 C-ABI export soundness mutants (`requires` and `unsafe`).

---

## 2. What IS Empirically Validated (Not Formally Proved)

[`bench/run_live_linux68_deep_diff.py`](./bench/run_live_linux68_deep_diff.py) executes the compiled proved `linux_deep_proved.so` directly against a live running **Linux `6.8.0-107-generic x86_64`** kernel (`SYS_bpf(BPF_PROG_LOAD)`, `SYS_io_uring_setup`/`register`/`enter` with real `mmap`'d kernel rings, `/proc/self/maps`, `/proc/self/pagemap` live hardware PFNs, and `SYS_membarrier(MEMBARRIER_CMD_GLOBAL)` + 10,000-step multi-CPU RCU stress). Differential testing gives strong empirical evidence that our formal model matches Linux 6.8's observable semantics, **not** a formal proof of upstream Linux C code.

---

## 3. What Is Explicitly OUTSIDE Formal Proof (TCB & Model Boundaries)

1. **Upstream Linux 6.8 C / Assembly Kernel Source:** We did **not** verify upstream Linux's ~35M lines of C and x86-64 assembly (`kernel/bpf/`, `io_uring/`, `arch/x86/mm/`, `kernel/rcu/`). Our formal proofs cover our Rattle/AnTT executable model of those 4 subsystems.
2. **Compiler, Linker, Runtime & Hardware TCB:** As noted in `receipts/linux_deep_proved.so.axioms`:
   > *"No theorem covers the executable. It also trusts the backend, the link, libc and all other code in the image."*
   The TCB includes `rattle-cdylib`, the C linker, `libc`, x86-64 hardware, the host Linux 6.8 kernel, and Python `ctypes` for `.so` invocations.
3. **eBPF Verifier Subset Scope:** `rattle_linux_bpf_verify_prog` verifies a forward-DAG subset of Linux 6.8 eBPF (`R0..R10`, `ALU64`, `ALU32`, `JMP`, `JMP32`, 512-byte stack bitmap, `PTR_TO_CTX`, `PTR_TO_MAP_VALUE`, up to 256 instructions / 32 DFS worklist states). Full Linux eBPF features such as helper calls (`BPF_CALL`), bounded backward loops (`bpf_loop` / state pruning), BTF/kfuncs, spinlocks, and JIT x86-64 lowering are outside this model.
4. **Page-Table, `io_uring`, and RCU Model Boundaries:**
   - The page-table walker models 4-level x86-64 paging (`TASK_SIZE_MAX = 0x00007ffffffff000`, 4 KiB leaves); huge pages (`2 MiB`/`1 GiB` PS bit), 5-level `LA57`, PCID/TLB shootdowns, and hardware dirty/accessed writes are not modeled.
   - `io_uring` models SQ/CQ ring indices, wraparound, CQ overflow, and registered fixed-buffer bounds/refcounting up to 256 entries / 16 buffers; `SQPOLL` kernel threads, async worker pools, and multi-shot/provided buffer rings are not modeled.
   - RCU models discrete grace-period epochs and nested `rcu_read_lock()` over up to 64 CPUs / 256 callbacks in `.rt` (and arbitrary finite `CpuList` in AnTT); lock-free hardware memory ordering (LKMM store-buffering/acquire-release) and hierarchical `rcu_node` tree fan-out are outside this model.
