# Memory schedule, peak-space and cumulative logical I/O witnesses

This extension builds on the exact unbounded natural-number Big O/Omega/Theta witness module published one commit earlier. It intentionally separates three layers: a declared accounting schedule, a small executable computation with two staging arrangements, and actual memory traffic. The first two have scoped verified contracts; actual machine memory traffic is outside the theorem.

For n >= 1 inputs, define selected logical bytes as one input byte per item, a two-byte transformed value written into a staging slot, and two bytes read from staging to consume the value. Exclude accumulators, input/output container capacity, address/control metadata and final result storage. Materialized runs reserve n staging slots simultaneously, while the reuse schedule reserves one slot and consumes each value before overwriting. Both schedules count reads/writes independently. Each schedule has separate verified scalar counters: maximum simultaneous temporary payload (bytes), cumulative input reads, cumulative staging reads, cumulative staging writes. The quantity is not process RSS, stack frame size, heap allocator overhead, actual load/store instruction traffic, cache misses, physical disk/flash traffic or network bytes. CPU/compiler optimizations may retain/eliminate the values entirely in registers.

| Declared cost | Materialized | Reused |
|---|---:|---:|
| Peak logical staging bytes | 2n | 2 |
| Input bytes read | n | n |
| Staging bytes read | 2n | 2n |
| Staging bytes written | 2n | 2n |
| Sum of selected transfers | 5n | 5n |

The schedules explicitly separate a bounded u32 machine input from the arbitrary-natural-number mathematical generalization. `Space.antt` imports the prior `Asymptotic.antt` module and proves upper/lower witnesses: materialized peak Θ(n), reused peak Θ(1), staging transfers Θ(n), total selected transfers Θ(n). It also shows materialized peak and selected transfers cannot have Big O(1) witnesses by choosing a larger natural input n=c+n0+1. Threshold is 1, positive integer multipliers as in the parent module.

The concrete bounded program uses two byte inputs a,b, transforms each to u16(x)+1 and adds them in u32. The materialized pair and reused-pair functions each verify the same exact result a+b+2. The former uses two simultaneously available 16-bit staging values, the latter one mutable value overwritten after consumption. No claim that the general n-element schedule has an actual machine-code implementation or physical memory bound, or that one implementation is globally optimal. The actual native verdict executed main and exited 42, passing all 65,536 input pairs against the independent integer formula and boundary schedule checks including maximum u32. The named false controls confuse peak with cumulative staging reads, reuse the wrong input value, and supply an invalid transfer witness. All three were rejected by the real checker at named mathematical goals (reused_reads at n=0, reused_pair at a=1,b=0, selected-transfer-order at n=1).

For a real disk/memory benchmark, additionally measure admitted placement/lifetime/allocator behavior, bytes read/written at the specified logical layer (e.g. filesystem calls vs physical devices), peak live allocation and RSS separately, page cache and cold/warm runs, matched exact results and workload, and wall time. Do not infer physical I/O or speed from this source-level accounting.

## Reproduction

The exact source and checked-stage hashes are in MEASURED.json. From this subdirectory, use a compatible compiler and prechecked Linux logic dependencies with absolute environment paths RATTLE, LOGIC_ROOT, CALL_TABLE, LOGIC_HASHES, CHECKED_LOGIC. Run ./prove.sh in a fresh working copy of this branch; it reads the unchanged parent Asymptotic.antt and logic.tsv. This portable wrapper corresponds to the actual guarded proof commands; it is syntax-checked, not a separate compiler rerun. No compiler binary, prechecked artifacts or private machine paths are distributed. Repository Apache-2.0 terms and attribution are preserved.
