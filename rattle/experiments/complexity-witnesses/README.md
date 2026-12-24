# Experimental Rattle complexity witness library

This source-only experiment combines executable Rattle contracts and an AnTT mathematical cost model. The actual compiler passed theorem, MIR typing and native standalone verdict; the resulting program exited 42. It rejected both intentionally false mathematical controls with concrete counterexamples at n=1. See MEASURED.json for exact source, toolchain, stage and diagnostic hashes. It is a standalone experiment, not a new general-purpose compiler cost-analysis pass.

## Mathematical API

`Asymptotic.antt` defines Big O, Big Omega and Big Theta for functions on **unbounded natural numbers**. An upper witness contains a positive integer multiplier c, a threshold n0 and a proof that for every n >= n0, f(n) <= c*g(n). A lower witness uses the reciprocal integer convention, g(n) <= c*f(n), equivalent to allowing a positive rational lower multiplier. Theta requires both.

* `linear-order`: Theta(n+1,n), upper witness (2,1), lower reciprocal (1,1).
* `constant-order`: Theta(1,1), both witnesses (1,0).
* `linear-not-constant`: disproves **every** Big O(n+1,1) witness, taking n=c+n0+1. This is a theorem about an abstract cost function, not a finite regression sample.
* The false witness mutant changes the upper multiplier to 1; the checker rejects it at n=1 (2 <= 1 is false).

## Executable scoped contract

`counted_increment(n)` tallies one logical increment per loop iteration. `Invariants.antt` proves the loop invariant left+ticks=n. Its verified return is n, identical to `closed_increment(n)`, which returns n directly. For positive bounded u32 inputs, `charged_linear(n)` verifies n <= result <= 2*n, with result n+1; `charged_closed(n)` returns 1. The chosen charge is one unit for each tally increment plus one completion unit; the executable counters, invariant and arithmetic are verified under the pinned assumptions. The loop is not declared total in this example, so the contract proof is not a separate formal termination certificate (the decrement explains why it terminates on bounded natural inputs). The false counter mutation increments by 2 and violates invariant preservation at n=1.

The separate abstract natural-number functions establish asymptotic behavior of this declared charge model; they are not a formal whole-compiler transformation proof relating arbitrary machine-code cost to source-level costs. This is an intentionally small elementary example, not a claim that an arbitrary algorithm has a minimal implementation.

## Instruction and runtime verification

A dynamic machine instruction is not the same unit as a source event or CPU cycle. Static code length, repeated instruction execution, processor latency, cache/memory traffic and measured wall time are different quantities. Report the exact architecture/build, count region, inputs and output parity; use repetitions and matched baselines before asserting a speedup. A shorter dynamic trace does not prove globally minimal code, and fewer instructions may be slower.

## Reproduce

Use a compatible Rattle compiler and pinned logic inputs (see MEASURED.json) in a fresh working copy. Set absolute paths for RATTLE, LOGIC_ROOT (source checkout), CALL_TABLE (generated source), LOGIC_HASHES (logic hash manifest) and CHECKED_LOGIC (prechecked Linux logic). Run ./prove.sh. The portable wrapper expresses the same checked commands and has been syntax-checked; compiler results were obtained with a guarded runner using the same commands and the pinned profile. Reproduction needs these prebuilt/checked logic dependencies, not just this directory. No compiler binary, theorem cache, user data, or private infrastructure files are distributed. Root repository Apache-2.0 terms and attribution are preserved.

### Separate measured Pi limb-multiply example

The included `pi-trace/` directory shows why instruction-level verification and speed measurements must both be retained. The exact original profiler single-stepped one local forked child's call from the indirect call instruction through return to the wrapper. It verified output against independently computed base-1e9 schoolbook products before accepting a trace. All 36 synthetic cases passed (six row counts, three patterns, two input alignments). Both libraries used O3. Rattle executed 432 vs C 138 instructions for one row, but 3,191 vs 3,393 for 32 rows. This region count includes fixed call overhead; it isn't a CPU cycle count or global lower bound.

Separate 100,000-row exact matched runtime tests gave medians 2.312033 ms (Rattle) and 2.335696 ms (C), yet the median paired difference favored C by 71.837 microseconds, and Rattle won only 8/21 pairs. That is not robust evidence of a wall-clock win. Raw source/aggregate CSV and JSON are included, plus hashes of the measured DSOs (not the binaries). The exported foreign ABI was linked explicitly unproved; the standalone complexity theorem above does not prove this separate multiply machine implementation. Build the two libraries using the supplied example wrapper and compatible pinned core, then run `./trace.sh /absolute/path/to/mul.so /absolute/path/to/c.so` in the pi-trace directory on Linux x86-64. The portable wrapper is syntax-checked, not freshly rebuilt here.
