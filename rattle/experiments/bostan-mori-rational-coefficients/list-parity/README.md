# Checked parity deinterleaving for finite coefficient lists

This extends the earlier Bostan–Mori **integer parity-index** theorem with six actual machine-checked AnTT theorems over arbitrary finite lists of any type A and unbounded natural-number indices. Lists include empty, odd-length and even-length cases. The library defines `evens` (indices 0,2,4,...), `odds` (1,3,5,...) and `weave`.

- Structural induction proves `weave(evens xs, odds xs) = xs`.
- Lengths sum exactly to the original length; odd length ≤ even length ≤ odd length+1.
- Exact Option lookup: for every n, `get_elem?(evens xs,n) = get_elem?(xs,2n)` and `get_elem?(odds xs,n) = get_elem?(xs,2n+1)`, also proving equality of the out-of-range `none` cases.
- The native Rattle `select6` implements the connection to an array: for every array of six u64 values and half≤2, parity≤1, the selected value at 2·half+parity satisfies the corresponding generic even/odd specification. Actual theorem and typing/verdict passed without --unproved or emitted axioms. **Native smoke is constant-folded**: exact emitted main is `mov eax,42; ret`; the six source-level fixed-array witness calls are folded, and the dynamic selector symbol is absent. No runtime parameterized selector execution or machine throughput claimed.

Two false controls were actually rejected without theorem emission: remove +1 from the odd-index specification (a singleton already disproves it, exact Path type mismatch), and reverse native parity in array indexing (intended even/odd return obligations fail). Exact source/toolchain/theorem/typing/ELF/negative-log hashes and disassembly details in receipt.json; diagnostic scratch-prefix removed only from published text; no binaries redistributed.

Independent deterministic Python reference: 1,613 finite lists, 51,762 Option lookup comparisons and 10,483 detected incorrect-projection queries. A distinct rational convolution reference tested 400 Q(x)Q(-x) products, 3,000 odd coefficients zero and 371 incorrect missing-sign cases detected. **Convolution cancellation is still only empirically checked here**; the generic checked list theorem is a necessary projection component, not a complete Bostan–Mori extraction proof, polynomial multiplication theorem or unit-denominator invariant. Prior exact rational and modular reference suite remains separate. No new spending, GPU/GETH build or performance claim.

To reproduce: `python3 oracle.py`; with the exact compatible checked minimal core, compiler and logic pins in receipt.json, use `bash verify.sh ABSOLUTE_CHECKED_CORE_DIR ABSOLUTE_COMPILER`. One CPU, 4 GiB virtual-address cap, host available memory ≥6 GiB, timeout60 seconds/step. The native compiler noted no room for O3 library optimization tables. 
