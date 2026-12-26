# Exact positive-weight normalization and VJP/JVP invariants

This experiment checks arbitrary finite lists over the exact rational numbers in AnTT, imported through actual Rattle theorem/typing/verdict. It does **not** assert a proof of real exponential evaluation, full attention, floating-point kernels, compiler correctness, or timing.

For a **nonempty** list of strictly positive weights, S = sum(w) > 0, p_i=w_i/S, and sum(p)=1. Regard the log-weight tangent as an independent rational direction d_i, with the model assumption dw_i = w_i d_i. Then the normalized derivative is

    dp_i = p_i(d_i - sum_j p_j d_j)
         = w_i d_i / S - w_i sum_j(w_j d_j) / S^2.

The same operator is the VJP with d as the upstream gradient because its Jacobian is diag(p)-p p^T, symmetric. The formal list-level result checks the expanded quotient formula and centered normalized operator; independent dense rational Jacobian, symmetry and adjoint tests are empirical reference checks, not separately formal matrix theorems. The candidate proves sum(dp)=0 and invariance under shifting every direction by the same rational constant, for arbitrary list length. The positivity premise is explicit; normalization is not claimed for empty or zero-total data. The mathematical model is not a physical softmax implementation.

Actual positive theorem, typing and native checked verdict return 0. Native witness returns 42 and disassembly shows a constant mov/ret: **no rational native runtime benchmark or input-dependent execution claim**. The compiler reported no room for O3 tables under the 4GiB cap. Four actual false theorem/source variants each returned 1, with independently concrete counterexamples in oracle.py. Earlier syntax diagnostics preserved. Reproduce with compatible checked closure via RATTLE_CLOSURE_DIR=/path/to/closure bash prove.sh; then python3 oracle.py. Compiler/logic pins and exact artifact hashes in receipt.json. For each false variant, use prove.sh with selected source path as first argument and an isolated output folder as second argument; expect theorem rejection. The source and oracle use Apache-2.0-compatible experiment licensing; underlying upstream Rattle/AnTT license unchanged.
