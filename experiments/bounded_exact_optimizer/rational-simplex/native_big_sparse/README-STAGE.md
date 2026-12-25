Source-only hypothesis: signed slack columns equal row-transform columns times
the original sign. If M=diag(s) with s=±1, original tableau slack block M;
after row operations T, slack block T*M. Therefore c_B^T*T*M is the exact
original inequality multiplier. No duplicate transform matrix or second sign
flip is needed, including active subset after artificial-row elimination:
all remaining active rows retain this invariant. Pivot normalization and
elimination preserve it exactly over rationals. Entering column becomes exact
1 in the pivot row, exact 0 in every other active updated row. Eliminations
use a frozen nonzero normalized pivot-column list, one scan per pivot,
not per affected row. Resource arithmetic guard is unchanged; skip eliminated
work, no lowering of bit/op limits or redefinition of charged limb steps.
Conservative historical cell cap/wire count remains as before (overcharges
actual storage). Dense allocation persists; not a sparse revised simplex.
Need independent oracle, native eight-case pilot incl all boundary abstentions,
frozen reused32 diagnostic, independent new qualification only after no tuning.
