# Factored optimizer state: checked storage and residual admission

Same annotated native Rattle code qualified through theorem, MIR typing and native verdict (exit 42). Three wrong variants rejected in named proof obligations. All data are synthetic.

Storage: dimensions 1..65535, exact logical element counts; with a dense first moment, 4096x4096 requires 33,554,432 dense slots versus 16,785,408 factored slots, not physical RAM or disk traffic. The second moment alone uses 8192 slots versus 16,777,216. Independent exact oracle has 34,848 count checks.

Quality admission: bounded nonnegative integer cell residual and exact rational comparison, with nonzero total and denominator. 600 independent matrix examples, 12,372 cell checks; 288 exact rank-one and 305 nonexact, seven zero. The bounded per-cell theorem is not a full squared-error reduction, floating-point correctness, training convergence or production deployment guarantee.

Source only. Run the compiler theorem, typing and verdict stages on main.rt with Lib.antt; negative mutant files must fail theorem checks. Python standard library oracle.py in each directory independently reproduces the finite evidence. Qualification JSON includes artifact hashes, runtimes, resource readings and exact negative obligation lines.
