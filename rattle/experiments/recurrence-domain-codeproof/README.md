# Exact first-order recurrence domain certificates

Native annotated Rattle source `recurrence/main.rt` passed theorem checking,
MIR typing and native verdict (exit 42) from the same source. Three changed
programs were rejected on their named obligations. The domain checks apply to
bounded nonnegative machine integers; they do not constitute a native proof
of arbitrary-precision recurrence solving, all signed inputs or induction
across arbitrary n.

Independent exact rational solver `python3 first_order.py` finds a factored
Pochhammer expression for (a*n+b)y[n+1]=(c*n+d)y[n], n>=0, if the leading
coefficient never vanishes on that domain. It refuses singular cases rather
than claiming uniqueness. Evaluation uses exact finite products. The exact
oracle qualified 1,060 problems, refused 140 singular, verified 21,200 steps
and rejected all 21,200 perturbed next values. Its central binomial sequence
check includes 41 values and a singular counterexample: multiplying the
relation by n-5 allows doubling all values from n=6 onward without changing
initial data, so a zero factor does not preserve solution uniqueness.

Use `python3 prove-one.py recurrence` with compatible compiler and checked
logic (RATTLE, LOGIC_ROOT, CALL_TABLE, LOGIC_HASHES, CHECKED_LOGIC); isolate
resource usage. Continued work expands signed/arbitrary-precision algebra and
native induction certificates. No universal symbolic solver or compiler/OS
correctness claim.
