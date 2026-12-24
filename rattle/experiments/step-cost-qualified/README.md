# Exact serial step-cost target

A net saving S from baseline step time T, with integer microseconds and 1 <= T <= 10^10, 0 <= S <= T, leaves T-S. The criterion for at least 1.1x throughput at equal work is 11(T-S) <= 10T, equivalently 11S >= T. This is a cost-model predicate, not a claim that individual kernel savings are additive, measured on the critical path, or translate to actual training.

The same Rattle source passed theorem, MIR typing and native verdict (exit 42). The three deliberately incorrect variants were rejected in their respective return obligations: time +1, relaxed 12*S and strict 11*S > T. See progress.json and independent integer oracle.

For nonzero residual time the algebraic speed ratio is T/(T-S). Zero residual time is treated only as satisfying the bounded inequality, not a physically attainable speed. Hardware measurement and matched full-trainer replay remain required. No model weights, training data, or live configuration are included.
