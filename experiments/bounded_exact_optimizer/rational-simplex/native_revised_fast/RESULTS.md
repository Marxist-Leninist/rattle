# Native revised eta solver: exact fast division and rational special cases
Actual standalone native prior 972 arithmetic tests +2 cap/domain controls,
720 independent raw quotient/remainder cases (32–1024-bit divisors),
1600 targeted exact rational operations, 2160 rejected forged quotient/
remainder checker controls, four additional domain/cap controls passed.
Actual integrated native 96 independently known LP/Farkas tests and96
finite cutoff controls passed. Same frozen six earlier 50-variable
engineering diagnostics, same 100M native charged limb operation cap,
normalized512-bit, 1500 pivots, conservative dynamic storage charge.
One exact completed model (7811/12,106 pivots) unchanged; charged limb
steps 95,670,505 ->73,588,886 (23.08% less) and inclusive elapsed
2.672->1.855s (1.44x single serial case, no repeated timing).
Other five remain unknown at cap; pivots91->98,82->87,87->91,90->94,90->95.
Six-case cap-inclusive total15.597->15.292s, not a completed-solve
performance comparison. 24 forged status/count/bound controls rejected.
No new 50-variable feasibility capacity claim; no guarantee external or
unknown hardware performance. Source uses exact quotient-bit recurrence,
canonical unit/equality special cases and same charge/bit guards.
Native build --unproved; prior six scoped scalar limb theorem/MIR helpers
are byte-identical, but new divider, rational operations, revised engine,
runtime/checker not formally proved end-to-end.
