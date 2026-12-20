# Proof preparation memory pilot

Experimental only. Drops preparation allocations before `check_and_assemble`; validation, selected proof obligations and proof inputs are intended to remain unchanged. The source edit itself is not yet compiled or benchmarked. Verify it with a fresh matched compiler build, theorem output and typing parity, explicit rejection cases, and peak anonymous RSS plus wall time before any promotion. `--unproved` behavior is unchanged.

Rattle/AnTT checked the additive live-memory model in a separate proof. It does not certify the implementation or guarantee lower observed RSS.
