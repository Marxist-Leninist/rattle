# Scoped x86-64 integer arithmetic semantics
This is a machine-semantics qualification fixture, not a complete ISA model or Lean replacement.
The C oracle uses unsigned 128-bit exact arithmetic and signed mathematical bounds, independently of
native flags. Actual host instructions ADD, ADC, SUB and SBB at 8/16/32/64 bits and AH MOV are
executed by inline assembly. Carry-in is established by BT before each operation;
arithmetic defines all six observed flags, and PUSHFQ reads them. The oracle checks
CF, PF, AF, ZF, SF and OF, full RAX after each arithmetic instruction, and AH write isolation.
All 8-bit operand pairs, both carry inputs, and four operations are exhaustive.
Other widths use 121 boundary pairs plus 10,000 deterministic random operand pairs per width
and both carry inputs/four operations. No REX encoding for AH is generated. No flag preservation
claim is made for unrelated bits or instructions. The printed AF/PF counts are mutant witnesses,
and all six mutants disagree on real native results.

Useful ML applications: machine lowering of packed integer operations, exact multiword carry,
quantized accumulators and register allocation. Floating point, vector lanes, instruction decoding,
concurrent memory, page faults, OS and JIT translation are explicitly outside this fixture.
The test uses only synthetic operands.

`semantics.rt` is a candidate Rattle arithmetic/alias contract source; no theorem, typing,
verdict, or native Rattle execution was performed. ADD packed arithmetic stores the carry in
bit w; SUB uses M+a-b-c, where bit w is complemented for borrow. Widths 8, 16, 32 fit u64;
64-bit machine tests use an independent u128 C oracle, not an asserted Rattle overflow proof.
A future compiler stage must qualify the actual source and explicit false-contract controls;
proof of a Rattle formula alone cannot prove that a hardware vendor implements its ISA.

Reproduce: cc -std=gnu11 -O2 -Wall -Wextra -Werror differential.c -o differential;
then run ./differential on x86_64. Result: 767,192 arithmetic + 256 AH writes passed.

Three false Rattle contract sources are staged in mutants/. Their intended rejection is not yet compiler-tested.
