# Conditional fused arithmetic slice (checked)

This extends the exact binary32 prior source. For finite normal A,B,C, suppose sign(C)=sign(A)*sign(B) and biased exponent e_C=e_A+e_B-127 in [1,251]. Their exact sum before rounding is (m_A*m_B + 2^23*m_C) * 2^(e_A+e_B-300). That integer is in [2^47,3*2^47), so one RNE at shift24 or shift25 followed by exponent carry produces the represented finite normal value.

The actual CPU numerical oracle verified 22,304 random aligned finite normal tuples against libm.fmaf (4,620 wrong results from separate rounding). This is not a universal FMA proof, driver proof or GPU execution. Actual Rattle theorem and MIR typing passed, native verdict without --unproved produced a runnable ELF, three deliberate false controls failed the named theorem goals. Exact source/logic/core, artifact and mutant hashes in rattle_receipt.json; all scoped to these contracts. O3 tables omitted at existing 4GiB VAS cap, so no optimized-build equivalence claim.

A single rounding is essential for the distinct peer SASS axpby and mul_add kernels, whose actual inspected order differs from separately rounded matrix PTX. Disassembly and cubin identity receipts remain in the prior FP32 experiment and checker refinement; no proprietary tool binaries are redistributed here.
