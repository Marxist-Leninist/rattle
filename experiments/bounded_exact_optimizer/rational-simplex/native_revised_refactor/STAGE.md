Source-stage native Rattle fraction-free sparse-map refactor refresh32.
Same native charged limb operation budget and bit caps, including every
new integer operation through existing limb helpers. Temporary integer
bits use existing 2*normalized_bits+64 guard; actual reduced coefficients
remain normalized 512-bit capped. Coexisting workspace conservatively
charged 4*n*n+8*n cells plus prior sparse/eta/history, before factorization;
storage charges differ from old dense cells. Sparse sorted row union
with Bareiss exact division (reject nonzero remainder); zero eliminated
coefficient still rescales original nonzero entries. Row-scale LCM exact.
Back substitution accumulates coefficient/pivot ratios and RHS/pivot
ratios exactly. Verify complete inverse times actual basis identity
before adopting it and discarding eta product. No f64.
Independent oracle: compile force-refresh3 variant identical except fixed
refresh constant, run 96 known LP cases with exact Fraction certificates
and cutoff controls; require actual cases >=3 pivots. Compile refresh32
production candidate separately and run six previous 50-var focus cases
only after oracle. Native result not yet measured. No claim that refresh
helps under current 100M cap; it may exhaust operation or workspace cap.
Whole native solver remains --unproved; unchanged scoped scalar limb proof.
