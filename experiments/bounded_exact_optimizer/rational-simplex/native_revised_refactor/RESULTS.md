# Native fraction-free revised simplex refactor: negative utility gate
Force-refresh3 native variant compiled under pinned Rattle toolchain and
bounded single-core/4GiB VAS. Exact 96 independent known LP/Farkas outcomes
and 96 finite cutoff controls passed; 92 cases reached >=3 pivots, therefore
the forced refresh code exercised. Per-refresh independent inverse residual
verified against actual original basis columns before adoption, exact
integer division remainder checked. Native build --unproved; no whole solver,
compiler/runtime or new integer-algorithm formal proof. Prior scoped six
scalar limb helpers byte-identical.

Refresh32 actual separate native candidate compiled and tested on six
previously unresolved 50-variable engineering cases at unchanged
100M charged limb steps, 512 normalized-bit and 1500-pivot cap, dynamic
storage/workspace bounded. All six remain unknown; prior eta-only solved
one (7811/12). Refactor pivots 90,76,96,86,84,84 vs eta-only
91,82,106,87,90,90 respectively. This is negative utility; keep eta-only
as preferred native candidate. 24 forged status/count/bounds controls
rejected; no false certificates. Single serial elapsed cap-inclusive
comparison is not a completed solve speed comparison. New factorization
integer computations charged through same existing limb operation guards;
temporary raw bound 2*bits+64, normalized 512-bit. Conservative coexisting
workspace 4*n^2+8*n cells plus prior sparse state. No larger scale or
frequency tuning on these reused cases. Python refactor32 success on six
under different rational/integer accounting remains separate.
