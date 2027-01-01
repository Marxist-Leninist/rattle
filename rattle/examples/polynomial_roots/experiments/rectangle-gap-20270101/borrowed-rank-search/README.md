# Proved borrowed rank search

The owned-Vec experiment now has a reusable borrowed slice counterpart
with no consumption or cloning of the input. The contract proves
termination, result bounds and the adjacent left/right bracket for any
slice. On a sorted nondecreasing slice the bracket is the usual lower
bound. Sortedness of the caller's active set remains an external premise.

The checked Rattle compiler proved the package and produced a native
x86-64 Linux executable whose witness returned 42. Two native tests
passed, including 136,717 vector/key pairs (arbitrary slices for the
adjacent bracket and sorted slices compared with a linear oracle).
Changing the final return to zero was rejected on the right boundary
postcondition. Earlier failed adaptations reflected the reference
representation and generated field names; the final proof corrects those.

No production solver integration, whole container invariant,
arbitrary-rational rank mapping, wall-time speedup or GPU proof is
claimed. Reproduce with Preview 4 using cargo-rattle prove and
cargo-rattle test. The larger exhaustive fixture is a separate native
runtime test source under tests/, not part of the proved executable.
