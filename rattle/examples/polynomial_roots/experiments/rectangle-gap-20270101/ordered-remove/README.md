# Ordered active rank removal

Removes one rank from a sorted `Vec<u32>` at a valid index. This native Rattle function proves the exact list splice, one-element length reduction and global nondecreasing order of every remaining index pair. The proof maps indices to the original vector in three cases: both before the deletion, one before and one after, or both after. It performs no runtime sortedness rescan. The caller must establish the input order and index bound.

Preview 4 (`9e57822798fe1ee3dd8db771fc9cd88ac631c053`) proved five steps; the proved Linux executable exited 42. A separate native test file containing the identical function checked all 4,620 deletions of 791 ordered vectors (length 1 through 7, values 0 through 4) against append-based deletion and an independent all-pairs oracle. Changing `remove` to `swap_remove` was rejected at the exact splice and order postconditions; `[1,2,3,4]` with index zero is a concrete failing order example. No full sweep or solver proof or timing claim is made.

Run `cargo-rattle prove`; copy `tests/oracle-main.rt` to `src/main.rt` in a separate test copy to run the oracle. For the mutant, use its source and only the default auto tactic. `qualification.json` gives exact proof and source hashes.
