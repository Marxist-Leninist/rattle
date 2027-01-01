# Ordered active sequence edits

The rectangle sweep needs insertion and deletion that preserve the remaining active interval order. This small native Rattle module proves exact sequence-splice contracts for `Vec<u32>` using the standard library's verified insert/remove specifications. Insertion is conditional on successful allocation; removal is total for a valid index. Sortedness, index selection, rank-map equivalence and the full geometric sweep are separate proof obligations.

Preview 4 (`9e57822798fe1ee3dd8db771fc9cd88ac631c053`): `cargo-rattle prove --no-cache` proved the program in 5 steps. The resulting native executable exited 42. A separate test-only file containing the exact same functions ran two native tests: 5,461 sequences and 395,038 comparisons against an independent append-based splice oracle, including insert/remove round trips. The two wrong implementations (always insert at zero; swap-remove instead of order-preserving removal) failed their splice postconditions. No timing improvement or complete root solver correctness is claimed.

See `qualification.json` for reproducible source and proof hashes. Use the normal `cargo-rattle prove` command in this crate; copy `tests/oracle-main.rt` to `src/main.rt` in a separate test copy to run the exhaustive native oracle. The two negative source files are in `tests/`.
