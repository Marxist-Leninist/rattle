# Adjacent order implies global order

The active rectangle set requires globally ordered ranks. The native Rattle checker calls the standard library's adjacent-order scan. A generic checked induction over lists converts adjacent evidence into an exact all-pairs nondecreasing guarantee: if `is_ordered` returns true, every `i < j` with values at both positions has `x <= y`. This is a soundness proof, not a formal converse. The checker consumes a Vec; a production borrowing variant and order-preservation without rescanning are separate obligations.

Preview 4 (`9e57822798fe1ee3dd8db771fc9cd88ac631c053`) proved five steps; the proved Linux executable exited 42. A separate native test file includes the exact same function and compares it against an independent quadratic all-pairs oracle for 19,531 vectors of length 0 through 6 over five values (462 ordered). The always-true mutant was rejected by the all-pairs postcondition. No whole-solver proof or speedup is claimed.

`qualification.json` records exact hashes and results. Run `cargo-rattle prove`; copy the oracle source to `src/main.rt` in a separate copy to run tests. For the mutant, copy its source and use only the default auto tactic (no theorem that refers to the deleted call).
