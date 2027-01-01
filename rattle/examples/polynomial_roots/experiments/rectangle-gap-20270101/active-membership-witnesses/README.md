# Membership witnesses for all non-selected sources

This is a conditional one-event extension of the previous active-ID uniqueness proof. A source ID is present if a concrete index witnesses its occurrence in the active ID vector. For every queried ID other than the selected event's source, the transition preserves membership **in both directions**, with an explicit bounded index witness. This includes successful insertion, successful retirement, and rejected transitions. A selected source is handled by the preceding proven start-fresh, start-present and end-absent contracts.

The AnTT lemmas transport witnesses through exact list splices: on insert, original indexes below the insertion point survive and indexes at or above it shift up; the reverse excludes the newly inserted selected source. On cut, surviving indexes below the cut stay and indexes above shift down; a removed non-selected witness is impossible. Reverse cut maps a surviving witness back to the original list. The wrapper composes these lemmas with the actual `apply_resolved_unique` results, preserves prior source-binding/uniqueness and exact event identity, and adds no runtime scanning or codegen overhead (byte-identical proved ELF).

Actual Linux x86-64 Preview 4 whole-program no-cache proof: 5 steps, 64.988 s wall, peak sampled group RSS 915488 KiB, proved ELF exit 42. Native oracle: 4 tests pass, 47,989 rectangle lists, 140,812 dispatches, 418,460 explicit non-selected-ID membership equivalence checks (including an absent source probe and rejected transitions). Existing 64 equal-y wrong-identity and eight duplicate-start/release/reinsert controls are retained. The full sorted prefix membership invariant and global overlap completeness remain open; this package is not a proof of the entire sweep, polynomial solver, Windows, or GPU execution.

Run with the official Preview 4 kit:
```sh
python3 package-qualify.py /path/to/rattle-x86_64-linux
python3 package-controls.py /path/to/rattle-x86_64-linux test native-oracle
python3 generate-controls.py
python3 package-controls.py /path/to/rattle-x86_64-linux prove wrong-retired-id-preserved
python3 package-controls.py /path/to/rattle-x86_64-linux prove wrong-inserted-id-preexists
# Native controls must fail their concrete selected-ID membership assertions.
python3 package-controls.py /path/to/rattle-x86_64-linux test native-wrong-retired-id-preserved
python3 package-controls.py /path/to/rattle-x86_64-linux test native-wrong-inserted-id-preexists
```
The negative contracts deliberately remove the non-selected restriction from the forward or backward direction, and the native counterexamples demonstrate why that restriction is necessary. See exact qualification receipt for hashes and run verdicts. No new hardware, paid CI or runtime changes.
