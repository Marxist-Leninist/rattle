# Active source ID uniqueness and transition membership

A narrow continuation of the prior `active-source-binding` proof. Given source-bound positive separated active y-intervals, the source ID in each active slot is unique; two slots holding the same source would force an interval's upper bound to be no greater than its lower bound.

`apply_resolved_unique` composes the previously proved `apply_resolved_bound` with four contracts: pairwise distinct returned IDs at distinct positions; the selected source was absent before any successful start; it is present at the insertion position afterward; and the source is absent after a successful end. The existing exact event identity, coordinates, flags, splice, rejection preservation and binding contracts are retained. All three runtime vectors and actual dispatch body remain unchanged, and the proved executable has the same hash as the previous source-binding package. The new proof obligations concern the source-bound results, not a second runtime scan.

Actual Preview 4 Linux x86-64 whole-program no-cache proof: five steps; 26.401 s wall, 917176 KiB peak sampled process-group RSS; proved ELF exited 42. Native oracle: four tests passed, 47,989 small rectangle lists and 140,812 selected dispatches, plus 64 equal-y identity checks and eight duplicate-start refusal/release/reinsert sequences. Native uniqueness is checked directly for each accepted transition alongside the independent active-set reconstruction and pairwise overlap oracle. Two false contract controls rejected by the checker and independently contradicted by actually failing native assertions. Exact receipts and source/artifact hashes are in `qualification.json`.

Run from this folder with official Preview 4 kit:
```sh
python3 package-qualify.py /path/to/rattle-x86_64-linux
python3 package-controls.py /path/to/rattle-x86_64-linux test native-oracle
python3 generate-controls.py
python3 package-controls.py /path/to/rattle-x86_64-linux prove wrong-self-unique
python3 package-controls.py /path/to/rattle-x86_64-linux prove wrong-start-absent
# These two native counterexample tests must fail at the specified assertion; their
# runner reports nonzero because it expects success for operation 'test'.
python3 package-controls.py /path/to/rattle-x86_64-linux test native-wrong-self-unique
python3 package-controls.py /path/to/rattle-x86_64-linux test native-wrong-start-absent
```
The control generator reproduced the exact tested source files byte-for-byte. No new runtime overhead from the proof wrapper. This is not yet a proof that the whole sorted event prefix contains exactly the active IDs, nor a proof of full overlap detection, the polynomial solver, Windows or GPU execution. Checker, logic, proof-kit and runtime boundaries remain those of Preview 4.
