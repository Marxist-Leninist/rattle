# Fresh automatic recalibration: actual opt-in recovery test

This follow-up supersedes the parent planner README's historical statement that the fresh calibration path had not yet been rerun. **The exact published planner and calibration implementation have now been exercised end-to-end on the same isolated Linux x86-64 synthetic BF16 target.** No source changes or new compiler builds were needed. The existing measured Rattle sign-pair DSO and Rattle planner DSO were checked against their exact qualified SHA-256 digests. No model/trainer, paid compute, production service or device setting was modified.

1. Normal selection against an intentionally stale, resealed profile returned rc2, `stale profile: calibration required`. It created no new calibration directory or profile.
2. The same stale profile was passed once with explicit `--authorize-calibration`, a fresh exclusive calibration directory and profile, a 512 MiB scratch cap, and optional hybrid measurement. The implementation captured hardware identity before/after calibration, created a new profile with origin `locally-observed-calibration`, verified DSO and calibrated script/executable hashes, and selected from the newly measured candidates via the actual Rattle argmin.
3. With that fresh profile, the same authorized selection was repeated, supplying different fresh paths. It returned the same choice and created neither path. No duplicate calibration was triggered. Prior stale and valid profiles were preserved.
4. Independent audit recalculated expected BF16 bytes from the actual deterministic input with a separate direct byte formula, checked all 27 fresh exact run receipts, independently rehashed one chosen candidate output and one hybrid output, reconstructed medians/maximum observed peak and paired eligibility from raw results, and matched the actual native selection. No raw profile identity, dataset bytes or executable binaries are included here.

The fresh calibration used 507,548,254 bytes of scratch including raw generated artifacts, below the explicit 536,870,912-byte cap. The input is 4,194,304 packed bytes; output is 16,777,216 BF16 bytes. All runs were exact: baseline 9, rotated synchronous sweep 12, same-payload overlap 6. Exact generated output SHA-256 `4a4adf3b7df58801a6f34ec14991e0b32d612e7ae139d1ec3ed37d4ef8560b20`. The scripts use aligned O_DIRECT and fsync; counts reflect Linux per-process accounting, not physical device NAND or controller traffic. The prior C I/O wrapper/FFI scope remains unproved, and this is not a global-optimality theorem.

## Fresh measured selection

Budget 12 MiB, reserve 3 MiB. The planner checks both calibrated maximum observed VmHWM and payload against budget minus reserve, then chooses the fastest verified candidate; no guessed times.

| Candidate | Payload bytes | Max observed VmHWM bytes | Median wall (ms) | Eligible |
|---|---:|---:|---:|---|
|64 KiB synchronous|327680|2224128|354.107|yes|
|256 KiB synchronous|1310720|3203072|216.409|yes|
|1 MiB synchronous|5242880|7139328|196.188|yes (chosen)|
|4 MiB full|20971520|22867968|94.349|no|
|2×128 KiB overlap|1310720|3485696|217.914|yes|

The earlier separate timed profile had chosen 256 KiB at this budget; this fresh same-host calibration instead chose 1 MiB using changed observations. The two-worker hybrid won **3/3 paired comparisons** against its matched same-payload single-worker control (paired differences −2.815, −33.940, −67.980 ms; paired median −33.940 ms). It therefore passes the predeclared paired qualification (≥2/3 wins and ≥3% improvement). Its fresh median is still slower than the selected 1 MiB synchronous candidate. This illustrates why admissibility and measured speed selection are separate. No claim that these small three-repeat rankings will always persist.

## Evidence and reproduction

Raw aggregate `baseline.json`, `sweep.json`, `pipeline.json` are exact original result receipts. `AUDIT.json` contains source/result/profile hashes and independent candidate reconstruction/selection evidence; the actual private local profile is intentionally omitted. `audit_recalibration.py` consumes a local generated run directory with original names and profile files and does not launch calibration. The exact original planner source is in the parent directory; for a fresh target use its verified scripts from the preceding physical/overlap directories, trusted exact executable/DSO hashes and the opt-in workflow in the parent README. Provide a newly authorized scratch directory and cap. Without explicit calibration authorization, stale/unknown profiles must fail closed. Do not reuse public aggregate measurements as if they were a calibration of another actual target.

The original helper theorem/MIR, three rejected false mathematical controls, native DSO verification, and local profile integrity controls remain intact. This follow-up verifies one actual closed-loop recalibration and one no-duplicate reuse; it does not claim unconstrained adaptive code rewriting, permanent hardware identity, a guaranteed future RSS ceiling or universally best speed. Existing Apache-2.0 terms and attribution preserved.
