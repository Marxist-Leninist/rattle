# Hardware-aware measured candidate selector (experimental)

This extension builds on the verified space/I/O model and real direct I/O phase measurements in the preceding branches. The design chooses from a bounded, target-calibrated list; it does not invent performance estimates, modify its own executable, make live production changes or claim global optimality.

## Checked Rattle core policy

The actual standalone theorem, MIR typing and native verdict passed (native exit 42); all three deliberately false mathematics controls failed at their named goals. `main.rt` contains the verified functions. `policy.rt` is its exact helper prefix, and `export.rt` adds scalar C-compatible wrappers (invalid 0/1 flags refuse). The actual Rattle compiler built the shared object O3/no-fallback with explicit unproved link. The theorem is about these helper contracts, **not** the full shared object, Python orchestration, compiler, OS, hardware, or future measured peak.

* `eligible`: validates known profile and positive time/payload/measured peak, uses checked budget-reserve subtraction and verifies both payload+reserve and measured peak+reserve fit. Refuses overflow/under-budget scenarios.
* `layout_ok`: requires a positive block and alignment, exact input divisibility and alignment (output-stride is handled by the host profile).
* `payload_checked`: computes input+output staging bytes for bounded block ≤2^32−1, integer output stride 1..8; invalid shapes refuse without multiplying.
* `pick4`: exact minimum supplied measured time over up to four eligible candidates. Ties choose lower payload, then earlier candidate index. Returns zero if no candidate. Host supports up to five candidates by reducing a four-way winner against the fifth, and independently checks native results using integer comparison. The host fold itself is not a separate formal proof.
* `classify`: exact arithmetic for **nonoverlapping sequential measured wall durations**. Refuses invalid sums, zero wall or explicit overlap flag; chooses storage, kernel or separately measured data movement when that phase is at least half the wall interval, otherwise mixed/other. Exactly-half ties favor storage, then kernel, then movement. Unseparated memory movement inside a kernel is part of the kernel interval, not claimed pure compute. The helper does not prove physical causation or infer unmeasured phase costs.

## Native and local hardware/profile test

Actual Rattle compiler-produced DSO SHA-256 38e6cabdf0393bfc7973242b7c9fe867ab996b4553f0f171f5ae5ed3e3220883. The native ABI and Python checks were exercised: 20,736 exhaustive four-candidate comparisons, 4,096 extreme-u64 eligibility cases, 6 layout and 8 payload checks, 12 actual sequential phase samples (all measured storage-majority), six overlap inputs intentionally refused by the sequential classifier, and four bad/stale/changed profiles refused. The three proof mutants separately reject wrong peak budget, wrong ranking tie, and wrong phase classifier. Source/build/receipt hashes in MEASURED.json and NATIVE-RECEIPT.json.

The actual same-host timed BF16 calibration receipt (4 MiB packed→16 MiB output) was bound to a local profile. This binding reuses the already observed same-machine run; it does **not** retrospectively prove that a hardware fingerprint was captured during that earlier run. Current actual selections with 3 MiB safety reserve below:

| User budget | Selected candidate |
|---|---|
|4 MiB|refuse (none fit measured peak plus reserve)|
|6 MiB|64 KiB synchronous|
|7 MiB|256 KiB synchronous|
|12 MiB|256 KiB synchronous|
|30 MiB|4 MiB full|

The 256 KiB block exceeds 1 MiB performance in the timed calibration wave (201.674 vs232.787 ms), although the earlier separate sweep ranked 1 MiB slightly faster. The selector uses the supplied checked profile's measured results, not a fixed preference. It uses the maximum observed VmHWM among each candidate's 3 samples, not just median, and caps budget by present Linux MemAvailable. This is conservative empirical admission plus verified payload arithmetic, **not a mathematical upper bound on future actual physical RSS**.

The measured two-worker overlap had 1/3 paired wins, paired median +1.834 ms (slower) at matched payload; it remains excluded. Future hybrid inclusion requires independently exact output and comparable fixture, at least 2/3 paired wins and ≥3% median paired improvement. If admitted, its own measured peak, payload and timing are considered; stable ordering keeps known-good synchronous choices when tied. The policy is not a universal speed claim. The two host paths (calibration and selection) operate only on synthetic or explicitly supplied trusted local receipts.

## Closed-loop calibration workflow

`host_profile.py` validates a target-specific identity: architecture/kernel/CPU details, CPU affinity, actual target device/mount/filesystem/options/blocks, measured direct alignment, dtype/shape/stride and exact sign DSO digest. The profile carries exact source-receipt digests and integrity SHA-256. Its identity and data are local/private, never included here; the integrity digest is not a cryptographic authentication mechanism for an untrusted profile. Only trusted local calibration data and executable source should be supplied. Changed hardware, altered candidate/receipt, material load drift (more than max(3 load units, 50% of bound load)), or past one-hour TTL refuse and require a new bounded calibration. Each calibration checks before/after identity, fixture/hash parity, three actual repeated observations per candidate, conservative peak and measured median times. It verifies the exact qualified benchmark scripts and executable/DSO hashes instead of running arbitrary external paths. A different compiler rebuild with changed executable hash must be requalified explicitly. Unknown dtype/shape/architecture is not silently extrapolated.

The opt-in `calibrate` command runs the preceding trusted physical-I/O fixture scripts in a new work directory on the specified device. It requires explicit scratch allowance (400 MiB without hybrid, 512 MiB with hybrid), ≥2 GiB free filesystem space and ≥8 GiB available RAM. The `choose` command normally performs **only selection**. With explicit authorization and new work/profile paths it may invoke that bounded calibration if the old profile fails, keeping the previous profile unchanged. It never changes live models, system settings, or starts paid compute. In this package the fresh calibration command is an implemented path but was **not rerun** after the earlier real measurement because the existing experiment's scratch cap was almost fully used; actual local receipt binding and selection, profile refusals and native arithmetic were exercised. Re-run the fixture on a new actual target before selecting there.

## Reproduction

Use the same checked toolchain pins described in MEASURED.json and a compatible Rattle checkout. `./prove.sh` consumes absolute RATTLE, LOGIC_ROOT, CALL_TABLE, LOGIC_HASHES and CHECKED_LOGIC paths; `./build.sh` consumes RATTLE and compatible CORE artifacts. Portable scripts express the actual proof/build commands and have been syntax checked; guarded original runs generated the receipts. Source only; the dependency compiler, binaries and proof caches are not redistributed. Build the preceding physical-io and overlap benchmark wrappers using their existing scripts from the parent folders. Use a local trusted sign DSO as documented in those folders.

Bind a recent local observed receipt from the same device (not a downloaded receipt from another device), select and run native verification (paths are placeholders):
```sh
python3 host_profile.py --target /absolute/test-device --sign-dso /absolute/trusted/librattle_pair.so bind-local --sweep /absolute/local/breakdown/RESULT.json --pipeline /absolute/local/pipeline/RESULT.json --profile local.profile.json
python3 host_profile.py --target /absolute/test-device --sign-dso /absolute/trusted/librattle_pair.so choose --sweep /absolute/local/breakdown/RESULT.json --pipeline /absolute/local/pipeline/RESULT.json --profile local.profile.json --planner-dso planner.so --planner-sha256 38e6cabdf0393bfc7973242b7c9fe867ab996b4553f0f171f5ae5ed3e3220883 --budget-bytes 12582912 --reserve-bytes 3145728
python3 verify_native.py /absolute/test-device /absolute/trusted/librattle_pair.so /absolute/local/breakdown/RESULT.json /absolute/local/pipeline/RESULT.json local.profile.json
```
Native verification's specific expected choices are for the exact recorded timed calibration; another target may legitimately calibrate differently. For opt-in calibration use `host_profile.py ... calibrate --physical-dir /absolute/trusted/physical-io --new-work /absolute/test-device/fresh-work --new-profile fresh.profile.json --scratch-cap-bytes 536870912 --calibrate-hybrid` with actual explicit scratch authorization. No automatic deletion or global cache flush. Existing Apache-2.0 licensing and attribution preserved.
