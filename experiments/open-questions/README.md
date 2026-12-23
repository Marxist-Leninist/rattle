# Open Questions Prototypes & Verified Mutants

Runnable prototypes accompanying `docs/open-questions-roadmap.md`. All `.rt` proof checks and negative mutants were verified on the pinned Rattle toolchain:

- `prove_and_build.sh` (Q10): standalone non-Bazel `rattle theorem` + `rattle typing` wrapper.
- `effect_contract_report.py` (Q1+Q2): extracts `#[total]`, `#[never_panics]`, `#[unconfined]`, `#[constant_time]`, `extern "C"`, `requires`, and `ensures` into plain-English + JSON summaries.
- `resource_bounds.rt` (Q3): `PROVED_OK`; `mutant_stack_exceed.rt` -> `RC=1` (rejected); `mutant_heap_exceed.rt` -> `RC=1` (rejected).
- `ffi_contract_boundary.rt` (Q5): `PROVED_OK`; `mutant_ffi_unbounded.rt` -> `RC=1` (rejected).
- `ct_static_audit.py` (Q4 static proxy only — **not** a microarchitectural CT proof): `ct_good.rt` -> `RC=0`, `ct_bad_branch.rt` -> `RC=1`, `ct_bad_lookup.rt` -> `RC=1`.
