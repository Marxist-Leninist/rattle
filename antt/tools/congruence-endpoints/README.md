# Congruence endpoint replay

Follow-up to [upstream issue #1802](https://github.com/anthropics/rattle/issues/1802).
The guidance in `skills/antt/SKILL.md` now distinguishes an inferred endpoint from a known arithmetic equality. This is a documentation and regression-example change, not a change to elaboration or proof acceptance.

For native list `drop` and `take`, AnTT may not infer the implicit endpoints of `ap` even when the surrounding equality is known. State the intermediate equality with a type, then apply congruence, or provide both explicit endpoints. A generic variable or constructor application can still infer endpoints.

Run with a locally reviewed AnTT binary and its corresponding library tree:

```sh
python3 antt/tools/congruence-endpoints/check.py /path/to/antt /path/to/antt/lib
```

Ten isolated cases check the exact expected exit status and rejection diagnostics. The two ambiguous baseline forms reject, the six repaired/working forms admit without holes or axioms, and the two false-proof controls reject. Each check uses `--no-cache -j 1`, enables native naturals, and has a 60-second timeout; it does not access the network.

Observed 2026-12-28 on x86-64 Linux with community [v0.1.0-preview.2](https://github.com/rattle-foundation/rattle/releases/tag/v0.1.0-preview.2), AnTT `af85f4ed9041`, bundled library. This is not a rebuild of Anthropic's upstream compiler, nor a full Rattle theorem run. The arithmetic native extension and checker remain in the trust boundary. No workaround asserts an axiom or admits a hole.
