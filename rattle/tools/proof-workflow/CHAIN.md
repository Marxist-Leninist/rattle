# Single-source dependent crate checking

This experimental companion to `rattle_proof.py` uses the same embedded proof
format, but checks a small ordered chain of 2–8 crates using the actual Rattle
compiler. Each library exposes a checked interface and contracts, then its
theorem and MIR typing are checked. The final application is checked against
the pinned interfaces and contracts of every earlier crate. This is an ordered
chain, not arbitrary Bazel dependency resolution.

Use the original trusted local toolchain profile documented in README.md. Review
and pin the core contracts' companion files as well:

```sh
python3 rattle_chain.py pin-core-sidecars local-profile.json > local-core-sidecars.json
python3 rattle_chain.py check chain.example.json --profile local-profile.json \
  --core-sidecar-pins local-core-sidecars.json --out chain-artifacts
python3 rattle_chain.py verify-receipt chain-artifacts
RATTLE_CHAIN_TEST_RECEIPT="$PWD/chain-artifacts" python3 -B test_chain.py
```

The two example crates place their code, contracts and AnTT proof in each .rt
file. The runner takes immutable-by-convention input copies, checks exact
toolchain and sidecar hashes before and after, binds generated interfaces,
contracts, sidecars, theorems and typing receipts, and checks earlier artifact
hashes before and after each compiler step. Keep the private output directory
isolated from untrusted writers; hash checks are not an OS sandbox. Failed
checks do not write CHAIN-CHECKED.json. Receipt verification checks the stored
bytes, not theorem validity or authenticity; rerun the native checker with
trusted inputs to independently verify a proof.

Actual qualification used the existing compiler: both crates' theorem and MIR
typing succeeded; the dependency interface/contracts succeeded. The real compiler
rejected the deliberately false dependency body, a missing dependency contract,
and incomplete theorem collections at the actual verdict step. Receipt controls
also rejected tampered and missing dependency artifacts and changed source
snapshots. No binary was generated, no unproved build was used, and no complete
core theorem was available. A checked chain is deliberately not called a
verified executable. The upstream Bazel verdict still requires every applicable
dependency theorem, and the compiler must accept and link them before a native
executable can be called verified.

This prototype does not change the compiler grammar, Bazel rules, standard library
or native verdict implementation. It is an authoring workflow over the real
compiler, not a replacement verifier. A native integrated verdict remains open.
