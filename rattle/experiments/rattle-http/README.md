# rattle-http (optional research integration)

[OMNET Systems' rattle-http](https://github.com/omnet-systems/rattle-http) is pinned as a submodule at `baa3b0deabeaec67ee591c0b686e5522994a7165`. The dependency retains its upstream MIT license and copyright. Neither the default Rattle build nor any deployment fetches, builds, or runs it.

It is useful as a substantial Rust-dialect example with Linux sockets, a router and a separately reproducible proof pipeline. Treat it as a trusted development example, not an internet-facing service. Upstream restricts it to IPv4 loopback, has no TLS, and notes that the thread-per-connection design worsens tail latency under load.

## Smoke test on x86-64 Linux

From the monorepo root, using an existing compatible, bootstrapped Rattle compiler:

```sh
git submodule update --init -- rattle/experiments/rattle-http/upstream
git -C rattle/experiments/rattle-http/upstream rev-parse HEAD
export RATTLE_ROOT="$PWD/rattle"
export RATTLE_COMPILER=/absolute/path/to/rattle-compiler
bash rattle/experiments/rattle-http/upstream/scripts/build --no-tests
python3 rattle/experiments/rattle-http/smoke_loopback.py
```

The smoke runner starts a disposable notes server on an ephemeral loopback port, exercises health, HEAD, and an isolated note lifecycle with a test-only credential, then terminates it. It does not connect to a running service. Inspect upstream build scripts in a sandbox before using new revisions.

## Evidence and limits

- Monorepo source `404a5a6a12eecf85fe6b880a5b654a6a0c5ca119`, pinned HTTP source above.
- Pinned compatible compiler SHA-256: `f33002fbf311d44a0c1d4df229dbcbed5bdb06e401a992fb12f615fdc35747e0`.
- Actual optimized iteration build (upstream `scripts/build --no-tests`, **unproved**): SHA-256 `25fd74fd330b3d70a0903e360435feb07efe0697e43b90944592fc6753c44a3e`. **7/7 loopback checks passed.**
- [Upstream documents the separate proof verdict](https://github.com/omnet-systems/rattle-http/tree/baa3b0deabeaec67ee591c0b686e5522994a7165#proofs) for absence of undefined behavior and no panics along specified request paths under Rattle’s model. We did not re-run the verdict or the benchmark. It is not a proof of HTTP specification compliance, service availability, or all security properties.
