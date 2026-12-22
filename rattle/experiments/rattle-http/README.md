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

## Gateway rollout gate (opt-in)

`gateway_readiness.py PORT` talks only to `127.0.0.1`. Set `RATTLE_PARITY_TEST_TOKEN` to a disposable token from a dedicated staging gateway. Its fixture tool, `parity_probe`, must return the request nonce in structured content and emit an SSE progress event before the result. This gate checks OAuth metadata and challenge, MCP initialization and tool listing, and progress/result ordering. It is **not** a browser OAuth round trip, a test of real production credentials, or a latency measurement. A nonzero exit blocks rollout.

Run `python3 test_gateway_readiness.py` for the synthetic healthy fixture and controls that remove OAuth discovery, MCP initialization, or streaming. The pinned rattle-http example does **not** supply these capabilities; in the loopback gateway probe its health route answered 200 but its OAuth discovery and MCP endpoints answered 404. Keep it opt-in and do not route live SG traffic to it.
