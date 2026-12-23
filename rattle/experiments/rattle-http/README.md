# rattle-http (optional research integration)

[OMNET Systems' rattle-http](https://github.com/omnet-systems/rattle-http) is pinned as an opt-in git submodule at `6c23467c26f3a3f2fb08fbca547ec0ecce0e388e` (upgraded from `baa3b0deab`). The dependency retains its upstream MIT license and copyright. Neither the default Rattle build nor any deployment fetches, builds, or runs it.

It is useful as a substantial pure-Rattle Rust-dialect example with zero C/FFI dependencies, edge-triggered per-core Linux `epoll` event loops (`Engine::Events` via `std::os::fd::AsRawFd` + `std::os::linux::epoll_*`), a `#[never_panics]` HTTP/1.1 parser/JSON writer, and a standalone non-Bazel proof driver (`scripts/prove`). Treat it as a trusted development example, not an internet-facing service: upstream binds `127.0.0.1` only, has no TLS, and has not been security audited.

## Smoke & test verification on x86-64 Linux

From the monorepo root, using an existing compatible, bootstrapped Rattle compiler:

```sh
git submodule update --init -- rattle/experiments/rattle-http/upstream
git -C rattle/experiments/rattle-http/upstream rev-parse HEAD
export RATTLE_ROOT="$PWD/rattle"
export RATTLE_COMPILER=/absolute/path/to/rattle-compiler
bash rattle/experiments/rattle-http/upstream/scripts/build
python3 rattle/experiments/rattle-http/upstream/tests/test_server.py
python3 rattle/experiments/rattle-http/smoke_loopback.py
```

The smoke runner starts a disposable notes server on an ephemeral loopback port, exercises health, HEAD, and an isolated note lifecycle with a test-only credential, then terminates it. It does not connect to a running service. Inspect upstream build scripts in a sandbox before using new revisions.

## Evidence and limits

- Pinned upstream `rattle-http` commit: `6c23467c26f3a3f2fb08fbca547ec0ecce0e388e` (adds `Engine::Events` edge-triggered `epoll` loops on top of `baa3b0deab`).
- Verified on `geth` (2026-12-23) with pinned Rattle compiler SHA-256 `31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a`:
  - **49/49 Rattle unit tests passed** (including `events_serve_then_shut_down`, `events_bound_connections_and_time`, `events_wait_for_slow_readers`, and `survives_mutated_input`).
  - **19/19 upstream socket tests passed** (`tests/test_server.py`, including smuggling refusal, arbitrary TCP split parity, slow clients, garbage fuzzing, and concurrent/idle connections).
  - **7/7 loopback smoke checks passed** (`smoke_loopback.py`).
  - Built optimized binary (`-O3 --whole-program --profile`, `--unproved`): `build/server` (604,432 bytes, SHA-256 `9c305ffdb63b122fdcacd66bf8fb65f8fc23b76077114e6450e524f29c38886a`).
- [Upstream documents the separate proof verdict](https://github.com/omnet-systems/rattle-http/tree/6c23467c26f3a3f2fb08fbca547ec0ecce0e388e#proofs) (`scripts/prove`: `logic -> contracts -> theorem -> typing -> verdict` with no axioms). Full `scripts/prove` was not re-run locally on `geth` (2.9 GiB available RAM at verification time); it proves absence of UB and no panics on marked paths under Rattle's model, not full RFC 9112 compliance or security audit.

## Gateway rollout gate (opt-in)

`gateway_readiness.py PORT` talks only to `127.0.0.1`. Set `RATTLE_PARITY_TEST_TOKEN` to a disposable token from a dedicated staging gateway. Its fixture tool, `parity_probe`, must return the request nonce in structured content and emit an SSE progress event before the result. This gate checks OAuth metadata and challenge, MCP initialization and tool listing, and progress/result ordering. It is **not** a browser OAuth round trip, a test of real production credentials, or a latency measurement. A nonzero exit blocks rollout.

Run `python3 test_gateway_readiness.py` for the synthetic healthy fixture and controls that remove OAuth discovery, MCP initialization, or streaming. The pinned rattle-http example does **not** supply these capabilities; in the loopback gateway probe its health route answered 200 but its OAuth discovery and MCP endpoints answered 404. Keep it opt-in and do not route live SG traffic to it.
