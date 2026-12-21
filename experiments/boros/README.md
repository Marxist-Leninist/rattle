# Boros compatibility experiment

[Boros](https://github.com/RattleSolana/boros) is a separate Apache-2.0 Rattle CPU ML project. This directory is an optional test harness, not a compiler dependency. No Boros code is vendored. It is not enabled in CI or production.

The harness builds the pinned Boros revision `09a130a8bb7bd44781cc690d7bc270a6489f7969` from a separately supplied Git checkout. It requires x86-64 Linux with AVX2, Git, Python 3 and a bootstrapped Rattle compiler. The harness makes no network requests and uses a temporary directory. `check.sh` builds in the stock lane, whose programs need AVX2. A processor without it, such as the Ivy Bridge i5-3330, is served by the separate legacy lane in [PROOF-AND-I5.md](PROOF-AND-I5.md).

From the Rattle repository root:

```sh
git clone https://github.com/RattleSolana/boros.git ../boros
RATTLE_COMPILER="$PWD/rattle/build/rattle" \
  bash experiments/boros/check.sh ../boros
```

## What this checks

- Boros reference cases and the actual native workflow/product examples.
- A separate synthetic fixture: 2,184 bit-exact FP64 matmul outputs, byte-identical checkpoint after continuous seven steps versus save/reload after three and resume for four, and rejection of a truncated checkpoint.
- The fork's seven standard library source trees at `404a5a6a12eecf85fe6b880a5b654a6a0c5ca119` matched the library sources used in testing. The tested Rattle compiler SHA-256 was `31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a`, not Boros's release-pinned compiler digest.

These are baseline `--unproved` builds. They do not reproduce the separately documented Boros proof-enabled release, certify the fork's compiler build, or establish performance. The included upstream benchmark manifest validator reported a source-list mismatch on this revision, so its historical timings are not treated as results for this pin.

Use this as a small CPU correctness reference for linear operators and checkpoint/resume experiments. Keep it out of live training until the proof lane is independently reproduced with the exact Boros compiler and the target workload is benchmarked.
