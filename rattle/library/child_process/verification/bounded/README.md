# Opt-in bounded retry integration

This profile generates a separate private child-process crate from exact pinned
production inputs. It uses the unchanged checked `retry.rt` helper in the
actual `Child::observe` and `Child::signal` implementations. The production
`linux.c` and `src/lib.rt` remain unchanged.

The generated build retains `--unproved`. This is a tested integration of the
retry helper, not a new whole-native verdict or a termination proof for libc,
Linux, a blocking wait, or the complete monitor.
Existing native-C and adapter proof receipts for the production executable do
not automatically apply to this changed C source or its newly linked bytes.

## Resulting behavior

Each observation starts with a budget of 63 additional attempts. The first
`rt_child_wait` call is followed by another call only when the unchanged
`retry::retry` helper consumes one budget unit and the result is EINTR (`-4`)
or the private nonterminal sentinel (`-4096`). There are at most 64 calls per
observation. After exhaustion, EINTR remains errno 4; the nonterminal sentinel
becomes EAGAIN, errno 11, before the normal lifecycle decoder is called.

The C wait operation now performs one `waitpid` call. A nonterminal status
returns the private sentinel instead of looping inside C. The sentinel lies
outside the ordinary Linux errno range and is consumed by this profile only.

Each signal operation retains its initial `try_wait` check and then permits
at most 64 `rt_child_stop` attempts, retrying positive EINTR only. C pidfd-open,
waitid, and signal-send stages each make one attempt when reached. The Rattle
retry budget handles interrupted stop operations, including interrupted
pidfd acquisition. A successfully acquired descriptor remains owned across
subsequent attempts.

The limits are **per operation**, not a lifetime or wall-clock limit. A signal
operation can first use up to 64 observation attempts and then up to 64 stop
attempts. A later public call or destructor observation has a new budget.
An individual blocking host call can still block indefinitely. No new timeout
claim is made.

Spawn is never replayed. Descriptor release is never retried, including after
an interrupted `close`. Existing ECHILD ownership-loss and cached-completion
behavior remain in the generated source; tests check one spawn and one actual
positive-descriptor close for each scenario. The existing no-op release of a
negative descriptor is not counted as another close.

## Run the opt-in profile

After integration under `verification/bounded/`, run:

```sh
python3 verification/bounded/run.py \
  --base /path/to/child_process \
  --retry /path/to/child_process/verification/retry/src/retry.rt \
  --compiler /path/to/rattle/compiler \
  --library /path/to/rattle/library \
  --output /path/to/new-private-bounded-run
```

The output directory must be fresh. The pinned compiler SHA-256 is
`31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a`.
The exact retry-helper SHA-256 is
`c9fef1e75cf781b9ceca935dbca6617ecda4d1c14b9d525a3dc019df1829509d`.

`generate.py` refuses a different `linux.c`, `src/lib.rt`, lifecycle helper,
ABI header or build script. It copies those inputs into the new directory,
changes only the three internal C retry routines and the two Rattle retry
consumers, adds the exact retry module, and records generated hashes. Its
inputs are checked again afterward. A future production change requires
reviewing and updating the pins, rather than silently applying replacements.

`run.py` fingerprints the complete supplied `.rt` library source set, generates
the private profile, builds the real executable with the original build
script, runs the tests, then checks compiler, script and library inputs again.
It requires 512 MiB free scratch and applies subprocess timeouts. It records
hashes of the generated inputs, actual linked executables, scripts and logs.
It does not install or publish anything.

The library directory must have resolved third-party source targets. The first
provided small standard-library archive contained dangling symlinks and the
initial build failed at `alloc/src/alloc.rt`; that failed attempt is retained.
The successful run used the dereferenced archive with SHA-256
`2db970edf5bb3f8fc042cbd8e1525ae2f5073ae6344103762ac9e1b0c91f90a4`
and the existing pinned local core sources.

## Actual checks

The final fresh reproduction run passed:

1. **Actual generated Rattle consumers with deterministic host responses:**
   nine scenarios cover 64 EINTR results, 64 nonterminal results, a mixed
   retry stream, success on attempt 64 after EINTR or nonterminal responses,
   stop exhaustion, stop success on attempt 64, and persistent wait/stop
   ECHILD. Counts enforce the 64-call boundary, no spawn replay, and one close.
2. **Actual generated C one-attempt routines:** twelve cases cover wait errors,
   nonterminal and terminal status, pidfd-open EINTR, waitid EINTR,
   signal-send EINTR, ECHILD, ESRCH and non-retried close.
3. **Real `/bin/true`:** the generated crate executes, waits and observes a
   successful real child process.

This is one evidence-strength ranking, strongest first. The deterministic
host tests exercise compiled Rattle control flow but substitute the external
host functions. The C tests exercise the generated C bodies with selected
system-call stubs. The real child check is a smoke test, not exhaustive kernel
verification. Neither layer alone proves the combined foreign-interface
semantics under every possible host behavior.

The public summary contains relative artifact names and hashes. Full build
and test receipts contain local operational paths and should remain private.
