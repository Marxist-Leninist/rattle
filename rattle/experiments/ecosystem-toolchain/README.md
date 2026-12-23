# Offline packages and incremental adoption (experimental)

Addresses two upstream open questions without changing the compiler, Bazel,
ABI or default build. Reviewed against fork commit
[cdd74814189c2b24d1c4ccb28800c5e6cca530b6](https://github.com/Marxist-Leninist/rattle/tree/cdd74814189c2b24d1c4ccb28800c5e6cca530b6).
**Research-only; no whole-executable theorem.** This builder requires an
explicit --unproved flag. A hash, native test or foreign-language wrapper
does not establish a proof. The upstream [threat model](../../docs/THREAT_MODEL.md)
and warnings still apply.

## Ratpack: offline package manager

Python 3.11+, Linux x86-64, and an existing Rattle compiler for actual builds.
No Python dependencies, network access, external publication or extra Bazel
dependency. Registry directories are NAME/VERSION/package.json, plus
explicitly named source/specification/proof files. The resolver admits one
exact version per crate name, matching the existing compiler crate graph. It
rejects cycles, version conflicts, malformed paths, invalid library
classification, duplicate JSON keys and excessive graph sizes.

An example package.json:

    {
      "schema": 1,
      "name": "worker",
      "version": "0.1.0",
      "root": "src/main.rt",
      "dependencies": {"core": "0.0.0-cdd7481", "std": "0.0.0-cdd7481"},
      "library": false,
      "files": ["src/main.rt"]
    }

A canonical JSON lock binds the exact compiler, mode, target, manifest
SHA-256 and every listed file's SHA-256. This is tamper detection relative to
a trusted lock, not provenance or signatures. Extra source files are not
staged; changing a listed input fails closed. The vendor command imports all
regular files under src/, specs/ and proofs/, restricted to safe portable names.
An existing package version cannot be silently replaced.

### Real Rattle demo: package the existing cat worker

Set RATTLE_TREE to the pinned checkout and RATTLE to its existing compiler.
Use a fresh local registry. The graph follows the actual
[child-process build](../../library/child_process/build.sh) and
[CLI](../../compiler/cli/src/arguments.rt). The original
[cat source](../../tests/programs/cat/src/main.rt) already has IO contracts
for copying, errors and exits. No fabricated contract syntax or Rust ABI.

    V=0.0.0-cdd7481
    REG="$PWD/local-registry"
    vendor() {
      name="$1"; shift
      python3 ratpack.py vendor --registry "$REG" --name "$name" --version "$V" \
        --source "$RATTLE_TREE/rattle/library/$name" --root src/lib.rt "$@"
    }
    vendor core
    vendor os --dep core="$V"
    vendor access --dep core="$V" --dep os="$V"
    vendor global --dep core="$V"
    vendor alloc --dep core="$V" --dep global="$V"
    vendor heap --dep core="$V" --dep access="$V" --dep os="$V"
    vendor std --dep core="$V" --dep access="$V" --dep alloc="$V" \
      --dep global="$V" --dep heap="$V" --dep os="$V"
    python3 ratpack.py vendor --registry "$REG" --name worker --version "$V" \
      --source "$RATTLE_TREE/rattle/tests/programs/cat" --root src/main.rt \
      --dep core="$V" --dep std="$V"
    common=(--registry "$REG" --name worker --version "$V" --compiler "$RATTLE")
    python3 ratpack.py lock "${common[@]}" > ratpack.lock
    python3 ratpack.py check "${common[@]}" --lock ratpack.lock
    python3 ratpack.py plan "${common[@]}" --lock ratpack.lock
    python3 ratpack.py build "${common[@]}" --lock ratpack.lock \
      --unproved --output "$PWD/cat-worker"
    printf 'hello\n' | ./cat-worker

Do not regenerate the lock automatically after mismatch: review the change.
Build snapshots the locked bytes and compiler into a fresh staging directory,
uses argument lists (no shell), requires a successful compiler exit and a
regular executable, and publishes the output without overwriting an existing
one. Its receipt binds compiler, lock and output hashes. This is for trusted
local inputs; it is not a sandbox or protection against a hostile concurrent
filesystem actor. The native-build recipe is a qualification command, not
a claimed completed test: no Rattle compiler or writable temporary storage
was available here. The established proof path remains separate:

    cd "$RATTLE_TREE/rattle"
    echo hello | bazel run //tests/programs/cat

A passing Bazel theorem for that program does not prove that ratpack's
unproved output is the same verified executable.

## Incremental adoption from Rust, JS, JVM and .NET

Keep the existing Cargo graph as host. Extract one bounded worker; port
ordinary Rust files as .rs under Rattle's
[Rust dialect](../../tests/dialect/README.md) and rename selected modules
to .rt when adding contracts. Do not assume Cargo feature/edition support
or ABI compatibility.

The initial interop boundary is a separate process, not in-process FFI:
accept <=4096 bytes via stdin, close stdin, collect <=4096 bytes each of
stdout/stderr, require exit zero and reject on an elapsed deadline. The
Linux-only bridge.py uses non-blocking multiplexing to enforce these capture
bounds and kills the process group on failure. It targets trusted workers,
not arbitrary code; no sandbox, hard real-time guarantee or protection
against detached descendants. The cat worker is the byte echo demo. A
real application should specify a versioned bounded protocol with error
states; process launch and serialization overhead must be measured.

    python3 bridge.py "$PWD/cat-worker" < sample.bin > result.bin

Client starters (absolute paths to Python, bridge.py and worker):

* Node 24: node clients/bridge.mjs /usr/bin/python3 "$PWD/bridge.py" "$PWD/cat-worker"
* Rust: rustc clients/bridge.rs -o rust-client
  then ./rust-client /usr/bin/python3 "$PWD/bridge.py" "$PWD/cat-worker"
* Java 11+: java clients/Bridge.java /usr/bin/python3 "$PWD/bridge.py" "$PWD/cat-worker"
* .NET 6+: put clients/Bridge.cs at Program.cs in a new console project;
  dotnet run -- /usr/bin/python3 "$PWD/bridge.py" "$PWD/cat-worker"

Node integration was tested using the actual JS client and Python bridge CLI
controlling /bin/cat, not Rattle. Rust/Java/.NET compiler tests remain open.
Where zero-copy interop becomes justified, introduce stable fixed-width C ABI
types, layout/ownership/lifetime/exception contracts and precise target
assumptions. Only a machine-checked refinement proof closes the foreign
code theorem. No ordinary host shim or test achieves that.

## Reproduce regression tests

    PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v test_ratpack.ResolverTests test_bridge.BridgeTests
    python3 -m unittest -v test_ratpack.DiskTests

The first suite ran 15 resolver/CLI checks and 8 actual process-boundary
checks. CLI lock/check/plan/build dispatch is tested with an injected final
builder. The second suite performs local vendor/staging/launch/publication
using a compiler double, and symlink rejection; it needs writable storage
and was not executed here. Separate bridge CLI and Node integration tests
also passed. No Rattle compilation, native proof or performance claim.

## Next qualification steps

1. Run actual compiler and separate Bazel proof demo on a trusted compiler
   host; publish pinned receipts.
2. Build signed registry index metadata, namespace governance, content-addressed
   artifacts, and independently trusted signing keys. Never run arbitrary
   package installation scripts.
3. Import Cargo metadata with explicit editions, features and target mapping;
   reject unsupported build.rs, proc macros and dynamic resolution. Bind
   those settings to the lock.
4. Define a proof receipt carrying source/compiler/target/ABI, theorems,
   typing, remaining assumptions, FFI dependencies and output identity.
   Only admit theorem-composed artifacts when the checker accepts the chain.
