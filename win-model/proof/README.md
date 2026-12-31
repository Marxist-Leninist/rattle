# Checking x86-64 Windows functions

`cargo-rattle prove-windows` checks named machine-code regions of an existing Rattle PE32+ executable. The checker reads the file without launching it. You can run it on Windows or Linux.

**A successful check is local to the listed functions and assumptions.** It establishes no whole-process verdict. It never changes the result of `cargo-rattle prove`, `status`, `build`, or the compiler's Windows target checks. The original compiler still emits Windows programs with `--unproved`.

## Run the example

Use a full checkout. A sparse checkout also needs `win-model/`, `antt/lib/`, `antt/third_party/*/lib/`, `x86-model/x86/antt/` and `x86-model/third_party/*/x86/antt/`. Windows Git may store symlinks as one-line files. The checker resolves only matching module paths under those third-party folders and copies the contents into its own evidence directory. Install Python 3.11 or later and the [AnTT executable](https://github.com/rattle-foundation/rattle/releases/tag/v0.1.0-preview.4). The build below uses Rattle's Windows preview with its optimized standard library. The commands start at the repository root.

```powershell
py -3 -m venv .proof-env
$python = '.\.proof-env\Scripts\python.exe'
& $python -m pip install --only-binary=:all: -r win-model/proof/requirements.txt
$cli = (Resolve-Path stack/cargo-rattle/cargo-rattle).Path
Push-Location win-model/proof/examples/caption
& $python $cli build --release --compiler $env:RATTLE_WINDOWS
Pop-Location
$exe = 'win-model/proof/examples/caption/target/release/caption_core.exe'
& $python $cli prove-windows $exe --antt $env:ANTT_EXE --out proof-evidence
```

Set `RATTLE_WINDOWS` to the compiler package directory and `ANTT_EXE` to the full path of the matching AnTT executable. Omit `--antt` if `antt` is on PATH. The Python script in the checkout finds its sibling verification tools. A standalone copy of the command cannot find them.

To check an existing image on Linux, use the same Python dependencies and run the following from the repository root.

```sh
python3 -m venv .proof-env
.proof-env/bin/python -m pip install --only-binary=:all: -r win-model/proof/requirements.txt
.proof-env/bin/python stack/cargo-rattle/cargo-rattle prove-windows path/to/caption_core.exe --out evidence
```

Use a fresh output directory. A successful run ends by writing `receipt.json` with the full image digest, code locations, assumptions, models, and individual results. It leaves solver queries, the AnTT projects and check logs there too. Without `--out`, the artifacts are temporary. Use `--json` for a machine-readable receipt. A failed run can leave diagnostic files but no successful receipt.

## Which images are covered

- The [example worker](examples/caption/src/main.rt) with hash `74de8d6bc340944568e805fa2f1ac580553f0eccbd93a57d912e997d9941fb5f` has a reviewed address map for all ten scalar audio and caption decisions. It retains separate function entries. The checked PCM filter has 21 input samples. Its proof includes the generated overflow branches. The example also has an array helper and I/O code outside those ten proofs.
- The earlier optimized image with hash `81e26a4d68f0df93e4a33636a5d41b3db99f034066f8b913e88f5acf1a92660e` inlined several operations. It has four local region checks for language and caption decisions, segmentation, voice detection and noise, and the sample filter with power accumulation. The cut points in [captions.py](captions.py) specify where the inputs must already be available. This does not prove the parser supplies those values.
- Different tools, options, filenames or source locations may change the binary. An unrecognized hash requires an explicit reviewed map. No proof follows a different build by name alone.

The Windows call checks for both images cover the five-argument `ReadFile` and `WriteFile` adapters at both 8-byte-aligned stack residues. The ABI checks include the guard decision, adjustment to 16-byte call alignment, the 32-byte shadow space, import-table dispatch, the fifth argument at callee `rsp+40`, preserved registers, the caller's return address and sign extension of the Windows result.

## Other programs

Supply a standalone file of contracted scalar functions and its [entry map](examples/caption/windows.json). The [sample scalar file](examples/caption/contracts.rt) contains the checked prefix of the complete worker.

```sh
.proof-env/bin/python stack/cargo-rattle/cargo-rattle prove-windows worker.exe \
  --source contracts.rt --layout windows.json --out evidence-new
```

The map binds both SHA-256 digests and the target. Give every function exactly one entry, the exclusive end, permitted direct tail-call ranges, and the number of bytes reserved below the incoming stack pointer. Addresses are integer RVAs. Verify the mapping against the linker listing or disassembly. A human must check that these really are the intended functions and that callers meet their preconditions. A map cannot prove that by itself. Set `file_io` to true to additionally require both supported kernel32 adapters. Never transfer an address map by only changing its digests.

Supported contracts use total, pure, acyclic `u64` or `bool` functions, named parameters, immutable local bindings, `if` expressions with both branches, comparisons, unsigned arithmetic, Boolean operators and calls to earlier functions in the file. The checker verifies the negation of each claimed property is unsatisfiable. It also checks domain feasibility, arithmetic safety and equality of machine results with the parsed function bodies, for all inputs in the domain. An unrecognized instruction, unsupported address, unexpected exit, loop, timeout, hole or undecided goal prevents success. The internal Rattle convention passes six scalar arguments in registers, then words above the return address. It differs from the Microsoft ABI at imports.

## Evidence and trust

1. The [WinLoad model](../win-load/README.md) reads the headers and directory pages. AnTT checks its entry point, sections and ordered imports against a second PE reader. The generated image retains the checked instructions. Other contents irrelevant to that parser are projected to zero.
2. The [x86 model](../../x86-model/x86/antt/README.md) independently decodes every distinct instruction byte sequence consumed by the checker in long mode with CMOV and BMI2. This establishes accepted instruction boundaries. It does not prove that the symbolic interpreter agrees with every semantic detail of the processor model.
3. [WinCall](../win-call/README.md) checks the argument relations for the synchronous file calls against WinUser's actual API rows. The adapter check follows the bytes through the import thunk and models a normal Windows return with arbitrary volatile registers and scratch slots. The caller remains responsible for valid, separate buffers, a committed private stack, machine mode, correct import resolution and no interfering writes. The proof does not cover the OS implementation or an exception.
4. [machine.py](machine.py) lifts a restricted scalar instruction set. [scalar.py](scalar.py) parses the source fragment independently. The checker relies on these implementations, the PE and instruction decoders, AnTT with its native natural-number extension, and Z3. It uses exact bit vectors and integer bounds on reciprocal multiplication. Z3 supplies separate decisions. AnTT checks the loader, decoder and ABI lemmas.
5. These checks exclude the rest of the worker, other runtime paths, response quality, the Python application, drivers and audio devices. See the separate [Rattle threat model](../../rattle/docs/THREAT_MODEL.md) for ordinary compiler verdicts.

## Regression tests

```sh
cd win-model/proof
CAPTION_PE=/absolute/path/to/caption_core.exe python -B -m unittest -v test_proof
```

Use the reviewed example image for the byte mutations. Tests change one piece of arithmetic in each function, the stack guard, the fifth argument and the first parameter, all in memory. They check that the solver produces counterexamples independently of the image hash gate. Tests without the image still check the parser and reject false or vacuous domains. [samples.py](samples.py) is a separate integration test. It **runs** each named worker on 3,592 synthetic input commands, never captures sound, and should only be used with trusted builds.
