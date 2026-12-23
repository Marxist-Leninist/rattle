# Single-source Rattle proof workflow (experimental)

This opt-in tool keeps a Rattle function, its contracts, and its AnTT proof in one
ordinary `.rt` file. The embedded proof block uses line comments so the original
compiler parser does not need to change:

```rattle
#[total]
pub fn twice(n: u64) -> u64
    requires { n ≤ 1000 }
    ensures { result ≡ n * 2 }
{ n * 2 }

//%rattle proof Lib.antt
//| from RattleGenerated.Prelude use ThisTarget
//| mod proofs ⦃this_target : ThisTarget⦄ where
//| pub from Rattle.core.specs.Lemmas.Auto use auto as default_tactic
//%rattle end
```

See `example.rt` for the actual checked context-block allocator arithmetic example.
Exactly one nonempty `Lib.antt` block is supported. Each line begins with `//|`,
optionally followed by a single space. The section is at the end of the same source file; it
is extracted into the compiler's ordinary proof input with source line count
preserved. Specifications expressed by the inline contracts and imported logic
remain real AnTT/Rattle contracts. The tool does not invent a new proof language.

## Requirements and one command

Use a trusted, already-installed Rattle compiler with its corresponding checked
core interface, core contracts, checked logic, logic hashes and named logic
sources. The stock Bazel verified build is still the path for a complete native
executable verdict. This first prototype supports one crate against core
contracts, not arbitrary dependency crates or a new compiler parser.

Create a local profile based on `profile.example.json`, replacing all absolute
paths and logic names with those of your existing pinned compiler. Include an
empty pin value for every file/tree and each `logic:NAME`; the pinning command
prints a profile with SHA256 pins computed from the installed files, directory
contents, and explicitly linked AnTT files. **Review and trust the compiler and
logic before pinning.** Pins are integrity checks, not their own trust root.

```sh
python3 rattle_proof.py pin-profile local-unpinned.json > local-profile.json
python3 rattle_proof.py check example.rt --profile local-profile.json \
  --crate nonneural_prefix --out artifacts
python3 rattle_proof.py verify-receipt artifacts
```

`check` invokes the actual `theorem` and `typing` steps, both using the extracted
source/proof snapshot and pinned logic. It rejects an invalid contract or proof,
does not call `build --unproved`, does not generate an executable, and does not
silently skip either step. The output directory must be new; failure never emits
CHECKED.json and normally retains stage logs and FAILED.json. A crashed or
interrupted run without CHECKED.json is not success. The receipt explicitly says
`executable_verified: false` and binds the proof scope and exact artifacts.
`verify-receipt` checks local byte integrity, not proof validity or publisher
authentication. Run `check` again with trusted inputs to independently check it.

This is a source authoring and fail-closed verification front end. The actual
Rattle compiler, its trusted front end, standard library contracts, AnTT checker
and compiler/OS boundary remain unchanged. For a complete program, link all
theorems using the upstream verdict machinery rather than relabeling a checked
library as a verified binary. No opaque conditional or unproved fallback is
allowed by this tool. Do not pass untrusted source to a privileged compiler process.

## Tests

```sh
python3 -B test_workflow.py
RATTLE_PROOF_TEST_PROFILE="$PWD/local-profile.json" python3 -B test_workflow.py
```

The second command uses a real compiler, not a mock: valid combined source,
wrong arithmetic, incorrect proof, mismatched compiler hash, existing output
directory and corrupted proof artifact. The first checks source framing only.

Next: introduce a first-class compiler-native syntax for embedded proof/spec
sections after the experimental format is validated, and connect the same
source snapshot to the true all-dependency executable verdict (no unproved
fallback). Until then, this is an experimental tool, not a change to Rattle's
language grammar or a whole-compiler correctness theorem.
