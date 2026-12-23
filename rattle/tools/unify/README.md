# Rattle Unified Code + Proof Gate (`rattle-unify`)

Outside Bazel, Rattle separates coding (`build --unproved`, `object`, `link`) from proving (`logic`, `contracts`, `theorem`, `typing`, `verdict`). Running only `build` skips all proofs, while running the verified pipeline manually requires invoking each step in sequence with matching flags.

`rattle-unify` (`rattle/tools/rattle-unify` -> `rattle/tools/unify/rattle_unify.py`) merges both workflows into a **single fail-closed pass**:

1. **Auto-discovers** the root `.rt` file (`src/main.rt`, `src/lib.rt`, or a single `.rt` file), `specs/*.antt`, and `proofs/*.antt` (or sibling `Lib.antt`).
2. **Enforces proofs by default** (`unproved_allowed: false`, zero `--unproved` fallback).
3. Runs the pinned Rattle compiler pipeline atomically:
   - `contracts` (when `specs/*.antt` are present)
   - `theorem` (always required)
   - `typing` (always required)
   - `verdict` (with `--verdict`, emitting a verified native executable artifact)
   - Optional execution (`--run`, only after `verdict` succeeds)
4. **Fail-closed artifact policy**: Deletes any stale/candidate artifact if any stage fails, writes a structured `receipt.json` with `status: "FAILED"` and `failed_stage`, and exits with `RC=1`.
5. **Verified receipt**: On success (`RC=0`), writes `receipt.json` binding SHA-256 hashes of the compiler binary, every `.rt` / `.antt` input, each stage output, and (when `--verdict` is used) the emitted executable.

## Usage

```bash
rattle/tools/rattle-unify <crate-dir-or-file.rt> \
  --crate-name my_crate \
  --out-dir /path/to/out \
  --interface /path/to/core.rti \
  --contracts-dep /path/to/core.contracts \
  --checked-logic /path/to/checked \
  --logic-hashes /path/to/logic.hashes \
  --logic-args-file /path/to/logic.args \
  [--verdict] [--run]
```

Environment variable defaults are supported: `RATTLE_COMPILER`, `RATTLE_CHECKED_LOGIC`, `RATTLE_LOGIC_HASHES`, `RATTLE_LOGIC_ARGS_FILE`.

## Pure-Rattle Self-Tests

- `tests/valid_crate/`: Pure-Rattle (`#![dialect(Rattle)]`, `#[total]`) crate with `requires`/`ensures` contracts (`next_end`, `kv_byte_end`) and `proofs/Lib.antt` using `Rattle.core.specs.Lemmas.Auto`. Expected: **`RC=0` (`VERIFIED`)**.
- `tests/mutant_crate/`: Identical contracts with an intentional off-by-one mutation (`base + block - 1`). Expected: **`RC=1` (`FAILED`, `failed_stage: "theorem"`)**.

## Limitations

- Requires a pre-checked logic bundle (`--checked-logic`, `--logic-hashes`, `--logic-args-file`) and `core` interface/contracts artifacts matching the pinned compiler.
- Does not yet replace Bazel's full dependency graph builder for multi-crate builds or auto-build the AnTT logic cache from scratch.
