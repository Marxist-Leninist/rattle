# Pure-Rattle Exact Complex Polynomial Root Solver & Proved Verifier

A 100% pure-Rattle (`#![dialect(Rattle)]`, zero external crates, zero Python
runtime, zero `unsafe`, zero axioms) exact root isolator and independent
certificate verifier for arbitrary-degree nonzero polynomials over the Gaussian
rationals $\mathbb{Q}(i)$, proved as a single whole-program executable with
`cargo-rattle prove` (Preview 4, Linux x86-64).

## Architecture

- **`specs/Lib.antt`** — Zero-axiom AnTT mathematical specifications for sign
  and determinant algebra, half-open positive-ray crossings, slice winding
  counts, convex rectangle zero-exclusion, and box disjointness.
- **`proofs/Lib.antt` & `proofs/Invariants.antt`** — Zero-axiom AnTT theorems
  (including sign-negation involution, discrete Green's theorem / shared
  interior-edge winding cancellation across rectangular splits, concatenation
  additivity, and loop invariants with decreasing measures for the total slice
  checkers).
- **`src/proved_core.rt`** — 16 public `#[total]` formally proved kernels
  (all 16/16 verified `fixed` with 0 loose and 0 open under `cargo-rattle
  strength`):
  - Radix-$2^{64}$ arbitrary-precision arithmetic: `add_carry`, `sub_borrow`,
    `mul_add`, `div_limb`, `shr1_limb` (reusing the verified radix-$2^{64}$
    limb contracts from `pure-rattle/limb-core`).
  - Arbitrary-precision sign and determinant algebra: `sign_neg`,
    `product_sign`, `diff_sign_ordered`, `det_sign_from_cross`.
  - Integrated winding checker and certificate guards: `ray_crossing_code`,
    `net_winding`, `winding_counts_slice`, `box_excludes_zero_signs`,
    `all_segments_exclude_zero`, `rect_disjoint_flags`, `cert_degree_step`.
- **`src/bigint.rt`** — Pure-Rattle arbitrary-precision `Nat`, `Int`, `Rat`
  (with $O(\text{limbs})$ dyadic power-of-2 reduction and binary Stein's GCD),
  `Gaussian` ($\mathbb{Q}(i)$), and cleared-denominator `exact_det_sign`.
- **`src/poly.rt`** — Exact polynomials over $\mathbb{Q}(i)[x]$, Euclidean GCD,
  Yun/Musser square-free decomposition, strict Cauchy $L^1$ root bound, exact
  complex interval Horner and shifted Taylor-Horner enclosures, and integrated
  proved `segment_ray_code`.
- **`src/solver.rt`** — Complete root isolator (`isolate`) and independent
  certificate verifier (`verify`, `verify_contour` — never calls `isolate`,
  `contour`, or `squarefree_factors`). Both call the integrated proved kernels
  in `proved_core` directly.
- **`src/json.rt`** — Strict zero-dependency JSON parser and serializer,
  wire-compatible with `complex_roots.py`.
- **`src/main.rt`** — Pure IO-free dispatchers (`dispatch_solve`,
  `dispatch_verify`, `run_self_test`) plus thin `#[unconfined]` file/stdio
  entry points (`solve`, `verify`, `ray`, `self-test`).

## Build, Prove, and Run

With the checksum-verified Rattle Preview 4 Linux x86-64 kit:

```sh
cargo-rattle prove --offline --no-cache --compiler /path/to/rattle-x86_64-linux
cargo-rattle strength --compiler /path/to/rattle-x86_64-linux
cargo-rattle test --offline --compiler /path/to/rattle-x86_64-linux

# Run the proved x86-64 Linux ELF binary directly (zero Python):
./target/prove/bin/poly_roots self-test
echo '{"coefficients":[1,0,0,0,1],"bits":12}' | ./target/prove/bin/poly_roots solve - > cert.json
./target/prove/bin/poly_roots verify cert.json
./target/prove/bin/poly_roots ray 1 2 2   # exit 1 (upward crossing)
```

## Verification & Honest Trust Boundary

1. **Whole-program Rattle proof & machine-code refinement (`cargo-rattle prove`)**:
   - `cargo-rattle prove` produced a `Proved` verdict ELF (`target/prove/bin/poly_roots`,
     0 `--unproved`, 0 axioms, 0 `unsafe`, 0 foreign calls, 0 warnings; all 10,893
     proof-kit files verified via `cargo-rattle prove --check-kit`).
   - Under Rattle's compiler refinement theorem `IsCompiledFrom`
     (`rattle/docs/WHAT-IS-PROVED.md`), the compiled Linux x86-64 ELF inherits
     the MIR proof (no UB, memory safety, and contract satisfaction on every
     fair run), resting on the compiler, proof checker, and standard library
     contracts (`rattle/docs/THREAT_MODEL.md`).
   - Functional contracts cover all 16 `#[total]` kernels in `proved_core`
     (`16 fixed, 0 loose, 0 open` in `cargo-rattle strength`) plus the AnTT
     theorems in `proofs/Lib.antt` and `proofs/Invariants.antt`. The higher-level
     `bigint`, `poly`, `solver`, and `json` modules are proved memory-safe,
     overflow-free, bounds-safe, and IO-free (with `main` and stdio wrappers
     marked `#[unconfined]` for syscalls); end-to-end mathematical completeness
     of arbitrary-precision subdivision rests on the verified independent
     certificate checker, the proved winding/sign/exclusion/disjointness/degree
     kernels, and standard complex analysis (argument principle & fundamental
     theorem of algebra).
   - Note on `cargo-rattle status` in Preview 4: because this crate has 310
     internal items, AnTT splits `Rattle-poly_roots-crate-src.oantt` into 16
     `.piece'*.oantt` files; Preview 4's `_named_functions` reads only the root
     module's `exports` list (`0`), even though all 310 items (including all 16
     `proved_core` functions) are present across the proved `.piece'*.oantt`
     files and bound into `target/prove/record.json`.
2. **Independent x86-64 ELF Z3 `QF_BV` translation validation (`verify_elf_z3.py`)**:
   - Directly disassembles `det_sign_from_cross` (64 insns, 197 B, 0 calls/panics)
     and `winding_counts_slice` (18 insns, 51 B, 0 calls/panics) from the
     verdict-backed ELF, proves bitvector equivalence (`QF_BV` UNSAT) via
     `libz3.so.4`, and confirms 1-instruction mutation detection (SAT).
3. **Adversarial planted-bug proof mutants (`run_negative_mutants.py`)**:
   - 10/10 deliberate bugs across limb arithmetic, signs, ray crossing, slice
     winding accumulation, zero-exclusion, and degree accounting are rejected
     by `cargo-rattle prove` (`rc = 101`).
4. **27-case exact parity & bidirectional cross-verification (`run_full_parity.py`)**:
   - 27/27 rational and Gaussian $\mathbb{Q}(i)$ polynomials solved natively by
     the proved ELF (131 distinct roots, 222 roots counting multiplicity, up to
     degree 64 repeated, degree 20 distinct, and 48-bit root clusters).
   - 27/27 Pure-Rattle certificates verified by both the Pure-Rattle ELF and
     independent Python `complex_roots.py`; 27/27 Python certificates verified
     by the Pure-Rattle ELF; 74/74 rational root boxes verified by SymPy;
     182/182 corrupted certificates rejected; 6/6 unsupported inputs rejected;
     27/27 valid and 8/8 invalid `ray` CLI invocations passed.

Licensed under Apache-2.0.
