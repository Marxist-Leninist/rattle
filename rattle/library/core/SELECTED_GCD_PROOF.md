# Upstream-base selected GCD candidate

This clean candidate starts at upstream commit 3237c1496bb7566637d2bacf51c67d8c984d4e56, and preserves the existing core source symlink. The proof source and implementation blobs are identical to the selected proof in fork commit 297a7c732dae1ff7114b31fd9b0910651e0ae7d7. The earlier selected proof and typing were executed on that fork's core tree, not rerun on this narrower tree. Its receipt is reproduced below. The complete core and checker remain unproved.

A separate arithmetic regression using the exact function body with the Rattle ghost contract omitted was executed with Rust 1.94.0 and overflow checking enabled. It agreed with an independently implemented binary GCD on 165,600 input pairs (all 8-bit pairs, boundary cases and 100,000 deterministic pseudorandom pairs). A deliberately false zero-input equality failed with exit 101. This is a behavioral check of the translated body, not verification of Rust/Rattle compiler semantics. Regression source SHA-256 e40f53e817d6afc5e2479ffa9478ef7b8a4b28f8bd6d994c525be44ad268e8e9.

Run from the repository root:

```sh
rustc --edition=2024 -C opt-level=2 -C overflow-checks=yes rattle/library/core/tests/selected_gcd_regression.rs -o /tmp/selected-gcd-regression
/tmp/selected-gcd-regression
# Deliberately false mathematical control; expected exit 101:
/tmp/selected-gcd-regression negative
```

## Earlier fork-specific selected-proof receipt

This is a scoped core-library proof improvement, not a complete core theorem.
The implementation now iterates while the second operand is nonzero and returns
the first operand, preserving the mathematical greatest common divisor even at
zero inputs. The invariant is gcd(current pair) = gcd(original pair), with the
second operand as the decreasing measure. It uses the existing AnTT gcd and
divisibility lemmas, not an additional axiom.

Actual checked scope: `slice-disjoint-unproved-greatest_divisor` and selected
dependencies only; compiler theorem --only, followed by MIR typing. Both
returned zero. The generated contracts were rebuilt from the patched core.
No --unproved-module or --unproved fallback was used in the selected check.
The ordinary full-core BUILD exclusions are unchanged; a full native verdict
for programs linking the entire core is not established.

Checked input core base tree: 79ad417c173861f0bb7551564ea7ca685fd10d62.
Pinned compiler executable SHA-256:
31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a.
The tested compiler executable is pinned separately from the current fork's
compiler source; this does not assert that the current source has been rebuilt.

Artifacts (SHA-256):
- Regenerated core contracts: b54381ecaa67ebb1e4af3e55958896bf2490a3f800cd7c67a5577efbef659416
- Selected theorem: 201b84aa78d7c48a9a1953ca54aafe9a46bc103d3d0d801a4250b172904c5e33
- Selected MIR typing: c38bb2294a24af172e2191228155d7fe4e59eb164bba6e3c147be8b476860006
- Measured pass receipt: 0428e1adfaf448912a41262e1f53a6f98bba973d7c7cdbfae7264c196a3b7c3b

The final selected pass completed in 145.04 s; typing completed in 5.01 s.
This was an expanded-cache continuation, not a cold-build benchmark.
The progress receipt includes the actual commands, but the large local
theorem/cache artifacts are not committed. Full no-exclusion verification remains
a separate open task.
