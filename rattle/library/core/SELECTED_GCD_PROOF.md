# Selected core Euclidean greatest-divisor proof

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
