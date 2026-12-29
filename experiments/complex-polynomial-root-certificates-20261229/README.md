# Certified polynomial roots over Gaussian rationals

An exact end-to-end solver for all real and complex roots of a finite-degree nonzero polynomial over Q(i), with multiplicity. Coefficients are in ascending powers; use integers, fraction strings, or {"re":"p/q","im":"r/s"} for a complex rational. It returns mutually disjoint rational rectangles (complex root boxes), not expressions in radicals. There is no fixed polynomial-degree cap. Finite precision, work and subdivision-depth limits are explicit: a computation that cannot be certified within budget returns an error, not a partial successful certificate. Zero polynomial has infinitely many roots and is rejected.

## Run it

```
python complex_roots.py solve input.json > certificate.json
python complex_roots.py verify certificate.json
```

Input: {"coefficients":[1,0,0,0,1],"bits":12} for x^4+1. The binary precision specifies maximum width/height 2^-bits; the result includes every distinct root and its multiplicity. The checker does not rerun the isolation search.

## How the certificate works

1. Exact polynomial Euclidean gcd/division over Q(i) creates square-free layers with multiplicity. The verifier independently checks the product identity, square-freeness and pairwise coprimality.
2. Strict leading-term dominance (using exact L1 upper bounds for complex coefficients) proves every root lies inside a rational square.
3. Each rectangular boundary is subdivided until interval Horner arithmetic encloses the polynomial image of each complete segment in a convex rectangle excluding zero. Exact shifted Taylor-Horner enclosures reduce dependence near clustered roots. Homotopy to the endpoint chord within each convex rectangle preserves winding. A half-open ray-crossing rule computes winding with exact rational determinants. The argument principle then counts roots; there are no poles.
4. Subdivide using rational split candidates, requiring both children's certified counts to sum to their parent's. There are finitely many root coordinates; if numerical budget prevents certifying a root-free split, refuse explicitly. Isolate each distinct root; verify its square-free count is one and confirm multiplicity by factor membership.
5. Verify degree conservation, disjointness, target box widths, exact boundary partitions and certificate counts. This establishes completeness conditional on the standard argument principle and fundamental theorem of algebra.

## Native Rattle bridge

The directory `native-winding` contains the proved bounded product/sign, difference-sign, ray-crossing and net-winding helpers. Product magnitude is limited to the declared 32-bit magnitude inputs and 64-bit output. The `native-bridge` package also proves and builds a three-argument CLI: signs 0=zero, 1=negative and 2=positive; exit 0=no crossing, 1=up, 2=down, 4=invalid input. The whole native bridge package received a proved verdict, and the actual generated ELF was exercised exhaustively on all 27 input sign triples plus 8 malformed argument cases.

Build with the official, checksum-verified Preview 4 Linux x86-64 compiler:
```
cd native-bridge
cargo-rattle prove --offline -j 1 --no-cache --compiler /path/to/verified-kit
cd ..
python native_verify.py certificate.json native-bridge/target/prove/bin/complex_winding <binary-sha256>
```

The native verifier hash-checks the executable, runs the 27 native cases and malformed controls, verifies equality to the independent finite sign rule, then uses the native-generated table for each crossing in the actual certificate check. The generator and rational determinants, interval Horner enclosures, polynomial factor computations, and completeness argument remain in the exact arbitrary-precision Python reference; they are not all machine-code-proved. The bounded Rattle arithmetic and the CLI are a genuine native component, not a claim of complete formal proof of this general host algorithm.

## Qualification

Real-coefficient tests: 19 polynomials, 90 distinct boxes/108 roots counting multiplicity, 74 independent exact SymPy rectangular checks, 126 corrupted certificates rejected, four explicit unsupported inputs. Cluster separation 2^-48 (50-bit boxes) and large coefficient range tested. Complex rational coefficient and higher-degree tests: eight polynomials, 41 distinct boxes/114 roots counting multiplicity, 16 corrupted certificates rejected; highest degree 64 with repeated roots and degree 20 with 20 distinct roots. The final 27-case suite also verified every certificate using the native-generated table (1,333 actual table applications). The exact shifted Horner enclosure reduced a separate two-root 2^-16 cluster from 51,875 to 1,121 work intervals, measured 9.795s to 0.672s on the same cloud CPU; this is one diagnostic case, not an overall solver speed claim.

Preview 4 native winding proof: five steps, compiler reported 22.4s, guarded wall 31.162s, group peak 890,532 KiB; actual native fixture exit42, 3/3 tests, three wrong helper bodies failed theorem generation. CLI bridge: five steps, compiler 16.3s, wall 25.410s, group peak 933,516 KiB, actual 27/27 valid and eight rejected malformed inputs. The proof kit's logic and stdlib proofs are taken as supplied; checker itself is not verified. The 4 GiB address-space cap prevented optimized O3 library tables; no native throughput claim.

See receipt files and `example-certificate.json` for reproducibility. Only source, exact hash/receipt records and synthetic certificates are published. Apache-2.0.

