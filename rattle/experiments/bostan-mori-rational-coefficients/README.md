# Bostan–Mori rational coefficient extraction — bounded native index theorem and exact reference suite

## Checked native parity/index decomposition
For every u64 n the actual Rattle `split(n)` returns h,p satisfying n=2h+p and p≤1. The original source function is byte-for-byte unchanged; the appended native boundary harness destructures owned fields. The first harness attempted to drop a non-Drop record and was rejected; no proof weakening. Actual theorem/typing/verdict passed, static PIE native exit42, no .axioms emitted, no --unproved fallback. Six exact inputs: 0,1,2,3,2⁶⁴−2,2⁶⁴−1 (12 field comparisons). Both h+1 and reversed-parity mutations rejected by actual split return obligations with concrete n=0 and n=1 counterexamples, no theorem emitted. Theorem proof applies to all u64 inputs, not just six witnesses. Compiler cap 4 GiB causes O3 library optimization warning, no speed claim. Exact source/proof/native/negative artifacts pinned in native/receipt.json (historical scratch prefixes stripped only in diagnostic copy). No executable binaries redistributed.

## Corrected exact rational/modular reference
For formal series A=P/Q with unit Q(0), multiply by Q(-x) to obtain U=P Q(-x) and V=Q Q(-x), whose odd coefficients vanish (even over characteristic two). For index n select U's parity p=n mod2, V's even coefficients, recurse at h=floor(n/2). This is a mathematical formal-series identity; the native theorem above proves only the index/parity step, not polynomial multiplication, cancellation, denominator invertibility, or general generating function extraction.
 
The corrected reference `coefficient.py` checks exact int/Fraction inputs (no floats/strings/bool), nonnegative integer index, nonempty numerator and unit denominator constant. For modular m≥2, lift each reduced fraction a/b only when gcd(b,m)=1, using the modular inverse; reject nonunits. Earlier lossy int(Fraction(1,2))→0 produced the wrong modulo-7 result; correct 1/2 is 4. The generating-function constructor now lifts coefficients and initial conditions before multiplication, returns canonical residues; correct GF for c=[1/2], a0=[1/2] mod7 is ([4],[1,3]). The historical earlier implementations with these defects are not redistributed.

For homogeneous recurrence of order k, Q=1−Σ c_j x^j, P=trunc_<k(Q·initial polynomial); A=P/Q. Polynomial forcing f(n) of degree d yields D=(1−x)^(d+1), numerator R from the first d+1 shifted forcing samples multiplied by D and truncated below d+1; A=(PD+x^k R)/(QD). For forcing by a separate homogeneous recurrence B=U/V, A=(PV+x^k U)/(QV). Unit constants guarantee the formal series; resonance is included without dividing by characteristic-root differences. O(log n) polynomial multiplications is not a bit-complexity or speed guarantee. The Python reference and these mathematical arguments are not formal Rattle proofs of arbitrary rational series.

## Independent reproducible checks
The original four manifests and historical receipts are recorded in `reference/provenance.json` plus `reference/receipts`. Three corrected GF/forcing stages use the same exact pinned coefficient.py; the earlier unit-stage source (with unfinished GF fix) is not shipped. Two portability-only test changes remove dependencies on historical unshipped files: direct unit conversion witness expressed explicitly, and GF old behavior retained in historical receipt while current canonical witness/refusal verified. Actual portable tests re-ran all four checks:
- baseline 800 direct rational, 80 huge-index modular; 591 incorrect parity and 577 incorrect sign controls; baseline replays are not additional examples.
- direct modular fractions: 500 exact comparisons, 8 malformed domains refused.
- homogeneous rational-modular GF construction: 2,000 near queries, 100 huge indices, 12 malformed refused.
- polynomial forcing: 1,250 exact rational, 450 modular, 80 huge modular, 723 omission controls; 4 invalid domains; resonant sum.
- rational recurrence forcing: 900 exact rational, 420 modular, 80 huge indices, 489 omission controls; 5 invalid domains; resonant exponential.
Independent Python Fraction recurrence and independent companion/augmented-matrix references. Repeated observations are not counted twice; these are not native Rattle executions or arbitary-order proof coverage.

```sh
cd reference
python3 verify_unit.py
python3 verify_gf.py
python3 verify_polynomial.py
python3 verify_rational.py
```
No private dataset, weights, external service or system changes. 
