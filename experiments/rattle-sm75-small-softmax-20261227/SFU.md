# Binary32 softmax special functions

## Correction to the 26 December probe

The original reciprocal probe indexed relative error by the first maximum **ULP distance**. These measure different things. Every correctly rounded result is zero steps from the rounded reference, even when the real reciprocal cannot be represented. Input 7 alone forces relative error of at least 3/67108864, or 4.470348358e−8, for any binary32 result. This contradicts both old maxima of 0 and 2.983712479e−8. The historical ULP counts do not depend on this indexing bug.

The fix chooses a witness for each metric separately. It evaluates reciprocal relative error as `abs(x*y - 1)` in binary64. A product of two binary32 operands here has at most 48 significant bits. The subtraction is exact for products in [0.5, 2]. The probe rejects values outside this interval and nonfinite results. The fused multiply-add oracle also uses libm for the previously self-referenced infinite operand.

Run `python verify_sfu_contract.py` with z3-solver. For the CPU regression test, pass `--probe PATH` pointing at the corrected `step1_silicon_probe.py` with SHA-256 `d031207f12215248905ec9bfc295d73280b59a0cf6ef82b84ac2c5a922fe2dd5`. The regression test uses NumPy and Linux libm. It runs only the pinned CPU reference and reporting code. It injects a one-step reciprocal error and a wrong infinite-input fused multiply-add result, and checks rejection of three invalid reciprocals.

The 524,288-input reconstruction uses integer round-to-nearest (RN), ties to even. The probe's binary64 reference cast to binary32 matched every reconstructed RN value. The largest ideal RN relative error on these samples is 5.959370242e−8 at 2047.9932861328125. The new GTX 1660 SUPER run measured 9.639713028e−8 for the approximate instruction on those same inputs. This is a different device from the historical GTX 1650 run.

## What is checked

- For a normal exact result with rounded significand m, the true value in local spacing units lies between m−½ and m+½. The Z3 model accounts for a neighbour crossing a power of two or the subnormal threshold. It checks positivity and a relative bound of (2d+1)/(2²⁴−1) given at most d positive binary32 encoding steps from RN. The inputs to EX2 are in [−126, 0] with d=2 assumed. Reciprocal inputs are in [1,4096] with d=1 or 0 assumed. A negative control breaks the RN bound with a one-step result.
- The integer sweep checks every 24-bit positive normal significand m. For input (m/2²³)·2ᵏ, the reciprocal rounded in units of 2⁻²⁴⁻ᵏ has integer numerator n=RN(2⁴⁷/m). Its relative error is exactly |mn−2⁴⁷|/2⁴⁷. The sweep also checks the worst adjacent representable result, including doubled upper spacing at powers of two. Scaling by 2ᵏ preserves the relation for k=0 through 11 and the endpoint 4096. The 8,388,608 significands cover 100,663,297 inputs. The largest RN relative error is 5.960463767e−8.
- For a nonempty max-shifted row of up to 4,096 weights, one retained weight is exactly 1. If all discarded weights are below 2⁻¹²⁶, their combined mass L is at most 4095·2⁻¹²⁶. With kept mass K, dropping the tiny weights and renormalising in exact arithmetic gives L1 change 2L/(K+L), bounded by 8190·2⁻¹²⁶. This isolates the cost of flushing final tiny weights to zero. It excludes intermediate online rescaling, prior input rounding and other reduction errors.

The special-function accuracy limits are hypotheses for the proofs. Silicon samples cannot establish them for every input. The CPU checks make no claim about execution inside NVIDIA's special function unit, driver or instruction decoder. The online kernel may recompute numerators via a different path from the denominator, so the FTZ result alone gives no end-to-end softmax error bound.


## Full-domain measurements on the GTX 1660 SUPER

The two sweeps loaded one pinned probe from the previous experiment. It uses the PTX operations `ex2.approx.ftz.f32`, `rcp.approx.ftz.f32` and `rcp.rn.f32`. Binary digests identify the instruction stream, input sequence and output arrays. Arrays were processed in order in bounded chunks. Reproduction requires matching that probe digest.

| Operation | Input set | Inputs checked | Maximum distance in FP32 steps | Cases differing from rounded reference |
| --- | --- | ---: | ---: | ---: |
| EX2 with FTZ | −0 through −150 | 1,125,515,265 | 2 | 121,599,925 |
| Approximate reciprocal | 1 through 4,096 | 100,663,297 | 1 | 13,302,264 |
| Round-to-nearest reciprocal | 1 through 4,096 | 100,663,297 | 0 | 0 |

[EX2 output](gtx1660s_exp2.json) · [Reciprocal output](gtx1660s_rcp.json) · [Independent CPU digest](exp2_cpu.json)

For EX2 the reference flushes subnormal results to zero. Exactly 1,703,936 encodings were in the flushed range, and all returned zero. The scan found zero increases as the input became more negative. Values that rounded differently from the reference were one step away in 120,621,351 cases and two in 978,574. This input interval excludes negative infinity and positive zero. Fully masked rows are tested separately in the kernel suite.

For a nonnegative magnitude a below 2⁻²⁵, 2⁻ᵃ is above the midpoint between 1 and its FP32 predecessor, so the reference rounds to 1. Above 126, the next representable input is already far enough past the normal threshold that the rounded output is subnormal. Elsewhere a is an exact multiple of 2⁻⁴⁸. The oracle splits the fraction into four 12-bit groups. Starting from 1/2, outward-rounded integer square roots give enclosures for 2 raised to each negative fractional bit. Products give a table of lower and upper bounds at scale 2⁶². The C loop uses unsigned 128-bit intermediate products and rounds each bound outward. Both endpoints must round to the same 24-bit significand or the run fails. No input was ambiguous. The CPU and GPU hosts produced identical reference digests. These are software calculations and a physical-device comparison. They depend on the oracle implementation, CPU compiler, driver and hardware, and do not specify NVIDIA's internal circuit.

For reciprocals, the integer division and tie-to-even oracle runs on every input. The largest relative errors over the full interval were 9.829167880e−8 for approximate reciprocal and 5.960463767e−8 for the RN instruction. Correct rounding can still have nonzero real error. The new small-row kernels use approximate reciprocal, while the v1 normalisation uses RN. No inference about another device or driver follows automatically.
