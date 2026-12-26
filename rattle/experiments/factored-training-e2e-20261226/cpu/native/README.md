# Exact token-ordered native embedding scatter

This replaces the embedding-gradient accumulation in the existing NumPy trainer:

```python
np.add.at(embedding_gradient, token_ids, token_gradients)
```

The Rattle and C libraries export the same ABI:

```c
uint64_t embedding_scatter(float *dst, const float *values,
                           const int32_t *ids, uint64_t tokens,
                           uint64_t vocab, uint64_t width);
```

The return value is tokens * width on success, or zero for invalid input or an
empty operation. Both implementations retain the existing destination values.
They process each token in input order, then its features in increasing order,
so repeated token IDs accumulate in exactly the original FP32 order.

The caller must supply live, initialized, adequately sized contiguous allocations.
The native checks reject null, misaligned, overlapping or out-of-range addresses,
invalid dimension/product bounds, and IDs outside [0, vocab). All IDs are checked
before any destination write, including late invalid IDs.

Run `bash build.sh` with the original pinned Rattle compiler (or its exact copy)
and a native C compiler, then `python3 verify.py`. RATTLE_COMPILER may select a
copy of the pinned compiler. The Rattle kernel has no core-library dependency,
uses native Rattle -O3 --no-fallback, and is never compiled with Rust.

## Executed checks

51 positive cases across odd and regular widths, duplicate IDs, random initial
destination values, ordered cancellation, signed zeros, subnormals and overflow:
102 native invocations and 1,664,986 bitwise-compared output words matched NumPy.
48 invalid/no-op admission checks returned zero without modifying any input or
destination. Two deliberately wrong Python schedules (reverse token order and
overwriting repeated IDs) were detected by fixed adversarial witnesses.
No performance benchmark was run in this native implementation task.

## Proof boundary

These are empirical native correctness and rejection checks. The raw-pointer
FFI, allocation extents, compiler, floating-point semantics and entire trainer
are not formally proved. The native link explicitly uses --unproved; the compiler
warns that the specialized code is not covered by a theorem. Do not present the
parity checks or the two mathematical schedule witnesses as a full native proof.

## Binaries built on GETH

- librattle_scatter.so:
  a42b5933ca2dbce25e1e43dc9151774acba1d7db88940d9be2b3e6b74cf6a258
- libc_scatter.so:
  2428999d409748e56c56b476ac8ed0ebf5aec652953761cbdadde620d2637558

Remote build directory:
/var/tmp/astra-rattle-e2e-20261226-0826/native
