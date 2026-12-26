# Independent native verification of bounded finite moments

This snapshot preserves the completed independent execution checks of the qualified Rattle finite-moments FFI library. **All 1,111,726 native calls passed**, over 17,828 signed-vector pairs, including actual invalid-argument calls to the inspected total wrappers. Packaging does not rerun the tests or modify the peer's original stage.

## Exact identities

| Artifact | SHA-256 |
|---|---|
| Executed shared library | `7d2a053781579d80979f07c676af298f187bb1a28e1444b1db4187dfcaf9ff76` |
| Independent harness | `4d289ef5f46faf14de62c20506010f3ea63dbe50058f48e422604dfccbef0530` |
| Ordered vector-pair corpus | `7dd9bd6ede328a2a554b3a439ea3791185bd30f9e4e0e8336f35c7b0bcf6400e` |
| Accepted theorem | `44760fafe10fce56d8408ebcbb9d116a9bcf00a2c667b34b7ed1cb2a4fce8b60` |
| Accepted typing object | `42014a4960adfaee51c43e86337a787c3cc7eab55284176413e568e3181524f8` |

`qualified-copy.json` preserves the 32 pinned upstream artifacts and their original stage. `upstream-qualified/receipt.json` retains the peer's compiler gates, four theorem-mutant rejections and earlier native replay. That earlier replay is separate from this independent run; its call count is not added to the independent total.

## Scope and result

The library provides fourteen scalar exports covering append/merge of count, sum, square sum and product sum; centered scatter; population/sample denominators; covariance magnitude/sign; and a 2×2 Gram necessary-condition check. Observations are bounded integers: signed inputs from −256 to 256 are shifted to 0–512, with at most 64 observations. Aggregate bounds keep the declared products within `u64`.

| Independent check | Count |
|---|---:|
| Vector pairs | 17,828 |
| Pairwise scatter/covariance identities | 53,484 |
| Native merge tuples | 53,429 |
| Exact rational population identities | 35,654 |
| Exact rational sample identities | 17,774 |
| Valid Gram checks / impossible-Gram controls | 17,828 / 17,828 |
| Actual native invalid-domain wrapper calls | 20,882 |
| Separate host-side invalid-input rejections | 42 |
| Deliberately incorrect binding witnesses | 2 |
| Nonrealizability witness | 1 |

The native invalid-domain calls check the specified `UINT64_MAX` sentinel on the actual `ffi_*` wrappers. They are distinct from Python admission checks, which reject invalid values before calling native code. Boundary aggregate cases and exact Python integer/Fraction oracles are retained in the harness and JSON receipt.

Passing a Gram or nonnegative-scatter check does not establish that arbitrary supplied aggregates came from observations. Constructed-vector tests maintain that provenance; a general vector-provenance theorem is not claimed here.

## Proof versus execution

The upstream theorem, typing and no-fallback verdict receipts establish the stated bounded MIR contracts, including the guarded total wrappers. The independent harness then tests the exact shared image through `ctypes` and the recorded symbol map.

These are complementary results. The execution tests are not a proof of all vectors, the host ABI, the compiler backend or the processor. The retained `moments.so.axioms` explicitly states that the executable trusts the backend, link, libc and other image code. The caller and shared machine image remain outside the MIR theorem. No data-realizability or arbitrary-size theorem is implied.

The recorded 28.42 seconds includes Python reference work. `performance_benchmark` is false: it is not a native speed measurement or comparative ranking.

## Reproduction and retention

The private package includes the exact `.so`, theorem/typing objects, source, proof-source prerequisite, scripts, provenance and receipts. `PUBLIC_ALLOWLIST.txt` selects UTF-8 source and evidence, excluding executables and proof objects. The peer's original files remain untouched.

For a future independent replay, use a fresh output name:

```bash
python3 verify_native_moments.py \
  --library upstream-qualified/moments.so \
  --expected-sha256 7d2a053781579d80979f07c676af298f187bb1a28e1444b1db4187dfcaf9ff76 \
  --symbols symbols.json --guarded-total-ffi \
  --receipt independent-rerun.json
```

The retained peer rebuild script has its exact pre-export source, `Lib.antt` and oracle fixtures restored at the relative paths it expects. It references the existing shared toolchain at `/opt/sg-private/rattle-verified-toolchain-20261226`, compiler source commit `8320c3e803ed242f4a8eadffd26fbbf10d64704d`. The large toolchain is not duplicated. This packaging operation performed hash verification and restore checks only.
