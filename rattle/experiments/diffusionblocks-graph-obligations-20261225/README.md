# DiffusionBlocks v2: composition obligations, causal mask and conditional softmax arithmetic

This is a **new add-only verification experiment**, not a replacement trainer or CUDA implementation. Parent commit:
`1f0b24c7d4c8e5b976399e648ea9fb2dc3d81643` (same object in public and private forks).
No GPU execution, trainer change, or driver/code-generation equivalence is claimed.

## Exact source anchors

The original source blobs were inspected at the pinned commit; SHA-256 of decoded bytes:

| Path under rattle/experiments/diffusionblocks-fp32-stability-v2 | SHA-256 | Actual graph role |
|---|---|---|
| code/model_v2.py | a0b84105ead2a0f1628355a4790b1888434c735d845b252429865bff1a2a1e96 | lines 16–35: LayerNorm, qkv matmul, mask, softmax, value matmul, residual, FFN; 58–59 masks; 70–82 denoise |
| code/native_v2.py | 00963ec696b539af2adf7d83b33fc4008429c25fa85d9804372c2e290ff6b7e6 | 225–229: exact shape guard and CUDA mask launch |
| code/db_kernels_v2.ptx | 491f5bf165b86fc026f16b411d1105de2f4134842ea1ba19a03cb5a5d78ef839 | 173–186: db_gpu_mask |
| code/train_v2.py | 46f389eca643efdc40b389460f00ec22fe88411a49c7c1e8ff288c1e9d6fcff0 | 179–180 AdamW; 220–265 zero_grad, gradients, step, clip/gate, head cap |
| proof/gpu_fp32_stability.rt | 8c477ef0bf04c30b0f3375149dd0b7ff6acf2b18891490f4b5e4bfba631774e3 | Earlier FP32 bounds and stability gate contracts |

### Machine-state obligations

| Transition | Obligation | Result here |
|---|---|---|
| native.mask(T) → db_gpu_mask | T integer 1…128; allocation 4T² bytes, exactly one u8 write per in-range thread; row/column are quotient/remainder by 2T | Source parameter guard observed; exact pinned PTX excerpt parsed and independently interpreted for **every** legal cell plus padded CTA lanes; no device-pointer or thread-launch proof |
| db_gpu_mask → masked_fill | clean row r sees c≤r; noisy row r=T+i sees clean c≤i and only noisy self r; each row has a self cell; no future-clean/noisy-other leakage | Code contracts in graph_obligations.rt; all 2,829,056 cells/16,512 rows checked by independent CPU oracle |
| finite QK/scale → softmax | each unmasked score finite, selected max finite, shifted score ≤0, exp(max−max)=1, masked mass 0, nonnegative finite masses, denominator >0 | Conditional Q24 surrogate contract, not proof of ATen exp/max/reduction. Exact normalized rational and score-row FP32 CPU controls |
| softmax → weighted V | for nonnegative normalized p, output convex combination (bounded by V coordinate min/max) | Exact rational proof below; 400 test rows, FP32 CPU residual measured. CUDA matmul arithmetic/layout and exact p normalization are not established |
| backward softmax | same support; JVP p_i(g_i−sum p_jg_j); exact zero total and abs bound ≤2 max|g| p_i | Exact real/rational algebra, independent tests, FP32 CPU residual measured. Actual autograd implementation and reductions unproved |
| QKV/LN/FFN/LayerNorm backward | finite input, valid shape, epsilon>0, nonnegative population variance; gradient affine scale included | Scaled positive variance+eps contract, exact LN centered/backward identities and numerical controls below. ATen reduction, affine, CUDA kernels and propagation through entire graph unproved |
| gate → AdamW | finite gradients and state, 0≤beta<1, t≥1, second moment ≥0, positive eps, finite LR/decay, bound every intermediate | Scaled second moment convex numerator contract, exact scalar state transition controls; no proof of PyTorch optimizer dispatch, bias-correction operations or full state/rollback graph |
| PyTorch/native boundary | FFI memory ownership, strides, dtype rounding, async stream ordering, launches, kernel identity, PTX lowering, GPU driver/hardware | OPEN; cannot infer from the arithmetic contracts |

For any positive nonzero row length, real stable softmax uses (a_i=exp(s_i-max s)) for visible cells and zero for excluded cells. Finite visible scores and self visibility ensure one (a_i=1). Therefore (1\le A=\sum a_i\le n). Let (p_i=a_i/A). Then (p_i\ge0, \sum p_i=1). For each V coordinate (m\le v_i\le M), multiplying by p_i and summing proves (m\le \sum p_iv_i\le M). For upstream vector g, (d_i=p_i(g_i-\sum p_jg_j)). Summing gives exactly zero; masked entries have d=0. With (G=\max_i|g_i|), triangle inequality gives (|d_i|\le2G p_i).

These identities hold over real numbers and exact rational masses, **not** necessarily byte-exact in GPU binary32. The Q24 contract uses a surrogate integer weight domain [0,2²⁴] and assumes one selected maximum contributes exactly 2²⁴ plus at most 255 other Q24 weights. The integer accumulator is u64; its upper bound 2³² is intentionally **not** stored in u32.

### LayerNorm (real arithmetic)

For n>0, let c=x−mean(x), v=mean(c²), s=v+eps>0. Then c sums to zero. For affine LayerNorm, fold upstream and gamma into h. Exact input gradient is (d=(h-\bar h-c\operatorname{mean}(hc)/s)/\sqrt{s}). Writing numerator r, sum(r)=0; dot(c,r)=eps/s · dot(c,h). This follows by expansion using sum(c)=0 and dot(c,c)=nv. The oracle checks these identities as exact Fractions, including constant rows (v=0). It separately measures FP32 CPU emulation error; this is not a bound on arbitrary inputs or the actual CUDA kernel.

### AdamW (real scalar arithmetic)

For 0≤beta1,beta2<1, t≥1 and v≥0, the second moment transition beta2·v + (1−beta2)g² is nonnegative and bias corrections 1−beta^t are strictly positive. If eps>0, corrected denominator sqrt(vhat)+eps is positive. If 0≤lr·wd≤1, decoupled weight decay does not increase absolute parameter magnitude before gradient update. The exact rational oracle covers these premises and a float32 emulation of the scalar update; it does not determine fused/foreach dispatch or prove the actual FP32 graph/optimizer state.

## Exact PTX text interpreter

The source excerpt in mask_ptx_excerpt.ptx is copied byte-for-byte from lines 173–186 of the pinned PTX file, SHA-256 b9b753b960b791c7a60b8fd6061899fc1af19b8e260048ac4db9ee352eb7d49e. ptx_mask_oracle.py parses and interprets all 36 instructions and predicates/labels with unsigned integer semantics, simulating the actual wrapper’s 128-lane CTA launch and exact allocation. All 2,829,056 cells exactly match independent support sets; all 9,472 padding lanes produce no store; each in-range cell has exactly one simulated write. Four malformed launch cases issue no store. Two exact PTX text mutants fail against the reference. The result establishes finite exhaustive interpreter-level correspondence under the assumed instruction semantics and launch/ABI model, not actual device execution or PTX compiler proof.

## Reproduction

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B oracle.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B symbolic_oracle.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B ptx_mask_oracle.py
```

The checked numeric receipt is oracle_receipt.json. The six deliberate Rattle source mutations are separately staged under mutants/. Actual checked Rattle theorem and MIR typing PASS; all six mutants fail named proof clauses, as recorded in rattle_receipt.json. Native verdict is not attempted: the shared checked-logic bundle lacks RattleLinuxHost.Host. Do not confuse checked source contracts with a GPU executable proof. No model, dataset, credentials, or private machine details are included.

### Checked Rattle source receipt

Run verify_rattle.sh with the pinned compiler and validated logic bundle. Positive theorem and MIR typing passed in 5.042s and 1.694s respectively. All six deliberate one-change mutants failed specific mathematical proof obligations (not parsing): source hashes and failed clause names are in rattle_receipt.json. The actual binary32 PyTorch attention implementation, normalization, AdamW, full graph state transitions, FFI, ptxas/driver and hardware remain open.
