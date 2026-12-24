# CUDA dyadic backward and out-of-place AdamW (experimental)

Extends the previously qualified sm75 dyadic forward kernel. Native Rattle IR generates both GPU kernels; NVIDIA ptxas assembles actual sm75 CUDA machine code. The Rattle arithmetic theorems and hardware observations are scoped, not a full compiler/driver or end-to-end training correctness proof.

## Backward kernel

`dyadic_backward_f32_t96_w32` is the exact finite FP32 backward for the fixed row-major `[B,96,32]` mixer (1–1024 batches). Inputs `local,value,mix,du` (mix is sigmoid gate, du upstream gradient); separate outputs `dl,dv,dg` where dg is the gradient of the *pre-sigmoid gate*. All pointers are `.u64` in that order, followed by `.u32 n=B*3072`. Launch `(n/256,1,1)` with `(256,1,1)` and no dynamic shared memory. Each thread writes one output element per plane. Recompute `far` in ascending delay order; dValue gathers later positions in **descending** delays 64..1, no atomics or scatter. dGate computes `(du*far-du*local)*(1-mix)*mix` with separate FP32 round-to-nearest operations in the stated order. Caller owns finite inputs, context, buffers, stream synchronization and nonaliasing.

## AdamW kernel

`adamw_step_f32_n16800`: 16,800-element FP32, step 1..160 for the existing dyadic model. Four live read-only input pointers `p,g,m,v` followed by three distinct out-of-place `p_next,m_next,v_next`, `.u32 n`, `.u32 step`, then seven `.f32` scalars: `decay,beta2,one_beta1,one_beta2,step_size,bias2sqrt,eps`. Launch 66 blocks of 256 threads. Host computes bias corrections, e.g. `decay=1-lr*wd`, `step_size=lr/(1-beta1**step)`, `bias2sqrt=sqrt(1-beta2**step)`. Explicit separate round-to-nearest operations use `m'=m+(g-m)*one_beta1`, `v'=v*beta2+(g*g)*one_beta2`, `denom=sqrt(v')/bias2sqrt+eps`, `p'=p*decay-(step_size*m')/denom`.

The kernel guards shape, step, scalar validity and nonfinite/negative-variance lanes. Invalid lanes leave outputs untouched. **Initialize every output to NaN sentinel and check all outputs are finite and v_next>=0 before committing any model state.** This is a deliberately out-of-place transactional host boundary, not per-kernel atomic multi-array commit. C/C++/Rust ABI checks and Python driver smoke are supplied. Optional `interop/torch_cuda_training.py` wires the operations to PyTorch custom autograd and flat AdamW using the framework's CUDA context/current stream; requires CUDA torch on sm75. Syntax-checked only; not exercised in a CUDA torch training loop here. The separate native standalone model integration now completed an actual matched 160-step CPU/hybrid/GPU-only run; see the [full integration and receipts](integration/fulltrain/README.md). The device-only tests below remain separate from measured full-model training.

## Qualification

- Real Rattle theorem + MIR typing for three backward functions: future index strictly later, inverse, same batch/channel and bounded; six threshold increments for exact nonzero future count; injective write index. Deliberate off-by-one future index rejected at three named goals.
- Real Rattle theorem + MIR typing for five AdamW functions: exact n/step admission, thread index, 4-byte parameter extent, ceil grid, unique writes. Deliberate step161 admission mutant rejected.
- Independent scalar FP32 oracle against actual frozen full-model backward activations: dLocal, dValue and dGate each 49,152/49,152 exact, max absolute error 0. Ascending dValue accumulation only 24,027 exact; reversed sigmoid multiplication order only 31,724 exact. Frozen data remains private and was not transferred to GPU.
- Native Rattle compiler compiled the host emitter (`--unproved --baseline`, no full executable theorem); old CPU TQ1/Hadamard regression still passed. NVIDIA ptxas 12.4.131 compiled backward (21 registers, no spills) and AdamW (18 registers, no spills) into the included CUDA ELF cubins.
- Physical RTX 2060 (Driver API 13030): synthetic backward outputs 147,456/147,456 bit-exact against the independent CPU reference, invalid shapes left sentinels, one extra grid block unchanged. Synthetic AdamW step1 and step17 outputs 100,800/100,800 bit-exact against independent FP32 scalar reference; invalid shape, step, eps and negative variance lane controls passed and state inputs remained byte-identical. GPU admission and post-test both 8 MiB/0%/54°C. This validates device kernels only.
- C11/C++17 and Rust host ABI tests validated pointer ranges, layout, nonoverlap and invalid optimizer output rejection. PyTorch adapter not yet runtime-qualified; an independently recomputed AdamW step on the actual frozen standalone model parameter/gradient fixture matched all 50,400 parameter/first-moment/second-moment values exactly (CPU only); separate PyTorch optimizer fixture remains pending.

## Reproduce

```sh
bash build.sh out/rattle-ptx-emit
./out/rattle-ptx-emit --dyadic-backward-sm75 > backward.ptx
./out/rattle-ptx-emit --adamw-sm75 > adamw.ptx
ptxas -arch=sm_75 backward.ptx -o backward.cubin
ptxas -arch=sm_75 adamw.ptx -o adamw.cubin
# Exact included tested artifacts; existing idle sm75 device required.
python3 run_training_cuda.py artifacts/training-sm75/dyadic_back_sm75.cubin artifacts/training-sm75/adamw_sm75.cubin
cc -std=c11 -Wall -Wextra -Werror interop/test_training_abi.c -o /tmp/test-training-c && /tmp/test-training-c
c++ -x c++ -std=c++17 -Wall -Wextra -Werror interop/test_training_abi.c -o /tmp/test-training-cpp && /tmp/test-training-cpp
rustc --edition=2024 --test interop/training_cuda_abi.rs -o /tmp/test-training-rust && /tmp/test-training-rust
# Set exact RATTLE_BIN, RATTLE_CORE_DIR, RATTLE_CHECKED_LOGIC, RATTLE_LOGIC_HASHES, RATTLE_LOGIC_ARGS_FILE.
bash prove_training_local.sh
```

## Actual matched standalone training

On the same system (i7-9750H one pinned CPU core and RTX 2060), the frozen W32/16,800-parameter model, B16/T96, 160 AdamW steps/245,760 target bytes and identical 72 heldout windows completed all three modes. CPU 12.0599055 s (20,378 B/s), hybrid 13.5267071 s (18,169 B/s), GPU-only 0.8273441 s (297,047 B/s); GPU-only 14.58× CPU and 16.35× hybrid. CPU/hybrid final weights bit-identical; GPU-only relative L2 difference 5.3332e-8, max absolute 1.3113e-6, 9,931 values differ. All predeclared numerical gates passed. GPU-only uses the actual Rattle-generated dyadic forward/backward/AdamW machine code; remaining neural model math is CUDA C++ (not formally proved), host performs scalar scheduling/metrics. No all-Rattle claim, no broad speed claim: tiny single-seed frozen-init benchmark. Source-only integration omits model weights, corpus bytes, vendor tools and host binaries. Reproducibility of exact measured initialization is conditional on authorized checkpoint access.
