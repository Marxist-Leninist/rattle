# Dyadic causal mixer: Rattle CUDA code generation and host ABI

This adds one actual CUDA GPU kernel to the existing experimental Rattle IR/PTX emitter. It is not a general CUDA compiler or a direct lowering of arbitrary Rattle MIR to GPUs. The kernel targets sm_75 (Turing, including RTX 2060), with ordinary CUDA Driver API interoperability from C, C++, Rust and Python.

## Operation and ABI

Contiguous, separately allocated FP32 arrays `local`, `value`, `mix`, `out`, shape `[B,96,32]` for `1 <= B <= 1024`. `mix` contains the already-computed sigmoid of the gate. For each row and channel, accumulate the available values at strictly earlier delays 1,2,4,8,16,32,64 in that order, divide by `max(1,count)`, and return `local*(1-mix)+far*mix`. FP32 round-to-nearest operations are explicit, without contraction to FMA. Input must be finite with `mix` in `[0,1]`; the host owns buffer allocation/lifetime, stream synchronization and device pointer validity. No training backward, sigmoid implementation or kernel fusion is included.

The signature is four `.u64` CUDA device pointers followed by `.u32 n`, `n=B*3072`. Launch `grid=(n/256,1,1)`, `block=(256,1,1)`, no dynamic shared memory. The kernel refuses invalid `n` and out-of-range block/thread indices. Callers must use 1D grid and live, aligned, non-overlapping ranges of at least `n*4` bytes. `interop/dyadic_cuda_abi.h` works for C11/C++17, `interop/dyadic_cuda_abi.rs` gives Rust parameter packing, and `run_dyadic_cuda.py` uses CUDA Driver API directly. These are host ABI wrappers, not a new compilation frontend for those languages.

## Evidence (2026-12-24)

- Seven real Rattle theorem + MIR typing obligations passed: shape, strictly prior/same-batch/same-channel indexing, count, thread index, block count, byte extent, disjoint declared intervals. A prior-index off-by-one mutant was rejected. Contracts are scoped arithmetic proof, not proof of PTX lowering, external allocation or hardware.
- Native Rattle compiler built the IR emitter (host `--unproved --baseline`, no theorem for its full executable). Original CPU TQ1/Hadamard regressions still passed and original default PTX module remained byte-for-byte unchanged.
- Independent structural PTX audit checked 86,016 index cases and 1,024 launch shapes; 3/3 mutants rejected.
- Official NVIDIA ptxas 12.4.131 assembled the emitted PTX into the included 6,952-byte sm75 CUDA ELF cubin, 20 registers, no spills. The NVIDIA assembler and GPU remain trusted/empirically tested, not formally verified.
- **Physical RTX 2060**: executed the cubin via Driver API 13030 with B=16; all 49,152 synthetic FP32 output values matched an independently evaluated CPU oracle bit-for-bit, max error 0. Three invalid shape launches left every output sentinel untouched; one extra grid block left all valid outputs intact. Device memory/temperature returned to pre-test 8 MiB/54°C. Measured 0.047 s includes positive copy/launch/read, not a kernel-only benchmark.
- Separately, the CPU oracle exactly matched 49,152 actual frozen framework activations (private fixture not committed or transferred to GPU). No end-to-end training, gradient or speed improvement is established by this smoke.
- C11, C++17 and Rust host ABI tests each accepted the valid layout and rejected seven invalid size/range/overlap cases. Python used actual GPU dispatch.

## Reproduce

```sh
# Existing Rattle-native emitter build, then the additional module:
bash build.sh out/rattle-ptx-emit
./out/rattle-ptx-emit --dyadic-sm75 > dyadic.ptx
python3 audit_dyadic_ptx.py dyadic.ptx
ptxas -arch=sm_75 dyadic.ptx -o dyadic.cubin
# Exact included cubin used on physical device; idle SM75 device required:
python3 run_dyadic_cuda.py artifacts/dyadic-sm75/dyadic_sm75.cubin --synthetic
cc -std=c11 -Wall -Wextra -Werror interop/test_abi.c -o /tmp/test-dyadic-c && /tmp/test-dyadic-c
c++ -x c++ -std=c++17 -Wall -Wextra -Werror interop/test_abi.c -o /tmp/test-dyadic-cpp && /tmp/test-dyadic-cpp
rustc --edition=2024 --test interop/dyadic_cuda_abi.rs -o /tmp/test-dyadic-rust && /tmp/test-dyadic-rust
# With the exact Rattle/core/checked-logic configuration set in environment:
bash prove_dyadic_local.sh
```

See [the recorded test receipt](artifacts/dyadic-sm75/TEST-RECEIPT.json) for hashes and scope. The included cubin is generated output of this kernel, not NVIDIA's proprietary assembler binary.
