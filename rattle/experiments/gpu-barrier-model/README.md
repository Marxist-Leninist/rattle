# One block, one barrier, four values

This experiment is an isolated **model check plus physical execution test**; it is not a verified GPU backend, a verified PTX compiler, or a proof of NVIDIA hardware or its driver.

- `barrier_reduce.rt` and `barrier_reduce.antt`: Rattle theorem and typing checks for the integer result after all four modeled publications, with closed behavior when incomplete. Four unsigned 32-bit values are summed in 64 bits. A mutant returning a valid sum for an incomplete publication was rejected.
- `sum.ptx`: handwritten PTX 6.4 for sm_70 or newer. Launch one block of 128 x 1 x 1 threads. Four producers in distinct warps write disjoint slots. Every thread reaches the same unconditional block barrier. Lane zero reads all slots and writes one 64-bit sum. The two input/output buffers must be valid and nonoverlapping.
- `trace_ptx.py`: bounded symbolic interpreter for this specific PTX subset. It checked all 128 lane paths, the four unique stores before the barrier, and one symbolic result that contains every input exactly once. Removing the barrier caused rejection. This checker itself is not formally verified and assumes the documented [NVIDIA shared-memory/barrier semantics](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html).
- `test_gpu.py`: real CUDA Driver API experiment on Linux. On a GTX 1660 Super the driver loaded the exact PTX, and 128 deterministic input vectors, including four maximal values, matched the CPU sum. CUDA JIT output was not verified.

```sh
python3 trace_ptx.py sum.ptx
CUDA_CACHE_DISABLE=1 python3 test_gpu.py
```

The Rattle checker ran in theorem and typing modes with checked core inputs from the fork's existing verification toolchain. The exact artifact digests below identify that run, not a theorem about the separately handwritten PTX.

| Artifact | SHA-256 |
| --- | --- |
| Rattle theorem object | `794e83090bfae62b996b760a5e27122ee2ca0a560b0b4b8d51566b4f60b956c0` |
| Rattle typing object | `290eae864969dc61bc27a6befc2647b1f395dcfcf892dd136f2ae81b7857e53b` |
| PTX | `d04932bd96b7b1c1c26443c424459052217b9af4d800c75a3f58eb029ca98175` |

The next proof obligation is a machine-checked refinement from a precise PTX subset to the abstract Rattle state model under valid launch and memory assumptions. No Windows execution was tested.
