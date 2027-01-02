# Reuse of packed QKV weights in SM75 training

This optional operator targets a 1,024-wide attention projection with FP32 hidden states and three contiguous FP16 parameter matrices. It uses the existing Rattle SM75 transposed QKV kernel. An independently owned FP32 allocation holds the packed projection for backward. A borrowed driver scratch buffer can be overwritten by an intervening layer.

For inputs X and vertically stacked weights W, forward computes Y = X Wᵀ. For the concatenated output gradients G, backward computes dX = G W and dW = Gᵀ X. It uses two matrix multiplications. The installed reference uses six in backward. The packed multiplications keep the same arithmetic count. Accumulation order changes and exact gradient agreement is not assumed. Only first-order differentiation is supported.

## Cost and evidence

Each live forward retains 12 MiB. For R rows and L live projections the modeled FP32 footprint B = 12,582,912 × (L + 1) + 12,288 × R counts the owned transposes, one dW and current G. It excludes inputs, outputs, FP16 gradients, workspaces and allocator overhead. At R = 1,024 and L = 12, B is 168 MiB. Retaining a stack still costs memory even when one operator fits.

The included GTX 1660 SUPER trial used 13 alternating pairs per shape with three synchronized forward/backward iterations per sample. The original version had separate backward projections. For 512 and 1,024 rows the median ratios were 1.22× and 1.22×. At 2,048 rows the ratio was 0.995×. All three forward outputs were identical in this trial. The maximum absolute hidden gradient difference was 1.90 × 10⁻⁷. The largest FP16 weight-gradient difference was 0.001953125. See [the raw paired results](sm75-results.json). These are single-operator measurements on one device. No trainer throughput or held-out accuracy gain is established.

## Reproduction

Use a Linux x86-64 verified Rattle cdylib toolchain with core_fma, checked_logic, host_logic, logic_profile.json, verdict.hashes and the rattle-cdylib binary. Set RATTLE_TOOLCHAIN to its root. Run with Python assertions enabled.

~~~sh
python3 verify.py
python3 controls.py
python3 controls.py --library build/libpolicy.so
~~~

The second command requires PyTorch. The third also runs the C-ABI decision controls. For a physical SM75 run, put the compatible installed rattle_vast_gpu_driver module and its matching verified CUBIN on the driver's search paths, then run python3 compare_gpu.py. The driver and binaries are deployment dependencies and are not redistributed. The GPU trial requires at least 6 GiB total device RAM for its process fraction setting.

The host proof covers packed offsets, FLOP and byte accounting and the decision rule. The caller supplies paired measurements, the available tensor budget and validation flags. A device and shape must pass at least nine pairs, at least 2% lower time at the adverse trimmed endpoints, and independent gradient, lifetime, headroom and held-out checks before dispatch. Keep dispatch disabled without those checks. The proof does not establish CUDA kernel behavior or the supplied flags. The compiler, linker, foreign ABI and caller remain trusted. Five invalid variations are expected to fail verification.

The experiment makes no changes to compiler defaults, stream capture or cuBLAS availability. It can coexist with the QKV dispatch governor.
