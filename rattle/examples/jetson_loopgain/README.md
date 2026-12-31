# Recurrent training on Jetson Orin

Five kernels implement the residual gate bounds, paired BF16 weights, gated update, mixing and per-token loss for a recurrent transformer. The same Rattle source targets the SM87 GPU in Jetson Orin. Its PTX emitter accepts the packed BF16 kernels for SM80, SM87 and SM90. It rejects them for SM70 and SM75. The compiler, GPU machine code and floating-point execution are outside the mathematical proofs.

## Verify a checkout

Run these commands from the repository root. The second command reads the AnTT library and needs a matching AnTT installation.

~~~sh
python3 -B rattle/examples/jetson_loopgain/check_release.py
python3 -B rattle/examples/jetson_loopgain/check_proof.py --lib antt/lib
~~~

Pass `--peer /path/to/another/checkout` to the first command to compare all three Jetson examples and their compiler files. An older checkout without a PTX compiler can check the source package and use the emitted PTX. The adjacent recurrent_training example contains programs with contracts over variable inputs and a separate row placement trial.

The AnTT check covers 54 declarations and exercises 12 incorrect variants. The model covers integer gate bounds, coverage of loop positions, ignore flags and serving choices. It does not certify final loss, model quality or all possible numerical inputs. In particular, a penalty for a larger loss cannot guarantee that extra passes always improve predictions.

## Exercise the kernels on Orin

Use a new output filename. This command requires a CUDA-enabled PyTorch build and a local CUDA assembler. It runs only on a compatible SM87 GPU.

~~~sh
python3 -B rattle/examples/jetson_loopgain/check_device.py \
  --ptx rattle/examples/jetson_loopgain/sm_87.ptx \
  --cubin /tmp/jetson_loopgain.sm87.cubin \
  --ptxas /usr/local/cuda/bin/ptxas
~~~

The host wrapper checks sizes, element types, packed alignment, bounds and device placement before dispatch. The device test checks finite and exceptional inputs, an untouched canary, the original FP32 bit patterns of healthy gates, and ignored targets. It also blocks 19 incorrect calls before dispatch. The assembler requires separate resource reports for the five kernels.

## Check the ARM64 programs

The two programs in cert_gates return constant status codes. Their scope is a single-threaded, input-free Linux ARM64 execution. The reports name the ARM64 compilation theorem. The generic upstream compilation flag is false. Neither program certifies a live model or a GPU kernel.

For an existing local build, the directory supplied below must contain cert_schedule and cert_serving, each with source.rt, Proof.antt, program and report.json from the reviewed build. Do not use a directory writable by untrusted users. The compiler outputs and executable files are excluded from this source package.

~~~sh
python3 -B rattle/examples/jetson_loopgain/test_gates.py /path/to/certificates
~~~

The test verifies both pinned reports, the six bound files and the ARM64 target before any program runs. It checks that modified and empty files, plus redirected files on Linux, fail. Add `--exercise` on Linux ARM64 to launch the two checked files and compare their exits with 31 and 1. If a rebuild changes the bytes, review the new source, proof and binary together before updating the report digests. A local checksum check cannot independently establish a new proof.
