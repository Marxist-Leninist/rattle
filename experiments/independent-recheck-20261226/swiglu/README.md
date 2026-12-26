# Independent recheck: direct-SASS SwiGLU GPU kernel

One of three folders under `experiments/independent-recheck-20261226/`. The top-level README gives the
date, the scope and the licence note.

In this file "the verifier" is the single automated agent that did this recheck, alone, on one machine
("the test host"). "The authors" means whoever published the addition; the report does not say who they
are. All numbers are taken from the verifier's report without rounding. "Reproduced" always means
reproduced on the test host.

**This was a source-level recheck: no GPU, no lease, no device launch.** The test host has no GPU.
Every statement about the physical run is therefore re-read from the authors' receipt, not reproduced.

## What was checked

The addition is a fused SwiGLU / gated SiLU kernel written as direct NVIDIA sm_75 machine code (SASS)
with a full-program semantic theorem, built on an existing 13-mode proved emitter.

| Item | Commit | Branch |
|---|---|---|
| The kernel package: exactly 28 files added under `rattle/experiments/factored-training-e2e-20261226/gpu` | `a5cc919` (2026-12-26T09:11:19Z) | `experiments/factored-training-e2e-20261226` |
| The base emitter it extends (its published cubin manifest; the compiler pin) | `8320c3e803ed242f4a8eadffd26fbbf10d64704d` | (not recorded in the report) |

The branch head moved during the check (a5cc919, then d8a15f9, then 1241ca9); the gpu tree 9ad16da3 did
not change. The verifier fetched 63 public files (gpu 28, cpu 35); they are not copied here.
`results/pub_blobs.tsv` lists each path with its git blob SHA and size. The cubin, the proved `.so` and
the package `SHA256SUMS` are not in the public tree; the verifier compared against copies on the test
host.

## Result in brief

The byte-level and proof-statement claims hold; the scheduling and GPU claims rest on one re-read
receipt.

- **Reproduced.** The verifier's own re-emission from the public `.rt` gives the cubin SHA-256
  71ea1ddb…4c62 and all 13 baseline hashes; all 24 instruction words decode to the published nvdisasm
  tokens, and cubin words 0-20 equal the AnTT program; the kernel's AnTT theorem file passes the theorem
  stage and rejects 7 semantic faults the verifier planted. The verifier's float32 model matches the GPU
  receipt's fixed-case numbers (max abs exactly, max rel to one float32 step at x=-64) and the
  special-value table.
- **Weaker than stated.** The proof covers no scheduling. Control words 0x03fe24 and 0x03fe22 and five
  opcode/control pairings are new, and the theorem still passes with all 12 body control words and the
  store's set to zero; only the single GTX 1650 run tests them. The authors' three mutants exercise only
  the word-equality binding. Full-crate theorem, typing and verdict, timings and every GPU result are
  re-read, not reproduced.
- **Accuracy in the verifier's model.** Up to 62.5 ULP on `|x|<=80` (65 ULP down to -88.72), at most
  2.8 ULP for x>=0, no wrong sign; exact zero below x=-88.72 where the true value is still a normal
  float; inf or NaN when `x*gate` overflows.
- **Scope.** Backward pass and training use are unqualified and unclaimed. The 309,458,174-byte figure
  is wrong (309,894,001) and SHA256SUMS is not public.

## Claims

Verdict: confirmed, partly, contradicted, not reproduced, not checked.
Basis: *reproduced by the verifier* (rerun or recomputed on the test host); *re-read from the authors'
receipt* (the authors' own record was read, nothing was rerun); *inferred* (reasoned from files or
history); *not checked*. Where the adversarial review did not accept a verdict as given, the verdict
cell says so. The tag in brackets is the kind of claim, as the verifier classified it. In claim 21 the
published wording names a machine and a private path; they are given here as "the test host" and "the
retained toolchain snapshot".

| # | Claim | Verdict | Basis | Evidence |
|---|---|---|---|---|
| 1 | [hash] out/swiglu_sm75.cubin is 2,984 bytes with SHA-256 71ea1ddbe75a0188c35e076e8449efca0b2b499dd8b058fb86023004c8c74c62 | confirmed | reproduced by the verifier | own/emit_from_source.py re-emits the cubin from the published .rt text alone: 2,984 bytes, sha256 71ea1ddb…4c62. Same hash for the authors' out/swiglu_sm75.cubin, physical/out/swiglu.cubin and gpu_results.json. own/run_so.py: a copy of the authors' .so (sha 154055a5…) emits identical bytes. Published verify_encoding.py run on the verifier's cubins: rc 0, receipt byte-identical. The cubin is not in the public tree. |
| 2 | [hash] The 13 baseline modes stayed byte-identical (13 SHA-256 in out/build_receipt.json); mode 13 is still rejected | confirmed | reproduced by the verifier | diff of base src/rattle_gpu_full_isa_v2.rt against the published .rt: 74 appended lines, none removed or changed. The verifier's re-emission of modes 0-12 gives 13 sha256 equal to out/build_receipt.json, to the base cubin_manifest.json at commit 8320c3e and to the base out/cubins files (cmp_cubins.py: ALL OK). Authors' .so: self-test 13, 13 modes bitwise equal to the verifier's, mode 13 returns 0 and leaves the buffer untouched. |
| 3 | [hash] README table: rattle_gpu_swiglu.rt a0af45c9…b72d, SwiGLUSm75.antt f75793d0…4ddf, rattle_gpu_swiglu_proved.so 154055a5…9c36, compiler e3139e4e…67ae | confirmed | reproduced by the verifier | sha256sum: the two public files match the table. The .so and compiler are not public; the authors' out/rattle_gpu_swiglu_proved.so and both compiler copies match. All 63 fetched blobs match their git blob SHA-1. 25 of 28 gpu files equal a file in the authors' working folder (9 under another name); 3 exist only in the retained package. gpu tree 9ad16da3 is unchanged at heads d8a15f9 and 1241ca9. |
| 4 | [hash] Manifests: SHA256SUMS binds every retained package file; retention receipts; dependency manifest with 3,134 checked-logic hashes; toolchain receipt sha c981f8f6…, toolchain SHA256SUMS sha a786a344… | confirmed | reproduced by the verifier | Retained package (on the test host, not public): sha256sum -c 443/443 OK, only SHA256SUMS itself outside it; 28/28 public files match it; allowlist equals the public set. Toolchain snapshot: 4,974/4,974 OK, both manifest hashes match, 3,134 logic and 12 core hashes match, verdict.hashes and profile hashes match. The package SHA256SUMS is not in the public tree. |
| 5 | [hash] Retained toolchain holds 4,973 files and 309,458,174 bytes before manifests | contradicted | reproduced by the verifier | File count 4,973 is right. Their sizes sum to 309,894,001 bytes (chk_bytes.py over the receipt's own file list; find -printf %s agrees), 435,827 more than stated. The snapshot's retention_receipt.json names the figure estimated_bytes; the README states it as a fact. |
| 6 | [software] Instruction words: 12-word body computing mul(x,a), MUFU.EX2, add b, MUFU.RCP, mul(x,gate), final mul; ABI `(out*, x*, gate*, a, b, n)`; nvdisasm listing | confirmed (review: not independent, the verifier's decoder uses the base emitter's field layout against the authors' listing) | reproduced by the verifier | own/decode.py: 24 .text words decoded with the base field layout; 24/24 equal the published nvdisasm tokens. own/fullprog.py: cubin words 0-20 equal AnTT full_prog_ctrl 262127 body_swiglu. Operands c[0x160], c[0x168], c[0x170], c[0x178], c[0x17c], c[0x180] give the stated ABI. All 15 opcode words are among the base's 25; no new predicate, MUFU function, loop or in-loop store. nvdisasm not rerun: none on the test host. |
| 7 | [not proved] Explicit scoreboarding controls protect the dependent operations | partly | inferred | 0x03fe24 (MUFU.EX2) and 0x03fe22 (MUFU.RCP) occur in none of the 13 base cubins; 0x03ffef on IMAD.WIDE, FMUL-cbank, FADD-cbank and STG and 0x008fc8 on FMUL-reg are new pairings (base: 0x03ffef only on the mode-12 FFMA). The model never reads hi bits 40-63: the verifier's cases c1/c2 (wait masks removed; all body control words and the store's set to 0) still pass the theorem. The verifier's static check (unofficial field layout) finds each LDG/MUFU result awaited. Only the GPU run tests this. |
| 8 | [proved] In-bounds theorem (20 steps; halted, one write, no out-of-bounds fault, index = tid, exact FP32/SFU composition) and out-of-bounds theorem (tid >= n: halted, no write), for any SfuSpec | confirmed (review: theorem stage only, in a stub crate; the model ignores FTZ bits, so "exact FP32" is model-relative) | reproduced by the verifier | proof/driver.sh through gated.sh with the retained toolchain, a stub crate named rattle_gpu_full_isa_elf and the 5 published spec files: p0_published rc 0, out.theorem 938,635 bytes, 9 s. Seven semantic faults planted in the AnTT file: rc 1, no theorem (6 fail at the out_mem component, 1 at the run equation). Theorem stage only; typing and verdict not run. own/emu.py: in-bounds threads halt after exactly 20 steps with one store, the others after 6 with none. |
| 9 | [proved] Final build: bodies, object -O3 --no-fallback, imports --library, shared image, theorem, typing, verdict -O3 --no-fallback each returned zero; no --unproved, fallback or new global axiom | not reproduced | re-read from the authors' receipt | out/build_receipt.json: 7 stages rc 0 (theorem 35.2 s, typing 2.8 s, verdict 6.7 s), source sha a0af45c9, compiler sha e3139e4e; commands are six rattle-cdylib calls and one cc -shared, with --no-fallback and no --unproved. .so.axioms differs from the base emitter's only by the added swiglu export; the three base model files are byte-identical to the base. Not rerun: it needs the whole emitter crate. |
| 10 | [proved] Three source-level mutants (EX2 to LG2, RCP to RSQ, gate operand to x) were rejected during theorem construction without a theorem artifact | not reproduced | re-read from the authors' receipt | out/proof_mutants.json: rc 1, theorem_emitted false, three times; the verifier reproduced the three mutant source sha256 from the public .rt. All three stderr files fail at Lib.antt:102, the grind_qf goal that the emitted words equal body_swiglu (e.g. top_word-8 …893440 vs …892416), not inside the semantic theorem; any changed word, even a scheduling bit, would be rejected the same way. Not rerun (needs the full crate). |
| 11 | [software] put_verified_swiglu proves only output position/length; the byte binding is the separate verify_encoding.py check | confirmed | reproduced by the verifier | Published .rt: put_verified_swiglu ensures result ≡ 1952 and rattle_emit_sm75_swiglu_cubin ensures result ≡ 2984, nothing about buffer contents. The verifier reran the published verify_encoding.py on its own independently emitted swiglu and mode0 cubins: rc 0 and an encoding_receipt.json byte-identical to the published one. |
| 12 | [GPU] Final device run 2026-12-26 08:59:50 UTC on a GTX 1650 (sm_75), PyTorch 2.14.1+cu132, CUDA 13.2; no new GPU rented, lease released | not reproduced | re-read from the authors' receipt | out/gpu_results.json: device 'NVIDIA GeForce GTX 1650', capability [7,5], torch 2.14.1+cu132, cuda 13.2, timestamp 2026-12-26T08:59:50Z, 25 s after the verdict stage finished (build files 08:58:38-08:59:25). No driver version, GPU id or host name is recorded anywhere. The test host has no GPU; the verifier launched nothing and read no lease record. The base emitter's own receipt was on a GTX 1660 SUPER. |
| 13 | [GPU] Correctness suite passed 52 cases and 221,923 values: seeds 417, 991, 20261226; 16 sizes 1..65,537 with an extra block and output canaries; four fixed cases x from -80 to +80 with gates -3, 0, 1, 3 | not reproduced | re-read from the authors' receipt | Receipt: 48 random records (3 seeds x 16 sizes, 221,859 values, guards_ok true) plus 4 fixed (64 values) = 52 cases, 221,923 values. Forward pass only, block size 256 only. Tolerance test against FP64 (atol 3e-7, rtol 8e-6 or 1e-5); bit-level only against the three-kernel composition. The timing phase checked 1,380,352 more values the same way. The atol makes the pass test vacuous for `\|ref\| < 3e-7`: 8 of the 16 fixed points per gate. |
| 14 | [GPU vs software reference] Largest observed absolute error 1.9830712062685052e-05 and relative error 1.7087899073334514e-06 against the FP64 reference | partly (review: the headline errors only fall within a model's range; the fixed-case match needed one output nudged) | reproduced by the verifier | own/analyze.py, same 16 fixed inputs: model max_abs equals the receipt to 17 digits (4.1223074731533416e-08; 1.2366922419460025e-07). Model max_rel 8.5576e-07 / 8.3074e-07 vs published 7.8071e-07 / 7.3067e-07; identical once the x=-64 output moves one float32 step (analyze3.py). Random: 30 model trials of 221,859 values give max_abs 1.18e-05..2.11e-05, max_rel 1.63e-06..1.78e-06; published values lie inside. CUDA random streams not replicated. |
| 15 | [GPU] All random outputs numerically equal to the existing three-kernel Rattle composition; one signed-zero bit difference recorded | partly | inferred | Receipt has only random_bit_mismatches_vs_existing_rattle = 1, no element or value. The verifier's model of base modes 4, 1, 7 as launched: fused and composition are bitwise equal on 221,859 samples; bits differ only when `x*gate` is an exact zero of negative sign (fused -0, composition +0), and values differ for subnormal results because the composition's multiplies are .FTZ. Harness v2 reordered the composition to `(x*z)*rcp`. |
| 16 | [GPU] Bitwise deterministic across 128 repeated launches of the fixed input case | not reproduced | re-read from the authors' receipt | verify_gpu.py: one launch, clone, 128 further launches into the same buffer, then one comparison of the final buffer with the clone; intermediate launches are overwritten unseen. Receipt field deterministic_128_repeats is a literal true written after the assert. Not rerun. |
| 17 | [software + GPU] Ten invalid launch conditions rejected; a wrong-gate cubin mutant was executed and detected | partly | reproduced by the verifier | own/run_so.py on a copy of the authors' .so: the valid launch returns 1 and all 10 invalid ones return 0 (CPU-side predicate, reproduced). The wrong-gate mutant ran only on their GPU (receipt literal true); the verifier's emulator detects the same byte patch (insn 16, rs2 4 to 2): 257 of 257 outputs differ. |
| 18 | [GPU] Special values with gate=1: NaN gives NaN, +Inf gives +Inf, -Inf gives NaN, -1000 gives -0.0, +1000 gives +1000.0 | partly | reproduced by the verifier | own/model.py returns [nan, inf, nan, -0.0, 1000.0] for x = NaN, +Inf, -Inf, -1000, +1000 with gate 1, identical to special_observed_outputs in the receipt. The hardware observation itself was not rerun. |
| 19 | [GPU] Timing: fused 1.4480 / 3.6605 / 22.6070 / 85.9520 µs; combined index 100 / 53.9687 / 30.1667; 3.315x over the Rattle composition, 1.853x over PyTorch eager | not reproduced | re-read from the authors' receipt | own/misc_checks.py from out/gpu_results.json: each median equals the median of its 7 trials and the README table; geometric means 10.0740, 33.3945, 18.6664 µs give 3.3149x and 1.8529x, index 30.1667 and 53.9687. One device, one run, PyTorch arm is eager; nothing rerun. |
| 20 | [hash] Compiler source pinned to fork commit 8320c3e803ed242f4a8eadffd26fbbf10d64704d; checkout clean | not checked (review: the evidence says "consistent with history", but the binary (13:32:54Z) predates the only compiler-source commit (13:44:17Z)) | inferred | gh api: commit 8320c3e exists (2026-12-25T20:23:51Z) and changes 12 experiment files only. Compiler binary mtime 2026-12-25 13:32:54Z; the only compiler-source commit in the window is 34da19e (13:44:17Z), the 11 commits after it touch experiments/ only. So the pin is consistent with history, but the compiler was not rebuilt and the verifier ran no git. |
| 21 | [staged] Reproduction on the test host: source gpu-build-env.sh of the retained toolchain snapshot, then build_swiglu.py, verify_encoding.py, proof_mutants.py | partly | reproduced by the verifier | Eleven gated theorem runs used the retained compiler, core_fma, logic_profile.json (41 dirs), checked_logic and verdict.hashes without any path outside the snapshot; afterwards sha256sum -c still gave 4,974 OK and no file newer than 09:30. build_swiglu.py and proof_mutants.py were not run; verify_encoding.py was. |
| 22 | [staged] Published as an additive commit to experiments/factored-training-e2e-20261226 in the public and private forks; an activation-kernel qualification, not an end-to-end training result | partly | reproduced by the verifier | gh api: commit a5cc919 (2026-12-26T09:11:19Z) adds exactly 28 files under rattle/experiments/factored-training-e2e-20261226/gpu and modifies none. Private fork not checked. The package has no backward-pass kernel, gradient check or training run, and the README claims none. |

## The verifier's own oracle

Three pieces, none using the authors' code. (The adversarial review qualifies this: the re-emitter
transcribes the authors' emitter, and the 62.5 ULP figure is a model.)

1. **Re-emitter** (`oracle/own/emit_from_source.py`): a Python transcription of the emitter layout
   driven only by the published `.rt` text. 14 cubins, 14 of 14 SHA-256 equal to the published values.

2. **Concrete emulator** (`oracle/own/emu.py`) of the 15 opcode words, run on the cubin bytes with
   64-bit addresses (x base crossing 2^32), register-pair IMAD.WIDE and canaries. 18 launch shapes,
   block sizes 32 to 1024, sizes 1 to 65,537, one extra block each: 100,256 thread executions,
   93,981 elements, 0 mismatches against piece 3, 0 canary hits, exactly one store per in-bounds thread.

3. **NumPy float32 model** (`oracle/own/model.py`) of the six FP steps against `gate*x/(1+exp(-x))` in
   float64, about 21 million inputs: 2,000,001-point sweep of [-112,112], 400,000 uniform in
   [-100,100], 30 x 221,859 in the authors' distribution, 600,000 random bit patterns, a 507-point grid
   of zeros, denormals, extremes, infinities and NaN, the 64 fixed cases, and dense sweeps for five
   gates. The kernel has no FFMA. Multiply and add are done in float64 and rounded once, which is an
   exact single rounding for float32 operands. EX2 and RCP are modelled as correctly rounded; 200-bit
   mpmath on 20,000 points found 0 differences. Real MUFU is not correctly rounded: the receipt implies
   one step off at x=-64. For the composition model the verifier wrote an exact fma; plain float64
   `a*b+c` is not a single rounding, e.g. fma(4097,4097,2^-40) gives 16785410 against 16785408.

Results of the model:

- alpha = -1.4426950216293335, as published.
- Maximum error: 62.5 ULP on `|x|<=80`, about 65 ULP down to x=-88.72, at most 2.8 ULP for x>=0.
  Relative error up to 3.8e-06, 99.9% correlated with the rounding of `x*a`.
- With EX2 off by up to 2 ULP and RCP by 1 ULP the `|x|<=80` maximum stays between 58 and 66 ULP.
- Wrong sign: none in any run.
- Exact zero output for x <= -88.72284 (x <= -87.3366 if the SFU flushes subnormals) while the true
  value is a normal float32 down to x = -91.86, up to 2.6e-37 times gate.
- Non-finite output with finite inputs only when `x*gate` overflows float32: x=-20, gate=3.4e38 gives
  -inf (true -1.4e31); x=-90, same gate, gives NaN (true -25.1). x=-inf gives NaN.
- FTZ variants are bitwise identical to the IEEE model on `|x|<=80`.

## Planted faults and outcomes

Prover level: 10 edits of the published SwiGLUSm75.antt, each one gated spec-only theorem run
(`faults/proof/driver.log`).

| Case | Edit | Outcome |
|---|---|---|
| m_a | body MUFU.EX2 changed to LG2 | rejected, rc 1, no theorem emitted |
| m_b | body MUFU.RCP changed to RSQ | rejected, rc 1, no theorem emitted |
| m_c | body gate operand changed to x | rejected, rc 1, no theorem emitted |
| m_d | spec uses sfu.rsq instead of sfu.rcp | rejected, rc 1, no theorem emitted |
| m_e | gate loaded through the x pointer | rejected, rc 1, no theorem emitted |
| m_f | output pointer bound to the x buffer | rejected, rc 1, no theorem emitted |
| m_g | final FMUL writes R10 instead of R9 | rejected, rc 1, no theorem emitted |
| c1 | all wait masks removed from the body control words | accepted, rc 0, theorem emitted |
| c2 | all 12 body control words and the store's control word set to 0 | accepted, rc 0, theorem emitted |
| c3 | the FADD .FTZ bit and the FMUL flag bits cleared | accepted, rc 0, theorem emitted |

Rejected: 7 of 7 semantic faults. Accepted, as the verifier predicted from reading the model: 3 of 3.
These three show the theorem does not constrain scheduling or modifier bits.

Byte level: patched copies of the verifier's own cubin run through its emulator and NumPy model
(`faults/own/emu_mutants.out`).

- Detected, 11 of 11: EX2 to LG2, RCP to RSQ, gate to x (the authors' GPU mutant), bounds guard
  `@P0 EXIT` to NOP, bound c[0x180] to c[0x178], STG value R9 to R8, output pointer to the x buffer,
  stride 4 to 8, `+b` to `+a`, `*a` to `*b`, final FMUL destination. The unmodified control was not
  flagged.
- Not detected, as expected for an atomic-instruction oracle, 2 of 2: the superseded register schedule
  found in the authors' working folder (FMUL R0,R2,R4 then FMUL R9,R0,R9) and all 24 control words
  zeroed.

The exact edits are in `faults/proof/make_cases2.py` and `faults/own/emu_mutants.py`.

## Wording that claims more than the evidence shows

| Published wording | What the evidence shows |
|---|---|
| "three proof-negative controls" | All three fail at the word-equality goal in Lib.antt:102, so they show the emitter is bound to the AnTT word list, not that the theorem tells EX2 from LG2. Any one-bit change to an emitted word would be rejected the same way. |
| "Explicit scoreboarding controls protect the dependent operations" | Stated as fact in the implementation section; nothing proves it. The later scope paragraph does say scheduling is unproved. The working folder shows a superseded candidate that the model cannot tell from the published one. |
| "bitwise deterministic across 128 repeated launches" | The harness compares only the first output with the buffer after the last launch. |
| "largest observed relative error" | Computed with a 1e-30 floor on the denominator, which hides the x=-80 point (`\|ref\|` about 1.4e-33), and the pass test's atol of 3e-7 cannot fail for 8 of the 16 fixed points per gate. The README states neither. |
| "One signed-zero bit difference was recorded" | The receipt records a count of 1 and nothing else; "signed-zero" is an inference. |
| "numerically equal to the existing three-kernel Rattle composition" | The composition order was changed between harness versions to mirror the fused kernel; this is visible only in the working folder. |
| "309,458,174 bytes before manifests" | It is an estimate; the files total 309,894,001 bytes. |
| "SHA256SUMS binds every retained package file"; "retention_receipt.json checks" the artifacts | True of the private package, but the file is not published, so the public copy has no manifest. The retention receipt only records hashes. |
| "independent byte checks" | verify_encoding.py is the authors' own script. |
| Receipt fields arithmetic_mutant_detected, deterministic_128_repeats, all_arms_correctness_eligible and guards_ok | They are literals written after an assert, not measured values. |

## What could not be checked

- No GPU and no lease: nothing physical was rerun. Device, timing, determinism, canaries and the
  wrong-gate mutant are re-read only. No driver version is recorded in any receipt.
- No nvdisasm or cuobjdump was found on the test host, so the disassembler was not rerun. The published
  listing has no hex or control codes, so the control words have no disassembler evidence at all.
- Full-crate theorem, typing and verdict and the authors' three `.rt` mutants were not rerun, because
  that regenerates the whole emitter. The verifier checked only the separate SwiGLUSm75.antt file, at
  the theorem stage, in a stub crate; it did not run typing or verdict on the stub.
- The cubin and the `.so` are not in the public tree. The verifier compared against the authors' local
  copies, re-emitted the cubin itself, and loaded a copy of the authors' `.so` on the CPU through
  ctypes.
- CUDA random streams could not be replicated, so the random-case parity numbers are compared only at
  distribution level.
- The control-field layout behind the verifier's scoreboard check is the public reverse-engineered one,
  not an NVIDIA document.
- The branch head moved during the check (a5cc919, then d8a15f9, then 1241ca9); the gpu tree 9ad16da3
  did not change. GitHub's recursive tree listing was truncated, so the verifier listed the gpu subtree
  and the commit's file list directly.
- The private fork, the lease release and "checkout was clean" could not be checked.
- `pub/rd_receipt.py` in the verifier's working folder is its own helper written there by mistake, not
  a fetched file; the verifier could not take it out again.
- The gate opened every time: 11 gated runs, no exit 75.

## Limits of this recheck

These come from the adversarial review of the three rechecks (a reviewer that saw only the reports).

- **One machine, without a GPU.** GPU behaviour and the published speedups (3.315x and 1.853x) rest on
  one unrepeated run on a GTX 1650 that the receipts do not identify further. Nothing here repeats it.
- **The verifier's own stub crate.** The kernel theorem passes the theorem stage in a stub crate of the
  verifier's, not in the authors' emitter crate; typing and verdict were not run on it. Its model
  ignores FTZ bits (case c3), so "exact FP32" is model-relative.
- **Compiler build used.** The eleven gated theorem runs used the compiler of the retained toolchain
  snapshot; the report says both compiler copies on the test host match the published e3139e4e…67ae.
  The full-crate build was not rerun.
- **Reproduced.** The cubin and the 13 baseline hashes by re-emission; the byte total is wrong
  (309,894,001); the words match the listing and the AnTT program; the kernel theorem passes the theorem
  stage in a stub crate; 7 semantic faults rejected.
- **Only re-read.** Every GPU fact (device, 52 cases, determinism, timings), the full-crate build, the
  authors' three mutants.
- **Unchecked.** The scheduling words, nvdisasm, the compiler pin, the private fork.
- **Not as independent as labelled.** The verifier's decoder uses the base emitter's field layout
  against the authors' listing. The re-emitter transcribes the authors' emitter. The 62.5 ULP figure is
  a model. For claim 14 the headline errors only fall within a model's range, and the fixed-case match
  needed one output nudged. For claim 20 the binary (13:32:54Z) predates the only compiler-source commit
  (13:44:17Z).
- **Scheduling.** The proof ignores scheduling: zeroed control words still prove. "Three proof-negative
  controls" and "deterministic across 128 launches" overstate. The cubin, the `.so` and the manifest are
  not public.
- **Single verifier, same prover.** The recheck is single-author and shares the authors' prover.

Next check suggested by the review: rerun the GPU suite on another sm_75 card, comparing every launch,
with a zeroed-control-word cubin as negative control.

## Files in this folder

Paths below the three subfolders keep the names of the verifier's working folder. The Python scripts
use paths relative to that folder: `own/` for the verifier's programs and outputs, `pub/gpu/` for the
fetched public files (not included). Two other inputs are not included either: `base_pub/` (two files
fetched from the base emitter's publication; `cmp_cubins.py` reads its cubin manifest) and
`perm_SHA256SUMS.txt` (a listing of the retained, non-public package, SHA-256 and path of each file,
which `chk_manifest.py` reads). Host paths were replaced while copying: `<work>` (the verifier's working
folder), `<retained-toolchain>` (the retained toolchain snapshot), `<retained-package>` (the retained,
non-public package), `<authors-work>` (the authors' working folder), `<base-emitter-work>` (the base
emitter's working folder), `<logic-profile>` (the folder of a logic profile). Scripts therefore need
these filled in before they run.

### `oracle/` - the verifier's programs

| Path | Content |
|---|---|
| `own/emit_from_source.py` | The re-emitter. Arguments: the published `.rt` file and an output folder. Writes the cubins and `own_emit.json`. |
| `own/decode.py` | Decodes the instruction words; compares with the AnTT word list and the published nvdisasm listing; looks for control words and pairings not present in the base modes; static scoreboard check. |
| `own/fullprog.py` | AnTT full program against the cubin words. |
| `own/model.py` | The float32 model of the kernel, an exact fma, and the model of the three-kernel composition. |
| `own/analyze.py`, `own/analyze2.py`, `own/analyze3.py` | Accuracy analysis of the model; mpmath validation and FTZ variants; which one-step change reproduces the published fixed-case numbers. |
| `own/emu.py` | The concrete emulator, run on cubin bytes. |
| `own/run_so.py` | Loads a copy of the authors' `.so` on the CPU through ctypes: emission, self-test, launch predicate. |
| `own/misc_checks.py` | Recomputes mutant source hashes, timing medians, geometric means and README numbers from the published receipts. |
| `proof/stub.rt`, `proof/StubLib.antt`, `proof/driver.sh` | The stub crate and the gated driver of the spec-only theorem runs. |
| `blobcheck.py`, `chk_bytes.py`, `chk_dep.py`, `chk_manifest.py`, `cmp_cubins.py` | Hash and manifest checks: git blob SHAs of the fetched files; byte total of the retained toolchain; dependency manifest; package manifest against the public files; cubin hashes against receipts and local copies. Several read material that is not public. |
| `gated.sh` | The gate every compiler run went through: one run at a time, waits while another compiler is running, needs free memory, caps the address space, single thread. |

### `faults/` - planted faults, their edits and results

| Path | Content |
|---|---|
| `proof/make_cases2.py`, `proof/cases.json` | Generator and manifest of the AnTT-level cases: expected outcome, SHA-256 and number of changed lines. The working folder also holds `make_cases.py`, which differs in one assertion and is not included. |
| `proof/driver.log` | Exit code of each case, whether a theorem was emitted, start and end time. It also lists the unedited case `p0_published`. |
| `proof/CASE/gate.log`, `rc.txt`, `emitted.txt` | Compiler log, exit code and emitted flag of each edited case. |
| `own/emu_mutants.py`, `own/emu_mutants.out` | The byte-level patches and what the emulator and model made of each. |

### `results/` - result tables and short logs

| Path | Content |
|---|---|
| `own/own_emit.json` | SHA-256 of the re-emitted cubins. |
| `own/emu.out`, `own/emu_results.json` | The emulator runs, one line per launch shape. |
| `own/analyze.out`, `own/analyze2.out`, `own/model_results.json` | The model accuracy analysis. |
| `own/venc/run.out` | Output of the published `verify_encoding.py` rerun on the verifier's cubins. |
| `proof/p0_published/gate.log`, `rc.txt`, `emitted.txt` | The theorem run on the unedited published AnTT file. |
| `pub_blobs.tsv` | The fetched public files: path, git blob SHA, size. |
| `commit_a5cc919_files.tsv` | The file list of the commit. |
| `pin_history.tsv` | Commit, time and subject of the commits used for the compiler-pin check (claim 20). |

The outputs of `decode.py`, `fullprog.py`, `run_so.py`, `misc_checks.py`, `analyze3.py` and of the hash
checks were not saved to files; their results are recorded in the report only. No binary and no
generated proof artifact is included: the cubins can be re-emitted with `emit_from_source.py` from the
published `.rt`.
