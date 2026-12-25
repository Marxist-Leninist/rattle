---
license: other
license_name: Apache-2.0 experiment source; see NOTICE for dataset and weights scope
datasets:
- Salesforce/wikitext
tags:
- rattle
- diffusionblocks
- language-modeling
- research
- safetensors
---

# Rattle DiffusionBlocks GPU study — K4

A **real GTX 1650 GPU experiment**, 24 completed runs across three seeds,
four architectures and two matched protocols. This is a tiny causal
next-byte language model study: 25,792–50,752 trainable parameters, not a
chatbot, a general intelligence benchmark, or a faithful full-size Huginn
reproduction. All arms used the same public WikiText-2 original document
splits, UTF-8 byte vocabulary 256, context 32, batch 2, four heads, and
seed set 6201/6202/6203.

## Results

Mean across three seeds, test bits per byte (lower is better), **measured
training-only elapsed seconds** (setup, validation, final held-out and
generation excluded). Actual GPU results; no synthetic speed estimate.

| Equal target bytes (160 updates, 10,240 bytes) | Params | Test bpb | Training s | Index |
|---|---:|---:|---:|---:|
| Standard transformer W32/FF64, four distinct blocks | 50,752 | 5.239680 | 6.3505 | 100.00 |
| Tied recurrent BPTT K4 W32/FF64 | 25,792 | 5.331953 | 6.2969 | 97.42 |
| One-pass local diffusion K4 W32/FF64 | 25,792 | 6.925618 | 3.2665 | 75.45 |
| Parameter-matched standard W20/FF51 | 25,800 | 5.971155 | 6.3187 | 73.76 |

| Equal modeled matrix FLOP budget (~3.02G; different update counts) | Updates | Target bytes | Test bpb | Training s | Index |
|---|---:|---:|---:|---:|---:|
| Standard | 160 | 10,240 | 5.239680 | 6.2855 | 100.00 |
| Tied BPTT | 73 | 4,672 | 6.692961 | 2.9855 | 99.73 |
| One-pass local diffusion | 240 | 15,360 | 6.229601 | 4.7079 | 85.73 |
| Parameter-matched standard | 317 | 20,288 | 4.949237 | 12.6148 | 55.07 |

The local objective does one shared block pass instead of four tied
passes per training update. In the equal-token experiment this reduced
training time versus tied BPTT (about 1.93x faster), but **quality was
worse**. At the equal modeled matrix FLOP budget it improved test bpb
over tied BPTT, but took more measured training seconds and did not
beat either standard baseline on test bpb. Modeled FLOPs count matrix
projection/dense attention forward/backward MACs ×2, exclude scalar
ops/optimizer/etc., and are not hardware FLOP measurements. Allocated
VRAM in the tiny models was about 65–66 MiB; the board peak observed
was 196 MiB, not a measured fourfold reduction.

### The index

Raw index = (8 − test bpb) / actual training-only seconds. Eight bpb
is the uniform-byte baseline; this measures a specific loss improvement
per measured training second, **not general intelligence**, accuracy,
calibration or actual total wall-clock efficiency. Per-seed scores
are normalized against the best arm in that seed and protocol;
the table aggregates raw scores across three seeds then normalizes
the group leader to 100. Equal-token comparisons have the same update
count. Equal-modeled-FLOP comparisons deliberately have different
update counts and are ranked separately; do not compare normalized scores
across protocols. Run `python code/rank.py` to reconstruct both CSVs.
The generation smoke uses independent target-free greedy continuations;
repetition is frequent and quality is not practical.

## Source, data, weights, reproduction

- `code/`: exact measured V4 model, training, native CUDA Driver ctypes
  bindings, qualification harness, actual Rattle-emitted seven-kernel PTX
  and Rattle source emitter. The portable shell runner and emitter build
  verifier replace only private machine paths / source receipt path;
  historical original manifests remain in `receipts/`.
- `weights/`: 24 weights-only **safetensors**, including all standard,
  tied, local and parameter-matched baseline seeds in both protocols.
  Each is an exact CPU tensor export of the original independently
  checksum-verified checkpoint, using PyTorch weights-only loader; no
  optimizer, RNG, pickle, model secrets or raw corpus. `receipts/WEIGHTS.json`
  records original checkpoint SHA/size, safe file SHA/size, tensor hashes
  and parameter count; each safe file was independently reloaded and
  matched tensor-for-tensor, including an independent causal-mask check.
  These are inference weights, not exact training-resume checkpoints.
- `results/`: 24 original per-arm JSON summaries with original checkpoint
  hashes and raw timings, 24 logs, index-per-seed.csv, index-summary.csv.
  Original off-node receipt manifests include the private optimizer-bearing
  checkpoint identities without redistributing those original files.
- `data/manifest.json`: exact reconstructed corpus SHA/document offsets
  and digests only. Raw WikiText text is not redistributed.
- `receipts/`: measured qualification logs, checkpoint next-step
  parity receipt and original hashes, scope notes. See NOTICE for
  attribution and dataset licensing.

Reproduction (Linux, supported NVIDIA CUDA hardware, Python3 with
PyTorch, PyArrow, safetensors; actual device was GTX1650 sm75,
CUDA driver 595.91.07, PyTorch 2.14.1+cu132). The original run used
one GPU, deterministic algorithms enabled, no TF32, single CPU
thread and AdamW lr3e-4/weight decay.01. Admission guards are intentionally
conservative and may reject a smaller host.

```bash
cd code
python download_wikitext.py --out ./wikitext-exact
export DB_DATA="$(pwd)/wikitext-exact/data"
python qualify.py
# Required GPU qualification before actual training; no CPU fallback.
# Run each protocol/seed separately; the runner preserves non-overwrite checks.
bash run_matched.sh tokens 6201 160
bash run_matched.sh tokens 6202 160
bash run_matched.sh tokens 6203 160
bash run_matched.sh compute 6201 160
bash run_matched.sh compute 6202 160
bash run_matched.sh compute 6203 160
# Use inference weights without reconstructing the optimizer:
python infer.py --weights ../weights/tokens-standard-6201.safetensors --prompt "The history of " --new-bytes 32
```

The supplied PTX is byte-identical to the native emitter output.
Re-emitting uses `emit_build.sh` with an independently verified matching
Rattle/native core toolchain via DB_RATTLE_ROOT (compiler and core binaries
not included). The emitter object compiled with O3/no-fallback; its
native shared link used --unproved. Runtime Python uses actual CUDA Driver
launches on Torch's current stream. The convenience inference CLI is a
new source-only wrapper, syntax/metadata validated but not separately
run on GPU in this release; the underlying target-free generation was
actually executed in all 24 training runs.

## What was fixed, and what remains unproved

The experiment independently maps the descending Euler schedule
`r=sigma_next/sigma; z_next=r*z+(1-r)*D(x,z,sigma)`; with oracle
D=clean it yields the next residual sigma_next*epsilon. The causal
two-stream mask never lets a future clean byte or another noisy
row leak into the current prediction. Denoiser training uses truncated
EDM lognormal (-1.2,1.2), sigma in [.002,80], sigma_data=.5,
fixed synthetic token codebook and time-conditioning; it is a small
adaptation to the DiffusionBlocks paper, not its full architecture.
Diffusion predictive bpb is the finite **four-draw** probability mixture
NLL, not an exact marginal likelihood.

Actual problems corrected before timed training:
1. CUDA primary context explicitly established on the Torch thread and
   pushed/popped on autograd callback threads when necessary, avoiding
   invalid context launches while keeping tensors device-resident.
2. The original deterministic cross-entropy CUDA reduction failed on
   the selected kernel. V4 switched to per-example reduction='none'
   followed by explicit mean; determinism stayed enabled. All three
   graph losses matched independent reference with maximal observed
   gradient difference 1.1921e-7. Four FP64 projection shapes,
   affine blend, Euler, 69,688 mask entries and six no-write invalid
   controls passed. A one-step native checkpoint save/reload restored
   exact next-step state (receipt).
3. K4 local denoising objective learns more slowly in held-out quality
   than full BPTT at equal updates. This negative result is retained;
   equal modeled compute is not equal measured wall clock.

Native/PTX scope: projection forward/backward, affine/noise blending,
mask, Euler. PyTorch still performs embeddings, normalization, attention
matmul/softmax, CE, optimizer, autograd orchestration, RNG and storage.
Actual separate Rattle scalar shape/index/mask/Euler theorem and MIR
were accepted on the GPU study machine with false causal/Euler controls
rejected (hash receipts, not a full compiler proof); original proof
artifacts are not bundled here. Floating point operation semantics,
whole-graph numerical composition, compiler/core/link and foreign ABI
are not all proved. The training graph is not wholly implemented in
Rattle. See `receipts/PROOF-SCOPE.md`.

### Ongoing K16 and two-pass experiments (not part of this completed release)

A separate predeclared three-seed K16 trial is still being qualified.
Preliminary seed 6201 observed first-crossing validation target 5.25 bpb:
single local pass at 400 updates, 5.881 training-only seconds, versus
tied BPTT at 160 updates, 14.229 seconds (2.42x). Including validation
probes, 14.540 versus 17.678 seconds (1.22x). First observed probe
crossing is not exact continuous readiness and not sustained quality.
At the 30 training-second endpoints, local test bpb 6.479 versus tied
4.7842; actual probe-inclusive elapsed 64.41 versus 35.46 seconds,
so this was not equal-total-wall. Local best validation 4.7166 at
560 updates later degraded to 6.3562. A possible cause is the
unbounded-in-practice sigma weighting 4+1/sigma² (up to 250004 at
sigma .002); this is a hypothesis, not a verified cause. Validation-only
early stopping, weight/LR/trust calibration, two local passes with explicit
detach, and exact FP32/normalization/ABI proof extensions remain proposed
or in progress. No completed K16 ranking/weights or repair is asserted
here. Later results should be a separate frozen extension, with both
training-only and end-to-end clocks, all seeds and failures.

No clinical, private, or instruction-following data was used. No
GPU, compiler, or medical safety guarantee follows from this small
study.
