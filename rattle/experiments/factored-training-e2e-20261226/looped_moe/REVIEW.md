# Looped-MoE mechanisms: review and adoption decision

The isolated implementation passes **33 CPU tests**. It supplies reusable
mechanisms and explicit controls, not a reproduced model-quality result.
No training, new GPU job, paid compute or live-trainer change occurred.

## Combined experiment-priority index

This is one judgment-based engineering order for the current compute constraint,
not a measured cross-budget quality score.

| Priority, 1 first | Candidate | Decision and remaining gate |
|---|---|---|
| 1 | Window attention with a state-only control | Targets attention work; qualify an efficient local backend and complete-step timing. |
| 2 | BETA25 mixing | Tested gradients and a corrected Rattle FP32 hook; physically qualify the new bridge on the target device. |
| 3 | State-plus-delta routing | Shared routing across passes; measure extra parameters, activation storage and paired long-run learning. |

Beta zero is our local control, not a recovered author-baseline value.

## Source verification

The [original thread](https://x.com/h_korzeniewski/status/2136590634446373331)
was verified through its [mirror](https://nitter.cf/h_korzeniewski/status/2136590634446373331),
dated 25 December 2026. Direct X retrieval was unavailable. Reported setup:
403.7M parameters, width 768, 12/8/12 dense/shared-MoE/dense blocks, 16 routed
plus one shared expert, and 1/2/4 passes. WIN used 1024-token windows in three
of four layers; BETA25 injected 25% pre-loop state.

| Author-reported result | Budget/scope |
|---|---|
| WIN+STATE .8685; WIN .8736; baseline .9061 BPB | Equal GPU time, finalist study |
| BETA25 .8205 versus baseline .8239 BPB | Equal 1B tokens; two fresh seeds |
| Delta versus state-only: -.0032 BPB | Later 1B-parameter/500M-token test; three paired seeds |
| WIN: +17% tokens | Fixed 70m20s screening budget |

The screen used one seed and showed early rank reversals. These measurements
were not reproduced here. The thread does not establish a measured combined
WIN+BETA25 result for this implementation.

The [official Teutonic contract](https://teutonic.ai/llms.txt) and public genesis
config concern a different 35.015B dense looped Qwen: width 8192, 2/30/2
prelude/core/coda layers and two passes. Its small config matched the manifest;
no weights were downloaded. Inspected model code uses learned per-pass gates
and loop-indexed modulation. It is not the missing 404M MoE recipe.

`source_evidence.json` records URLs, revisions and hashes. The bounded search
did not locate exact 404M code/config/checkpoints or per-seed logs; it does not
establish that these artifacts are absent everywhere.

## Implementation contracts

`mechanisms.py` supplies causal/window masks, mixing, routing and shared
recurrence. Windows include the query token. Absolute positions permit offset
queries at the mask level; unique document IDs exclude other packed documents.
Every query needs a visible key. The fourth-block global phase and per-core-pass
pattern reset are explicit local choices.

The attention helper uses [PyTorch's True-means-visible convention](https://docs.pytorch.org/docs/2.10/generated/torch.nn.functional.scaled_dot_product_attention.html),
zero dropout and no extra implicit causal flag. Its dense query-by-key mask is
a correctness control, not a sparse-kernel speed claim. The core is full-sequence;
offset decoding is covered only by the mask primitive. Per-pass KV caches and
different packed-document layouts across batch entries remain caller work.

Mixing computes `(1-beta)*state + beta*preloop` before repeated passes, with both
inputs attached. The identical first-pass mix is skipped. Routing computes
`W*x + D*(x-previous_same_block_input)`, with zero first-pass delta and attached
history by default. Zero D initialization matches initial state-only logits
for identical W. D still adds `hidden_size*routed_experts` weights per block;
the arms are not parameter-matched.

The same blocks are reused at every pass, with recurrence state local to one
forward call. Differentiable storage copies protect the caller, fixed pre-loop
value, previous-pass history and previous blocks' saved autograd outputs.
Copies add memory/runtime costs. Blocks own normalization, router placement,
expert computation, auxiliary losses and valid internal autograd behavior;
masks must be read-only. The core cannot make an independently stateful block
request-isolated. Full attached backpropagation is used; no hidden truncation
or checkpointing policy is added. Extra passes are mechanical capability,
not learned extrapolation evidence.

## Rattle reuse and proof boundary

`rattle_beta.py` connects the corrected FP32 mix ABI
`rgpu_tensor_f32(out, x, z, a, b, n)` using `a=1-beta, b=beta`.
The primitive separately rounds both products and their sum. The bridge requires
the exact reviewed mode-4 cubin, SM75, nonempty contiguous CUDA FP32 states and
the qualified driver's finite-data/bounds guards. Its factory constructs the
driver inside one recorded CUDA-device context; unknown load context is rejected.
Other architectures/dtypes and signed-delta native mixing are outside this hook.

The approved host emitter ran on CPU and emitted the same 2984-byte cubin:
`e7bf2d251cf4696a7b612fae096b02d8da005a4a78ef62ac9ca7947328c10150`.
No CUDA kernel ran here. Existing LastKV artifacts contain the checked Rattle
source/build and physical forward qualification. The new analytical PyTorch
backward was gradchecked using a CPU reference forward; the new bridge still
needs a physical end-to-end test. Its gradient, driver, full model and quality
are not covered by the primitive's theorem. SM75 is not GB10 qualification.

Concurrent [peer scalar/window references and CPU pilots](https://github.com/Marxist-Leninist/rattle/tree/0638f30298c5cd6534b54309f7bb77b6c61dde36/experiments/looped-moe-window-delta)
were read through SG and remain separately attributed. Bounded scalar oracles
do not replace the FP32 tensor ABI. Their proofs were not duplicated, their
pilots were not rerun, and their metrics were not imported into our ranking.

## Tests, review corrections and matched controls

`test_receipt.json` records **33 passes**, zero failures/errors/skips, Python
3.12.3, PyTorch 2.10.0+cu128, one CPU thread and CUDA hidden. The runner took
1.733 seconds: test duration, not a performance comparison. It pins all six
executed source/config files and the emitter preflight.

Coverage includes exact 1024 boundaries; causal/global/document masks; offset
queries; independent attention results and hidden-key gradients; first/second
mix derivatives; NumPy FP32 agreement; current/previous/router-weight gradients;
manual unrolling; shared parameters; call-local state; eight arms across five
known schedules; and native receipt/context/rejection checks.

Independent review found two alias cases missed by the first suite: an in-place
block changed the fixed input, and a subsequent in-place block changed tanh's
saved output. Final storage copies close both. The first regression now gives
2.75 from input 1, beta .25 and two `+1` passes, preserving input 1, previous
value 1 and gradient 1. The tanh/add regression matches an independent analytical
backward. Before-fix receipts are retained in the independent-review directory.

`matched_controls.json` has eight combinations of window on/off, beta 0/.25
and delta on/off, with twelve one-factor pairs. F1/F2/F4/D2/D4 are explicit;
M1-M4 remain unknown. This is a runnable mechanism matrix, not a complete trainer.
Missing reproduction fields include data/tokenizer revisions, context, heads,
expert width/scaling, normalization, baseline beta, router losses, optimizer/LR/
batch/precision/hardware, author seeds, aggregation weights and raw curves.

Keep equal-token and equal-time trials separate, with paired seeds, identical
data order and held-out documents, and complete-step timing. Short finite-loss
checks establish setup, not a quality winner.

## Use, retention and recovery

With PyTorch and NumPy installed, run `python3 make_controls.py`, then
`CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 python3 run_tests.py` in this directory.
Optional `--emitter /path/to/lastkv_emitter.elf` verifies the exact artifact on CPU.
Native opt-in uses `QualifiedRattleBeta.from_driver_factory(Driver, device_index=0)`
with the reviewed LastKV driver. The retained stage is
`geth:/var/tmp/gpt6-looped-moe-review-20261226-1000`.
No live trainer imports it; recovery means leaving it unselected, without a
restart, checkpoint migration or deletion. Root handles publication and Library.
