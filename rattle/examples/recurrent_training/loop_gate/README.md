# Recurrent gate arithmetic and training checks

A small gate can be a useful choice. To diagnose a gate that cannot move, record which passes received gradients, what the optimiser proposed before projection and whether the fresh gradient disagreed with its first moment. A rounded gate value alone cannot answer these questions.

The portable `loop_gate` library in [math/src/lib.rt](math/src/lib.rt) supplies eight functions with contracts over variable inputs. The `gate_check` command uses the library. [training.py](training.py) provides a separate PyTorch implementation of the training operations.

## Reproduce the checks

Run these commands in this folder. The first test and the trace reader use only Python 3.10 or later. The optional training tests need PyTorch. To rebuild the proofs, use a proof-enabled Linux x86-64 Rattle package with Python 3.11 or later. The recorded checks used version 0.1.0-preview.4.

~~~sh
python3 -B test_gate.py
python3 -B test_training.py
python3 -B controls.py /tmp/loop-gate-evidence
python3 -B test_gate.py --binary target/prove/bin/gate_check
~~~

The controls build without a proof cache, run the program, check the verdict and test a type-correct mistake in each function. See [receipt.json](receipt.json) for the source hashes and results. The command line parser and printing in `gate_check::main` are outside the contracts. The proofs rely on the Rattle compiler, checker, standard library and proof kit. They cover integer arithmetic and decisions. They do not establish floating-point equivalence, convergence or the quality of a trained network.

## How much of the old state remains

For an update `h_next = (1 − g) h + g proposal`, the direct coefficient of the initial state after several mixes is the product of the factors `1 − g`. Other paths also influence the result because the proposals depend on earlier states. The product describes one path through the computation. It cannot bound the full Jacobian without information about those other paths.

A gate fraction uses one million ticks. `weighted_sum` returns the exact numerator on a common 16-bit state grid. `blend` divides by one million and rounds half ticks up. Signed states can use a common offset. The rounded result lies between its two inputs. For instance, with input 0, proposal 1 and gate 0.06, the exact value 0.06 rounds back to 0 on the integer grid. That lost update is different from a clamped logit.

`retain` rounds a lower bound down and an upper bound up after each mix. Start both endpoints at 1,000,000. Five gates of 0.06 leave a direct coefficient of 0.7339040224, enclosed by 733903 and 733905 ticks. The sum of gate fractions can serve as a separate budget proxy.

~~~sh
target/prove/bin/gate_check blend 0 1000 60000
target/prove/bin/gate_check retain 1000000 1000000 60000
target/prove/bin/gate_check project 60000 60000 650000 1 1
~~~

The three outputs are `60000000 60`, `940000 940000` and `60001`. The last example asks for a one-tick increase at the floor. `project_gate` saturates at either end of a closed interval, including for the largest 32-bit step. It operates in gate units. Optimisers that store logits must project in logit space.

## Why the gradient can reverse

Suppose two weighted token derivatives with respect to a gate logit are −6 and +5. Gradient descent on their sum opens the gate. An extra weight of 0.55 on the second token gives −6 + 1.55 × 5 = +1.75, which closes the gate. A per-token hinge can select such a subset. The sign change depends on the derivatives and the selection mask.

`reverses` takes the opening and closing magnitudes, the parts selected from each, and the extra weight in thousandths. All four magnitudes use the same scale. It checks strict reversal without dividing. Applying the same nonnegative multiplier to the whole group preserves its sign. Different weights across groups can still change the combined gradient.

~~~sh
target/prove/bin/gate_check reverses 6 5 0 5 550
target/prove/bin/gate_check reverses 6 5 6 5 550
~~~

These print `true` and `false`. For a mean over a smaller group, include the ratio of denominators in the extra weight. For example, 0.55 on half of the equal-length rows gives 1100 thousandths on the selected tokens when the base loss averages all rows.

## Inspect an actual run

The [trace reader](audit.py) accepts a JSON list, a JSON report containing `rows`, or a JSON Lines file. It reads one post-projection value per slot in `gates` or `gammas`. Optional arrays supply pre-projection gates, gradients and signed first moments for the same update. Do not mix gradient units or compare a later moment with an earlier proposal.

~~~json
{"step":17,"depths":[1,2],"gates":[0.06],"gates_before_clamp":[0.0598],"gate_gradient":[-0.01],"first_moment":[0.02]}
~~~

~~~sh
python3 -B audit.py steps.jsonl --floor 0.06 --window 2
~~~

* Gate slot zero controls the second visit. `trained(0, 6, 2)` is false because the last two visits are five and six. A zero window selects full backpropagation. A gradient path can carry a zero derivative.
* `streak` counts successive exposed updates that crossed the floor. A known inactive step leaves the count unchanged. Gaps or missing measurements at active steps interrupt the evidence. Entries containing only rounded values count towards floor occupancy.
* A conflict means that a step was clipped despite a fresh gradient pointing inwards. `release` additionally requires an outward first moment at the active boundary. Without recorded moments, the reader does not infer that the optimiser needs repair.
* For per-channel gates, inspect each channel separately. A channel mean hides both clipped and recovering channels.

## Train with PyTorch

`channel_logits` copies a vector of scalar logits into distinct trainable channels. `recurrent_exits` feeds the same proposal block each time and uses slot zero for visit two. It can truncate the backward window while retaining every forward visit. `multi_exit_loss` combines next-token losses across exits with an identical token mask, so a token cannot gain weight just because the deeper prediction got worse.

~~~python
import torch
from training import channel_logits, multi_exit_loss, project_after_step_, recurrent_exits

# first has shape [batch, time, width]. block(state, slot) returns the proposed state.
logits = channel_logits(initial_logits, first.size(-1))
optimizer = torch.optim.AdamW([*block.parameters(), logits], lr=3e-5, weight_decay=0.)
optimizer.zero_grad(set_to_none=True)
exits = dict(recurrent_exits(first, logits, 4, block, window=0))
losses = torch.stack([nll(exits[k]) for k in (1, 2, 4)])
loss = multi_exit_loss(losses, losses.new_tensor([1., 1., 3.]), token_weights)
loss.backward()
optimizer.step()
active = torch.arange(logits.shape[0], device=logits.device) < 3
project_after_step_(logits, optimizer.state[logits]["exp_avg"], logits.grad, active)
~~~

Here `nll` returns one loss per token. For mixed depths, take the union of the exposed slots across microbatches. Project the FP32 master after the optimiser step, before copying into any lower-precision mirror. Only a conflicting, outward first moment is cleared. The second moment and step counter are untouched. The upper-bound case is the reflected PyTorch rule. The integer `release` contract states the lower-bound decision.

To decide whether to use a change, compare held-out losses at matched depths, token counts and starting weights. Also check the direct single-pass result and evaluate generated answers. A larger gate by itself is not evidence that answers improved.
