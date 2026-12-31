# Recurrent training checks

This package checks a four-microbatch schedule for a recurrent transformer. Each microbatch contains four sequences with 512 targets. One odd step visits the core 1, 1, 2 and 4 times. The next even step visits it 1, 2, 2 and 6 times. Backpropagation through the core covers the last two visits where available.

## Why sample placement matters

Two supplemental chat and math sequences at rows 3 and 7 always land in shallow microbatches. The last two microbatches receive no supplemental examples. A comparison loss computed on each microbatch’s first two rows also misses both supplemental rows.

The optional permutation exchanges one supplemental sequence with an existing row. The same permutation moves token weights and the corresponding tokens. It leaves both bridge inputs, rows 0 and 1, untouched. A paired odd and even step uses one phase. The four phases repeat every eight steps.

| Placement over eight steps | K1 | K2 | K4 | K6 | Reference comparisons | Auxiliary first row |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed | 12 | 4 | 0 | 0 | 0 | 0 |
| Rotated | 6 | 6 | 2 | 2 | 8 | 2 |

Each count refers to supplemental rows. Reference and auxiliary counts overlap the depth counts. The change preserves 16 supplemental examples over eight steps, with unchanged context length, depth schedule and optimizer-step budget.

## Run offline

From this folder, run `python3 -B offline.py` with Python 3.10 or later. Add `--torch` to exercise the row adapter or `--peer /path/to/other/checkout` to compare two copies of the package.

The checks bind the checked-in receipt files to the source files, check all 25,000 planned steps, and verify the small network recovery truth table. Rebuild the proofs independently with a Linux x86-64-v3 host and a proof-enabled Rattle toolchain. The recorded runs used cargo-rattle 0.1.0-preview.4.

~~~sh
python3 -B train_guard/controls.py --out /tmp/training-controls
python3 -B mix_rows/controls.py /tmp/row-controls
python3 -B train_guard/export_policy.py /tmp/training-controls/receipt.json
~~~

The first controls check the depth schedule, backward window, row offsets, progress accounting, fixed-point hinge and gate bounds, update freshness, warm inference and connection recovery. The second group proves a valid row source and destination, a bounded exchange, round-trip identity and absence of collisions. Both runners also require deliberate mistakes to pass type checking and fail their proof obligations.

The unconfined entry points handle I/O. The compiled training guard accepts `fresh BASE BRIDGE CURRENT` or `wifi HEALTHY ACTIVATING FAILURES ELAPSED_SECONDS PRIMARY SECONDARY`. Boolean arguments use 0 or 1. The Wi-Fi operation emits 0 to hold, 1 for the eligible primary and 2 for the eligible secondary. The caller verifies profiles and the current connection. The table is suitable for a CPU that cannot execute x86-64-v3 instructions.

## Use the row adapter

~~~python
from schedule import route

# step is the one-based optimizer step. Both inputs have shape [4, 4, 513].
ids, loss_weights = route(step, ids, loss_weights)
~~~

Apply the adapter once after mixing the sequences and before transferring a batch to the accelerator. Pin the recipe and activation step for checkpoint recovery. The input layout assumes supplemental sequences at rows 3 and 7. Evaluate the effect on held-out data before switching an existing run.

The proofs concern integer and Boolean decisions. They depend on the Rattle toolchain, logic and proof kit. They do not certify model quality, GPU kernels, a network connection or the Python integration. The fixed-point calculations use millionths and are separate from floating-point device arithmetic.

## Repeated passes through the same data

A fixed placement pattern can repeat on the same row IDs each epoch. The [optional row cycle](row_cycle/README.md) gives each supplemental row one deeper exit per four visits when the table length is a multiple of 16. It keeps all supplemental IDs within the same eight-step block. Run python3 -B row_cycle/audit_cycle.py for the exhaustive check. The paired training trial used the earlier exchange alone. The row cycle still needs a separate training comparison.

## Recurrent training and distributed inference

The [three-node example](../jetson_multinode_3node/README.md) covers hub and worker kernels. Its proof models specific arithmetic and admission rules. The release check binds those files to the other Jetson examples. It checks integrity and expected targets. It cannot establish that a particular device runs faster or always remains available.

Three small, independent programs exercise the boundaries around these kernels.

- [Delta transfer](delta16/README.md) reconstructs equal-length weight files without rounding their values.
- [Loss row indexing](loss_rows/README.md) checks when dense writes correspond to the sparse target selection.
- [Loop routing](loop_route/README.md) compares random and difficulty-aware placement with a fixed visit count.

From this directory, the following checks use generated inputs. The transfer example needs NumPy. No checkpoint, network connection or GPU is required.

~~~sh
python3 -B delta16/test_delta.py
python3 -B loss_rows/check_rows.py
python3 -B loop_route/loop_route.py
~~~

Each directory contains its Rattle project and the corresponding proof receipt. Run the controls in a temporary copy if you want to reproduce the Linux proofs. The Python examples are independent implementations checked on test cases. The proof of the integer functions does not extend to Python, compression libraries, numerical training or accuracy.

## Gate arithmetic and training

[Recurrent gate arithmetic](loop_gate/README.md) checks the residual mix, bounds the contribution of the direct path and distinguishes a clipped update from a slot outside the backward window. Run `python3 -B loop_gate/test_gate.py` for the offline checks or `python3 -B loop_gate/test_training.py` for the PyTorch tests.
