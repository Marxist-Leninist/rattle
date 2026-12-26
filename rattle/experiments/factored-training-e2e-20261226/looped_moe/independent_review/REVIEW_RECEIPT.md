# Independent mechanism review

**Passed for the documented isolated mechanism package.** No outstanding defect was identified within that scope. This is not approval of a production training change or physical qualification of the new native bridge.

The final six source/configuration hashes match the author's 33/33 passing CPU test receipt. I reviewed the final regressions and their expected values; I did not rerun the full suite. The receipt records one CPU thread, CUDA hidden, and 1.733 seconds of test time. That duration is not a performance comparison.

Two independently executed negative probes found defects in prior revisions. An in-place block changed the fixed pre-loop/history values, producing 3.0 instead of 2.75. The first correction still allowed a subsequent block to modify tanh's saved output, causing backward to fail. The final implementation gives every block isolated input storage and preserves differentiable history. The final suite includes the original value witness, history mutation, and a two-block analytical-gradient regression. The before-fix receipts are retained beside this review.

The optional native adapter also now constructs and binds its Driver inside one recorded CUDA context. This correction was reviewed in source and exercised through mocked CPU admission checks. The new bridge has not executed physically; the earlier primitive qualification remains a separate artifact.

The same-block delta, fixed pre-loop beta placement, causal/window/global/document masks, attached gradients, and shared parameter recurrence match the stated local contracts. All twelve one-factor comparisons in the eight-arm matrix were checked. The matrix discloses extra delta parameters and keeps equal-token and equal-time budgets separate. Copy and dense-mask costs remain part of any future complete-step timing.

The documents distinguish local implementation choices from author-reported results, label the experiment-priority order as judgment-based, and state the incomplete recipe and training evidence. External model-quality measurements were not reproduced or re-audited in this review. Dense masks, tiny test-only expert execution, and short arm/profile checks do not establish a throughput or quality gain. The new analytical backward is ordinary PyTorch and carries no Rattle differentiation theorem.

Exact pins, resolved findings, test provenance and remaining gates are in `review_receipt.json`. No new GPU job, training run, or live-trainer change was performed for this review.
