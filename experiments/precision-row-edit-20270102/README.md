# Reproducible precision output-row edits (experimental)

Manual single-coordinate / arbitrary row deltas and automatic constrained
least-norm proposals share one validation path. No live mutation is performed.

With frozen hidden features H for target prompts and A for retention
prompts, an output-row delta changes that row's logits by H delta and A delta.
Let P be the orthogonal projector onto the nullspace of A. For a single
target hidden vector h and desired positive margin m, the least-norm
solution is delta = m P h / (h^T P h) if the denominator is positive.
For a target matrix H and compatible target equalities m, solve
minimize ||delta||_2 with A delta = 0, H delta = m using the SVD of H P.
Drop only numerical singular values at a fixed disclosed tolerance and reject
inconsistent or over-budget constraints. This is local frozen-feature
geometry, not a proof that changing a neuron improves global model behavior.

The automatic screen first attempts a signed individual coordinate:
compute the minimum delta required by every target and verify its actual
storage-cast effect. Rank certified candidates by edit norm, then coordinate
index. If none works, try the constrained least-norm proposal. Humans can
supply a delta instead; certify requires the same fresh source step/digest,
target gains, protected and independent heldout logit drift, and norm budget.
Only the actual delta after casting to source storage is scored. Separate
full-model generation/held-out and checkpoint recovery acceptance must
precede promotion. No raw prompts, private checkpoint or model weights here.

Pure Rattle proofs cover bounded row disjointness for width <=8192 and up
to 200064 rows, 2D determinant/projection numerator arithmetic on bounded
natural components, and freshness/retention gate flags. Four distinct faulty
bodies rejected. Two initial proof attempts that tried stronger compound
distributive arithmetic failed and were kept separately; the final proof
covers the determinant and scaled numerator, not general matrix SVD or floating
point. Exact rational reference checks include signed determinants in 2D.

The independent Python oracle uses synthetic frozen features, tests repeat
recomputation on changed features and weights, stale rows and bad thresholds,
and deliberately planted single-coordinate paths. Reproducibility is for the
same numeric runtime and inputs; cross-platform/precision and real-model
behavior require separate tests. A single output-coordinate intervention
is not evidence of a unique internal Paris neuron. Causal path localization
requires activation ablation/patch/restore across paraphrases and controls.
