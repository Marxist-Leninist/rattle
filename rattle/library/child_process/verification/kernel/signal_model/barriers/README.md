# Acyclic signal publication and visibility in Rattle

The total function `classify` takes six unsigned 64-bit event ranks in
one common ordering, plus two Boolean flags. Each participant issues a
store, the store becomes visible to its peer, and the participant reads
the opposite word. Issue precedes visibility and that participant's read.
A selected barrier also places visibility before that participant's read.

The result encodes exactly which loads see the other's publication. Bit 0
means the sleeper sees pending. Bit 1 means the waker sees sleep state.
Each positive and negative observation has a postcondition, together with
an exhaustive four-way result contract. If both barriers hold, a double
miss would require the following cycle of ranks.

```math
V_s < R_p \le V_p < R_s \le V_s
```

Here V denotes visibility and R denotes a read, with s for the sleep state
and p for pending. Rattle proves that the result must be 1, 2 or 3 under
these ordering constraints. The theorem allows equal ranks where permitted
by its hypotheses, and uses strictly earlier visibility to define a hit.
The universal argument relies on the supplied common rank order. It does
not establish that an arbitrary concurrent implementation supplies one.

## Semantic coverage

The finite cross-check covers strict ranks. The generator independently
replays all 720 permutations for each of four barrier settings. Of the
2,880 combinations, 180 satisfy the protocol's preconditions. Every
admissible pair occurs exactly once in the generated calls in `main.rt`.
The closed Rattle main checks all 180 calls in groups of ten. Each group
and main promise an exit of zero. The script compares the generated source
suffix byte for byte and requires a theorem, typing check, linked verdict
and successful execution. These counts describe this model only.

| Ordered before the corresponding load | Neither | Sleeper only | Waker only | Both | Admitted |
| --- | ---: | ---: | ---: | ---: | ---: |
| Both publications | 0 | 4 | 4 | 12 | 20 |
| Sleep state only | 3 | 11 | 11 | 15 | 40 |
| Pending only | 3 | 11 | 11 | 15 | 40 |
| Neither publication | 18 | 22 | 22 | 18 | 80 |

The two missing-barrier controls independently weaken each ordering
hypothesis to issue-before-load while keeping the no-dual-miss claim.
Two other controls change the waker-only and both-visible results.
All four must fail on the theorem for `classify`. Syntax errors, timeouts
and unrelated tool failures do not satisfy the controls.

## Replay

Use the same compiler and source tree as a freshly checked upstream core
profile from the child process library's Rattle verification runner. Its
cache and sliced theorem must match the supplied receipt.

```sh
ulimit -s 65536
python3 -B check.py --compiler /path/to/compiler \
  --source-root /path/to/repository --core-run /path/to/upstream-run \
  --work-dir /path/to/new-visibility-run
```

The result is a verdict for this closed abstract model. The model treats
publication and barrier effects as inputs. Establishing them from an
actual scheduler, ISA memory model or Linux execution requires separate
evidence. See the sibling live tests for sampled observations.
