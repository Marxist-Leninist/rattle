# Difficulty-aware routing with a fixed loop budget

Profile each training prompt with eight one-loop samples and an exact answer checker. Keep prompts with one through seven correct samples. An all-correct or all-wrong group has no variation in its rewards.

In a group of 50 prompts, give tied success counts the same midpoint rank. Divide twice the number of smaller counts plus the tie count by 100. Combine 30% of this quantile with 70% of an independent uniform draw. Lower scores take the deeper positions first. The control ranks by the draw alone. Both receive the same tie-breaking permutation and the same number of slots.

| Visits | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prompts | 25 | 5 | 5 | 5 | 5 | 5 |

This adapts the approach in Dory1.0-4B, arXiv 2611.03998, to six depths. The 125 visits are an assignment budget. A cached experiment can still precompute more features. No accuracy gain follows from routing alone.

~~~sh
python3 -B loop_route.py
cargo-rattle prove --no-cache
python3 -B controls.py rebuilt
~~~

The Rattle contracts cover eligibility, tied ranks, the score bound, preference at equal draws, depth bands and the resulting visit count. The Python control independently recomputes ranks on 100,000 generated prompt assignments. It checks the full depth histogram, tied scores and invalid inputs.
