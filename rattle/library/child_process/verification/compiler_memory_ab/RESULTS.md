# Compiler preparation memory experiment: recorded result

**The lifetime patch was successfully rebuilt and passed the same positive and negative proof controls as the baseline. This run did not establish a reduction in complete-core proof memory, and neither compiler completed the full-core theorem.**

GitHub Actions run `50578831304` executed the exact experiment revision `604e8ff94a230ec1f8b9a620c90c76868b79edbe`. Both compilers were built from the same source parent, `4dc633f9d4988f1ef8232f0f9603259134395325`, using the same pinned seed compiler, optimization options, profile, and native runtime image. The candidate changes only the lifetime of preparation data in `prover/src/theorem.rt`; it does not change the logic checker source.

The paired build completed in 29 minutes 2 seconds. Its regenerated foreign import table, AnTT shim table, ABI listings, logic hashes, and shared native runtime image passed the recipe's identity checks. The proof and control phase took 8 minutes 35 seconds. Overall CI success means that this engineering experiment and its required controls completed as specified; it does not mean that the complete-core proof was accepted.

## Actual checker outcomes

Each compiler freshly accepted its logic libraries, core interface, and core contracts. Each accepted the lifecycle helper theorem and its typing check. All seven deliberately faulty helper bodies were refused with exit code 1 and the intended unproved-goal diagnostic. The archive retains both accepted helper theorem/typing pairs and the separate negative logs. The final workload receipt records unchanged source, generated input, script, compiler, and dependency fingerprints.

Both complete-core theorem attempts supplied all 641 pinned proof modules, minimum theorem type depth 2 and search depth 128, without sliced or selected modules, trial mode, unproved-module flags, or added axioms. Both were stopped at the same sampled process-group RSS limit. Neither produced a complete-core theorem, so neither proceeded to complete-core typing at depth 128.

## Recorded measurements

RSS values below are sampled process-group peaks in MiB. Times are the supervisor's elapsed seconds. Each row represents one baseline-first, candidate-second trial, without repeated or randomized measurements.

| Workload | Baseline RSS | Candidate RSS | Baseline seconds | Candidate seconds | Outcome |
| --- | ---: | ---: | ---: | ---: | --- |
| Fresh core contracts | 2,582.234 | 2,587.168 | 80.027 | 78.763 | Both accepted |
| Lifecycle helper theorem | 487.160 | 487.309 | 1.785 | 1.718 | Both accepted |
| Lifecycle helper typing | 240.328 | 240.211 | 0.615 | 0.597 | Both accepted |
| Complete-core theorem | 4,096.109 | 4,096.109 | 102.771 | 106.696 | Both stopped at RSS budget |

The full-core time is time until a resource stop, not time to prove the theorem. The stopped peaks do not measure how much memory a successful complete execution would need. The successful contracts and helper-theorem jobs have slightly higher sampled RSS for the candidate; the small timing differences from this single sequential trial are insufficient to establish a speed improvement. The empty full-core stdout/stderr logs do not identify the internal phase where the budget was reached.

**Combined ordering for the stated full-core completion objective: tied.** Both have a full-core completion index of `0/1` under this run's limits and both pass the same required controls. This index is an outcome of this experiment, not a percentage of compiler or kernel correctness. The evidence does not support ranking the candidate as a better complete-core prover or treating an earlier resource stop as greater speed.

The enforced proof policy was 8 GiB per-process address space, a 4 GiB sampled process-group RSS stop, and 1 GiB free-memory and free-disk floors. RSS sampling can miss short peaks and can count shared pages more than once. The wait-accounted peak child RSS was 4,302,393,344 bytes for the baseline and 4,302,118,912 bytes for the candidate; these values remain observations from stopped executions. The final receipt explicitly keeps compiler native correctness, complete-core success, and FFI/Linux proof claims false.

## Exact retained identities

| Artifact | SHA-256 |
| --- | --- |
| GitHub artifact ZIP, 125,562,872 bytes | `1ab5eda263621df7ef032b698673b042bec7b9aabe335b82038ffd076162d1d3` |
| Baseline compiler, 111,869,920 bytes | `f33002fbf311d44a0c1d4df229dbcbed5bdb06e401a992fb12f615fdc35747e0` |
| Candidate compiler, 111,874,016 bytes | `193579d0deda29846adfc6f2d60da95dc8b3bdb8b51644e48f8d8983b4208f98` |
| Shared native runtime image | `9980da911864f150123f594c692a61f4950289f77c9c538c1fda1681ffd30e01` |
| Build receipt | `62e9d128a0822f92ad762ec72144ae1df3b764564f548f9efcba664d92d0c9b6` |
| Workload receipt | `ef2689ef47f865521829c6169b813e850078ef8a493a3283050d096c56295713` |
| Proof limits | `0ea81402f817de2a5d45343e784bb775153c62114db8040c9ae6bc7f7d1cbc0a` |

The read-only `analyze_result.py` verifies the archive digest, both actual compiler byte vectors, native image, receipt linkage, every recorded proof command and log, intended refusal diagnostics, generated proof inputs, and accepted output hashes. It does not replay proofs or establish the correctness of the measurement or compiler implementation. Its generated `analysis.json` has SHA-256 `71f6455141e0ea026e9ca60489de7991a50fc01ae18612f28fbc79dff4e7969d`.

The running recipe had inadvertently packaged an earlier four-control supervisor receipt. The supervisor source actually used was the independently reviewed `780e7b4d...` version, whose five-control validation was already preserved separately. Documentation-only revision `9d508318c3aa33bba5eb6cd37cb9b633661754fe` corrected the packaged control receipt after dispatch; the original run's receipts and code hashes remain unchanged.

Rechecking the preserved archive, without rebuilding or running a compiler:

```sh
python3 -B analyze_result.py Rattle-Compiler-Memory-AB-50578831304.zip --output a-fresh-analysis.json
```

The useful completed step is a reproducible, controlled build and measurement of the previously unbuilt lifetime patch. A lower-memory complete-core execution remains unestablished. The native build must continue to retain its existing unproved boundary.
