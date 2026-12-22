# Counts 13B prompt-memory reference

The existing CNTFLAT1 checkpoint and native engine use a maximum history depth of **8 tokens**. The web wrapper previously accepted at most 512 tokenized prompt tokens (and 1,000 characters) but truncated live context to 16; native prediction then used at most 8. Raising the input limit alone does not enlarge the trained model.

This optional request-local hybrid uses up to **4,096 original prompt tokens** as an exact-match memory, with a maximum matching suffix of 128 tokens and minimum of 9. It only copies a continuation token when all longest matching, non-overlapping source occurrences agree. Otherwise abstain and invoke the unchanged native Counts engine. No cross-request retention, no generated-text memory entries, no new parameters, no retraining, no claim of semantic long-context understanding. It can repeat text or choose incorrect continuations when the prompt itself contains misleading evidence. The Rattle native arithmetic proofs do not cover this Python module.

The synthetic test holds the final eight tokens fixed and changes only a continuation far earlier in the input; the selected token changes accordingly. Further model-level quality and throughput evaluations are required. Run `python3 -m unittest -v test_prompt_memory.py`. This reference is not by itself a live web deployment.
