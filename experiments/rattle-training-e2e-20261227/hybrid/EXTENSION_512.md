# Preregistered 512-update extension

The original192-update physical experiment remains a failed qualification. Its receipt SHA256 is `df64255c67b8586da50748dc7ccc3c28e0caa65ecdca1c32d4b3ff4def9b43a8`. All nine case/seed pairs passed numerical parity, finite-state, custom-backward, and matched-learning-curve checks. Eight pairs reached100% held-out accuracy in both true-label arms. At sequence128/seed101, both PyTorch and the hybrid reached50%, while the shuffled control reached25%; the predefined learning and control-advantage gates failed. The original combined index is null and its ranking empty.

This separately named extension tests whether additional updates resolve that shared learning shortfall. It reruns **all nine case/seed pairs and all three arms from their original initial states**, increasing the update budget to512. Held-out checkpoints become0,128,256,384,512. Architecture, generated datasets, seeds, batch size, optimizer, numerical and learning thresholds, warmup16, and alternating16-step blocks remain unchanged. This is a follow-up prompted by the original result, not an independent selection of hyperparameters before observing it. The original script, receipt, and checkpoints are preserved.

`train_attention_hybrid_extended.py` embeds the extension reason, original harness hash, and original physical receipt hash in `PROTOCOL.extension_registration`. It records that protocol before importing PyTorch or initializing CUDA. Its source SHA256 is `82d6e73b02c77570516c3e5bdfa4e41db39dbc9249fbe80f9ab9d75a609c51c7`. The original harness remains `316f50afb590641c5090846765573a58d86e7e266eef631cb74bbb965a777da5`; the shared adapter remains `148bfb2279b3318a32ca9918eef6fdab14aeb6eb30b7375c0d8627bcb014ed0f`.

CPU validation passed219/219 checks on GETH with PyTorch2.10.0+cu128, `CUDA_VISIBLE_DEVICES` empty, and CUDA still uninitialized after validation. For every case/seed, the first192 indices from the512-update draw exactly matched the original192-update draw. Independent label extraction from the marked token reproduced the API-generated labels. Training/held-out input and label hashes, shuffled labels, the192-update schedule hash, and initial-weight hashes all matched the original physical receipt from PyTorch2.9.1+cu128. The full512 schedule hashes are retained in `extended_cpu_validation_receipt.json` for checking the extension run. No GPU execution was performed during this validation.

The extended run retains13,824 raw full-step timings/losses across all arms. The index uses steps17..512 and the same equal-shape/equal-seed geometric-mean formula. Its sampling, optimizer-update, and custom-backward gates derive their counts from512. All nine learning/control gates must still pass; there is no timing-winner threshold. The512 result has a distinct schema and output directory, and cannot convert the original192 trial into a pass.

```bash
/opt/conda/bin/python3 hybrid/train_attention_hybrid_extended.py \
  --input-dir inputs \
  --output-dir results_hybrid512 \
  --deadline-seconds 300
```

Use a fresh isolated output directory. The root coordinator owns GPU leasing and execution. All hybrid-scope and timing limitations in `README.md` continue to apply.
