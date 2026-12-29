# Zero-Axiom Proved Rattle Runtime Verifiers for AGILLM-3 v5 & v6 (`2026-12-27`)

Strict 7-stage zero-axiom Pure-Rattle (`-O3 --no-fallback`, zero `--unproved`, zero global axioms) runtime safety, KV prefix reuse, multi-layer edit, and expanded-depth/vocab verifier libraries for AGILLM-3 700M (`v5`) and 752.5M (`v6`), together with verified x86-64 leaf machine-code ABI bridges into zero-import Windows x64 DLLs.

> [!NOTE]
> **Proof scope:** Formal Rattle `theorem -> typing -> verdict` proofs cover the exported scalar Rattle verifier functions in `rattle_700m_v5.rt` and `rattle_700m_v6.rt` under Rattle's x86-64 Linux model (`build_receipt_v5.json`, `rattle_v6_build_receipt.json`). The Windows x64 DLL bridges wrap the exact verified x86-64 leaf machine bytes (zero external DLL imports) with Microsoft x64 → System V register shims (`rattle_v5_win_bridge_receipt.json`, `rattle_v6_win_bridge_receipt.json`); the C/Python inference host and Windows loader remain outside Rattle's proof boundary. Compiled `.so`/`.dll` binaries are intentionally omitted from git; source, theories, assembly bridges, and SHA-256 receipts are preserved here.

## Verified summary

| Version | Proved Exports | Negative Soundness Mutants Rejected | Proved `.so` SHA-256 | Leaf Machine Bytes | Zero-Import Win64 DLL SHA-256 |
| --- | ---: | ---: | --- | ---: | --- |
| **v5** (`rattle_700m_v5.rt`) | **18** | **8 / 8** | `fad77a52c84c3f7b8ae00404b28ff2cac7b4a40ec6a642e4e12d318d579247ae` | `1,015 B` | `c35faf7abf843a7cd46bef7a801222e81fd85b5644634f2f7ca03cd9c1c623de` (`8,467 B`) |
| **v6** (`rattle_700m_v6.rt`) | **20** (+`verify_expanded_depth`, +`verify_vocab_delta`) | **10 / 10** | `931a05212bb87aecf5c3683db930372eb4d34092d9ffd5dca21aca5b5a68e633` | `1,133 B` | `142fac3db203ea2a321c821d122c2806b4f64d681e2174f21f23ab1cef26d042` (`8,613 B`) |

## Contents

- **v5:** `rattle_700m_v5.rt`, `Rattle700mV5Theory.antt`, `build_rattle_700m_v5.py`, `rattle_700m_v5_win_selftest.rt`, `rattle_700m_v5_win_proved.S`, `rattle_700m_v5_win_proved.def`, `build_receipt_v5.json`, `rattle_v5_win_bridge_receipt.json`
- **v6:** `rattle_700m_v6.rt`, `Rattle700mV6Theory.antt`, `build_rattle_700m_v6.py`, `rattle_700m_v6_win_proved.S`, `rattle_v6_build_receipt.json`, `rattle_v6_win_bridge_receipt.json`
- **Provenance:** `RATTLE_PROOFS.md`
