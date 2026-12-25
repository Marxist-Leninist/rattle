# Rattle-Verified Fallacy Encyclopedia (2026-12-25)

An offline, interactive Fallacy Encyclopedia & Live Argument Analyzer built and formally verified with **Rattle**, separating **Scott's 6 Proposed Epistemological Fallacies** from **22 Established Logical & Informal Fallacies** (`28` total), with **Steelman Counterparts** and **Live Falsification Tests** on every entry.

## Live Offline Mirrors (100% Client-Side)
- Primary: https://opentransformers.dynv6.net/fallacies/
- Mirror SG1: https://sg1.opentransformers.dynv6.net/fallacies/
- Mirror SG2: https://sg2.opentransformers.dynv6.net/fallacies/
- Mirror zqx: https://zqx.lat/fallacies/

## Taxonomy (`provenance_code` Formally Separated in Rattle)
- **Scott's Proposed Epistemological Fallacies (`provenance_code = 1`, 6 entries):**
  1. Mechanistic Fallacy
  2. Fallacy of Dismissing Personal Experience
  3. Out-of-Bounds Personal Experience ("Not Science") Fallacy
  4. Fallacy of Ignoring Given Data & Gatekeeping Live Science
  5. Fallacy of Expensive Experiments
  6. Appeal to Expert Evidence Fallacy
- **Established Logical & Informal Fallacies (`provenance_code = 2`, 22 entries):** led by *Appeal to Authority*, *Straw Man*, *Ad Hominem*, *False Dilemma*, *Motte-and-Bailey*, *Moving the Goalposts*, *Confirmation Bias / Cherry Picking*, *Survivorship Bias*, *Post Hoc*, *No True Scotsman*, *Equivocation*, *Circular Reasoning*, *Slippery Slope*, *Tu Quoque*, *Appeal to Popularity*, *Appeal to Nature*, *Appeal to Tradition*, *Appeal to Ignorance*, *Hasty Generalization*, *Sunk Cost*, *False Equivalence*, and *Genetic Fallacy*.

## Formal Verification & 4-Way Bit Parity (`web/assets/fallacy_rattle_receipt.json`)
- **Rattle Theorem + Typing + Unconditional Verdict ELF:** `rattle/FallacyTaxonomy.antt` + `rattle/fallacy_contracts.rt` pass `rattle theorem` (rc=0), `rattle typing` (rc=0), and unconditional `rattle verdict` native ELF (`rc=0`, zero `--unproved`), proving taxonomy partition conservation (`6 + 22 == 28`), provenance separation, and bounded match-score caps (`<= 100`).
- **Negative Soundness Controls:** `4/4` mutated contracts (`mut1_wrong_total.rt`, `mut2_uncapped_score.rt`, `mut3_bad_prov_code.rt`, `mut4_bad_call_precond.rt`) rejected (`rc=1`).
- **4-Way Bit Parity:** `28/28` entries (`max_diff = 0`) across Python reference == Pure Rattle (`-O3 --no-fallback`, `rattle/scagi_fallacy_engine.rt`) == C11 (`-O3 -Wall -Wextra -Werror`, `c_engine/scagi_fallacy_c.c`) == Browser JS (`web/fallacies_data.js`).

## Honest Scope Limits
- Formal Rattle proofs cover the taxonomy partition, provenance coding, and bounded scoring contracts (`rattle/fallacy_contracts.rt`, `rattle/FallacyTaxonomy.antt`), not natural-language semantic interpretation or the browser DOM runtime.
- Keyword/cue matching in the Live Argument Analyzer is a transparent heuristic aid; users should always apply each card's **Steelman Counterpart** and **Live Test**.
