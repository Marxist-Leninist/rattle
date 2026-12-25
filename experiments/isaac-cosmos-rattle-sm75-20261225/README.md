# Isaac Healthcare & Pretrained Cosmos-H-Dreams — Rattle Formal Verdict & RTX 2060 (6 GB `sm_75`) Lab

End-to-end continuation of NVIDIA Isaac for Healthcare compact-buffer engineering and pretrained **NVIDIA Cosmos-H-Dreams** (2.13B JHU dVRK surgical tabletop world model) inference on a **6 GB RTX 2060 (`sm_75`)** with CPU block offloading and machine-checked **Rattle (`ZERO --unproved`)** formal proofs.

## Live Mirrors & Published Artifacts
- **Interactive Surgical & World-Model Lab (4 HTTPS Mirrors):**
  - https://opentransformers.dynv6.net/isaac-cosmos-lab/
  - https://sg1.opentransformers.dynv6.net/isaac-cosmos-lab/
  - https://sg2.opentransformers.dynv6.net/isaac-cosmos-lab/
  - https://zqx.lat/isaac-cosmos-lab/
- **GitHub Branch:** https://github.com/Marxist-Leninist/rattle/tree/experiments/isaac-cosmos-rattle-sm75-20261225
- **Hugging Face Repo (Generated MP4s, Keyframes, Proofs & Receipts):** https://huggingface.co/ScAGI/isaac-cosmos-rattle-sm75

---

## 1. Real Pretrained NVIDIA Cosmos-H-Dreams on RTX 2060 (6 GB VRAM, `$0` Bandwidth)

All 4 pinned official checkpoints (`4,914,285,577 B` total, byte-for-byte SHA-256 verified against `nvidia/Cosmos-H-Dreams@cd02fd05` and `lightx2v/Autoencoders@043793f3`) ran locally in FP16 with CPU-staged 28-block DiT offloading (`offload_compat.py`) and pure-PyTorch RoPE parity on `NVIDIA GeForce RTX 2060` (`sm_75`, `6143.7 MiB` VRAM):

| Run | Resolution | Frames (AR steps) | Peak Alloc VRAM | Peak Reserved | Rollout Time | 28 DiT Blocks CPU-Resident |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Control Smoke (Abstract) | `128x224` | `5` (`1`) | `981.92 MiB` | `1064.0 MiB` | `4.964 s` | Verified |
| **JHU SutureBot Knot-Tying (Official `trajectory.npy`)** | **`288x512`** | **`45` (`6`)** | **`2608.44 MiB`** | **`3062.0 MiB`** | **`52.186 s`** | **Verified (28/28)** |
| **AI-Steered Counterfactual Surgical Trajectory** | **`288x512`** | **`45` (`6`)** | **`2643.62 MiB`** | **`3120.0 MiB`** | **`52.673 s`** | **Verified (28/28)** |

- **Action-conditioning visual divergence (AI-steered vs official dVRK knot-tying):** mean abs pixel delta = `11.679 / 255`.
- **Official checkpoint SHA-256:** `df3d6754a34ada2cf16557d949dca3dc2ac6935d6a80a09c5b6eae075f170038`
- **Official knot-tying MP4 SHA-256:** `5f7cf10f010cafa0b36b2d63a2322cb58e77860c89aa7f63bfd0a9600697e87a` (`190,812 B`)
- **AI-steered MP4 SHA-256:** `b8e0cf7dcfe1adde3137e8dd7defea4bcbe8cf368a01c9fd88d1513285ed3ae3` (`139,352 B`)

---

## 2. Rattle Formal Proofs (`ZERO --unproved`) & 8/8 Adversarial Mutants Rejected

Upgraded earlier source-only drafts (`compact_codec.rt`, `compact_face.rt`) to full machine-checked **AnTT + Rattle `theorem -> typing -> verdict`** proofs (`proofs/IsaacCosmosBounds.antt`, `proofs/Lib.antt`, `proofs/isaac_cosmos_rattle.rt`) with **11 foreign-caller-safe `extern "C"` exports** (zero unchecked `requires` clauses):

- **Standalone Verdict ELF (`isaac_cosmos_rattle.elf`):** `63,360 B` (`sha256=7fbc4b028f67416b2b185d15bee46b0f4d4e9dec8fed1111ac28949bff5e4b79`), `theorem=11.868s`, `typing=2.488s`, `verdict=3.529s`, `rc=0`.
- **Unconditional Verdict `-O3 --no-fallback` Shared Library (`libisaac_cosmos_rattle.so`):** `135,712 B` (`sha256=336c863f0971f0c7ba7d1d0b827439a7e22d5ad428644993d16e7ea2e3687676`), `verdict=3.639s`, **ZERO `--unproved`**.
- **Proved Contracts:**
  1. Lossless `i32 <-> u16` index bijection (`0..=65534` identity, `-1 <-> 65535` sentinel) and fail-closed zero-write rejection of out-of-range values (`-2`, `65535`, `70000`) -> exact 50.0% storage reduction (`39,808 B -> 19,904 B`).
  2. Direct compact-buffer `u16` surface face rebuild (`isaac_compact_surface_rebuild`) collapsing cut/deactivated tetrahedron faces to `(a, a, a)` with `-1` owner — verified bit-exact via `ctypes.CDLL` on 192 faces / 125 vertices / 64 tets.
  3. Cosmos-H-Dreams CPU block-offload exact VRAM conservation (`(28 - 1) * 138 MiB = 3,726 MiB` saved), RTX 2060 6,144 MiB VRAM gate, rolling KV sink/window non-overlap, and dVRK 44-dim action chunk bounds.
- **Adversarial Soundness Mutants:** **`8/8` rejected (`rc=1`, zero `.theorem` emitted)**.

---

## Scope & Scientific Honesty
- **Not for clinical or veterinary patient care.** Simulated research environment only.
- **Proof boundary:** Rattle proves index codec bijection, fail-closed zero-write validation, compact-face cut collapse, CPU-offload VRAM conservation, rolling KV disjointness, and dVRK-44 chunk bounds; PyTorch/CUDA/FlashDreams runtime internals, GPU silicon, and OS/driver layers remain outside the proved kernel.
- **Model precision:** Official NVIDIA BF16 weights were executed in FP16 with CPU block staging on a consumer 6 GB RTX 2060 (`sm_75`). Visual realism is not proof of physical or clinical fidelity.
