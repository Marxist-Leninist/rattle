"""Check that the shipped skills keep their Mythos specialist step.

skills/optimize and skills/redtest ask for an adversarial review that the
maintainers run with Claude Mythos. The owner set that model; an edit that
renames or drops it (as #172 did by mistake) fails here.

Usage: skill_models.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REQUIRED = {
    "skills/optimize/SKILL.md": "The maintainers run this with Claude Mythos before merging",
    "skills/redtest/SKILL.md": "The maintainers run this audit with Claude Mythos before merging",
}


def problems(root=ROOT):
    out = []
    for rel, line in REQUIRED.items():
        path = root / rel
        if not path.is_file() or line not in path.read_text(encoding="utf-8"):
            out.append(f"{rel} no longer says '{line}': the skill's Mythos step is never renamed")
    return out


def main():
    bad = problems()
    for msg in bad:
        print(f"::error::{msg}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
