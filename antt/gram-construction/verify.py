# SPDX-License-Identifier: Apache-2.0
"""Check the imported mathematical results and require specific proof failures."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

here = Path(__file__).resolve().parent
checker = Path(shutil.which(os.environ.get("ANTT", "antt")) or "antt").resolve()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(args, folder=here, *, reject=None):
    proc = subprocess.run([checker, *args], cwd=folder, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, timeout=180)
    if reject is not None:
        if proc.returncode != 1 or not any(f"{e}: in `{reject}`" in proc.stdout for e in ("TacticRefused", "TypeMismatch", "BoundaryMismatch")):
            raise RuntimeError(f"Unexpected mutation outcome: {reject}\n{proc.stdout[:2000]}")
        return
    if proc.returncode != 0 or "warning:" in proc.stdout:
        raise RuntimeError(proc.stdout[:3000])
    return proc.stdout


paths = ["src/Lib.antt", "antt-project.json", "verify.py", "../finite-moments/src/Lib.antt"]
report = {"sha256": {p: digest(here / p) for p in paths},
          "checker_sha256": digest(checker), "positive_checks": {},
          "native_extensions": ["nat"], "rejected_by_theorem": []}
check(["fmt", "--check", paths[0]])
for folder, count in [("src", 42)]:
    text = check(["check", "--no-cache", "-j", "1", folder])
    if f"{count} declaration(s) admitted, 0 rejected, 0 with holes" not in text:
        raise RuntimeError(text[:2000])
    report["positive_checks"][folder] = dict(admitted=count, cache=False, holes=0, rejected=0)

# Only negative controls may reuse the standard library cache.
mutations = [
    ("copies_dot", "≡ n * f t * g t", "≡ (n + 1) * f t * g t"),
    ("realize_positive", "d + b * b ≡ a * c", "d + b * b ≡ a * c + 1"),
    ("determinant", "Realization a b c q → b * b ≤", "Realization a b c q → b * b + 1 ≤"),
    ("residual", "+ 2 * a * b * norm2 w", "+ 3 * a * b * norm2 w"),
    ("signed_cauchy", "k h ts) ≤ norm2", "k h ts) + 1 ≤ norm2"),
    ("covariance_gram", "≤ spread w f ts * spread w g ts", "+ 1 ≤ spread w f ts * spread w g ts"),
    ("provenance", "s.4 + x t * y t", "s.4 + x t * x t"),
    ("sumsq_bound", "dot one f f ts ≤ total one", "dot one f f ts + 1 ≤ total one"),
    ("prefix_bounds", ".1 ≤ 32256", ".1 ≤ 32255"),
    ("final_bounds", ".1 ≤ 32768", ".1 ≤ 32767"),
    ("signed_determinant", "Signed a p r c q → distance2 p r ≤", "Signed a p r c q → distance2 p r + 1 ≤"),
]
source = (here / paths[0]).read_text()
project = json.loads((here / "antt-project.json").read_text())
project["mounts"] = {k: str((here / p).resolve()) for k, p in project["mounts"].items()}
with tempfile.TemporaryDirectory(prefix="gram-construction-") as tmp:
    root = Path(tmp)
    (root / "src").mkdir()
    (root / "antt-project.json").write_text(json.dumps(project))
    for name, before, after in mutations:
        if source.count(before) != 1:
            raise RuntimeError("Mutation did not apply uniquely: " + name)
        (root / paths[0]).write_text(source.replace(before, after))
        check(["check", "-j", "1", "src"], root, reject=name)
        report["rejected_by_theorem"].append(name)
print(json.dumps(report, indent=2))
