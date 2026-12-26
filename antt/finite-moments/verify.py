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
        if proc.returncode != 1 or f"TacticRefused: in `{reject}`" not in proc.stdout:
            raise RuntimeError(f"Unexpected mutation outcome: {reject}\n{proc.stdout[:2000]}")
        return
    if proc.returncode != 0 or "warning:" in proc.stdout:
        raise RuntimeError(proc.stdout[:3000])
    return proc.stdout


paths = ["src/Lib.antt", "example/src/Lib.antt", "antt-project.json",
         "example/antt-project.json", "verify.py"]
report = {"sha256": {p: digest(here / p) for p in paths},
          "checker_sha256": digest(checker), "positive_checks": {},
          "native_extensions": ["nat"], "rejected_by_theorem": []}
check(["fmt", "--check", *paths[:2]])
for folder, count in [("src", 27), ("example/src", 12)]:
    text = check(["check", "--no-cache", "-j", "1", folder])
    if f"{count} declaration(s) admitted, 0 rejected, 0 with holes" not in text:
        raise RuntimeError(text[:2000])
    report["positive_checks"][folder] = dict(admitted=count, cache=False, holes=0, rejected=0)

# Only negative controls may reuse the standard library cache.
mutations = [
    ("young", "2 * a * b ≤ a * a", "3 * a * b ≤ a * a"),
    ("cauchy_schwarz", "dot w f g xs ≤ dot w f f xs", "dot w f g xs + 1 ≤ dot w f f xs"),
    ("centered", "≡ mass w xs * spread w f xs", "≡ 2 * mass w xs * spread w f xs"),
    ("merge_variance", "+ distance2 (mass w ys", "+ 2 * distance2 (mass w ys"),
    ("merge_spread", "ys) + 2 * total w f xs", "ys) + 3 * total w f xs"),
    ("least_squares", "xs ≤ error2 w f g a", "xs + 1 ≤ error2 w f g a"),
]
source = (here / paths[0]).read_text()
project = json.loads((here / "antt-project.json").read_text())
project["mounts"] = {k: str((here / p).resolve()) for k, p in project["mounts"].items()}
with tempfile.TemporaryDirectory(prefix="finite-moments-") as tmp:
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
