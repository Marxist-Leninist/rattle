# SPDX-License-Identifier: Apache-2.0
"""Check both projects cold and require six targeted false variants to fail."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

root = Path(__file__).resolve().parent
binary = shutil.which(os.environ.get("ANTT", "antt"))
if not binary:
    raise SystemExit("Set ANTT to the path to antt or put antt on PATH.")
checker = Path(binary).resolve()
paths = ("src/Lib.antt", "example/src/Lib.antt", "antt-project.json",
         "example/antt-project.json", "verify.py")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(*args, cwd=root, reject=None):
    job = subprocess.run([checker, *args], cwd=cwd, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, timeout=240)
    if reject:
        error = re.search(r"^src/Lib\.antt:\d+:\d+: (\w+): in `" +
                          re.escape(reject) + r"`:", job.stdout, re.M)
        if (job.returncode != 1 or not error or error[1] not in
                {"TypeMismatch", "TacticRefused", "RewriteNoOccurrence", "UnsolvedMetas"}):
            raise RuntimeError(f"Unexpected result for {reject}\n{job.stdout[:1200]}")
        return error[1]
    if job.returncode or "warning:" in job.stdout:
        raise RuntimeError(job.stdout[:2000])
    return job.stdout


report = {"sha256": {p: digest(root / p) for p in paths},
          "checker_sha256": digest(checker), "native_extensions": ["nat"],
          "positive_checks": {}, "rejected_by_theorem": {}}
run("fmt", "--check", *paths[:2])
args = ["check", "--process-memory", "3500MiB", "-j", "1"]
for folder, count in [("src", 36), ("example/src", 8)]:
    output = run(*args, "--no-cache", folder)
    if f"{count} declaration(s) admitted, 0 rejected, 0 with holes" not in output:
        raise RuntimeError(output[:2000])
    report["positive_checks"][folder] = dict(admitted=count, cache=False, holes=0, rejected=0)

# Negative cases may cache imports. A crash or an unrelated error never passes.
mutations = [
    ("adjoint", "≡ dot u (matvec (transpose X) v m) n", "≡ dot u (matvec X v m) n"),
    ("matmul-assoc", "≡ matmul X (matmul Y Z n) m", "≡ matmul X (matmul Z Y n) m"),
    ("gram-form", "≡ dot (matvec X u n) (matvec X v n) m", "≡ dot (matvec X u n) (matvec X u n) m"),
    ("weighted-form", "≡ weighted-dot w (matvec X u n) (matvec X v n) m", "≡ weighted-dot w (matvec X u n) (matvec X u n) m"),
    ("loss-gap", "m n + form (weighted-gram X w m) d d n", "m n - form (weighted-gram X w m) d d n"),
    ("congruence-entry", "≡ form G (transpose X i) (transpose X j) m", "≡ form G (transpose X i) (transpose X i) m"),
]
source = (root / paths[0]).read_text()
project = json.loads((root / "antt-project.json").read_text())
project["mounts"] = {k: str((root / p).resolve()) for k, p in project["mounts"].items()}
with tempfile.TemporaryDirectory(prefix="gram-matrix-") as tmp:
    tmp = Path(tmp)
    (tmp / "src").mkdir()
    (tmp / "antt-project.json").write_text(json.dumps(project))
    for name, before, after in mutations:
        if source.count(before) != 1:
            raise RuntimeError(f"Non-unique mutation for {name}")
        (tmp / paths[0]).write_text(source.replace(before, after))
        report["rejected_by_theorem"][name] = run(*args, "src", cwd=tmp, reject=name)
print(json.dumps(report, indent=2))
