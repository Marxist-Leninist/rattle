# SPDX-License-Identifier: Apache-2.0
"""Produce fresh core objects, then check all of them using both AnTT kernels."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

root = Path(__file__).resolve().parent.parent
front = Path(shutil.which(os.environ.get("ANTT", "antt")) or "antt").resolve()
core = Path(shutil.which(os.environ.get("ANTT_CORE", "antt-core")) or "antt-core").resolve()
modules = {"gram-construction": 42, "real-gram": 44, "gram-matrix": 36}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(cmd, cwd):
    p = subprocess.run(cmd, cwd=cwd, env=env, timeout=1200,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if p.returncode or "warning:" in p.stdout:
        raise RuntimeError(p.stdout[-2500:])
    return p.stdout


with tempfile.TemporaryDirectory(prefix="gram-kernel-") as name:
    cache = Path(name).resolve()
    env = dict(os.environ, ANTT_CACHE_DIR=str(cache))
    for folder, count in modules.items():
        body = run([front, "check", "-j", "1", "src"], root / folder)
        if f"{count} declaration(s) admitted, 0 rejected, 0 with holes" not in body:
            raise RuntimeError(body)
    objects = list(cache.rglob("*.oantt"))
    manifest = {p: sha(p) for p in objects}
    if not manifest:
        raise RuntimeError("no core objects")
    result = run([core, "--kernel", "both", "--allow-native-ext", "nat", cache], root)
    if result.count("kernel:") < 2 or manifest != {p: sha(p) for p in cache.rglob("*.oantt")}:
        raise RuntimeError(result[-2000:])
    print(json.dumps({"frontend": sha(front), "core": sha(core), "input_modules": {
        k: sha(root / k / "src" / "Lib.antt") for k in modules}, "declarations": modules,
        "native_extensions": ["nat"], "extra_axioms": [], "object_count": len(objects),
        "kernel_report": result.replace(str(cache), "CACHE").splitlines()}, indent=2))
