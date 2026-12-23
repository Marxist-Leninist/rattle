"""Attempt the bounded arithmetic Rattle theorem and typing checks."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
here = Path(__file__).resolve().parent
compiler = Path(os.environ["RATTLE_BIN"]).resolve(strict=True)
source = Path(os.environ["RATTLE_PROOF_SOURCE"]).resolve(strict=True)
cache = Path(os.environ["RATTLE_CORE_CACHE"]).resolve(strict=True)
default_helper = here.parents[1] / "library/child_process/verification/rattle_lifecycle/verify.py"
helper = Path(os.environ.get("RATTLE_PROOF_HELPER", default_helper)).resolve(strict=True)
spec = importlib.util.spec_from_file_location("rattle_proof_tools", helper)
tools = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tools)

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

with tempfile.TemporaryDirectory(prefix="rattle-liveness-bounds-") as directory:
    work = Path(directory)
    deps = cache / "core"
    common = [
        "--crate-name", "liveness_bounds", "--library-crates", "core", "--threads", "1",
        "--checked-logic", str(cache / "checked_logic"),
        "--interface", str(deps / "core.rti"), "--codegen-interface", str(deps / "core.rtc"),
        "--contracts", str(deps / "core.contracts"), *tools.make_logic(source, work),
    ]
    theorem, typing = work / "bounds.theorem", work / "bounds.typing"
    subprocess.run([str(compiler), "theorem", *common, "--output", str(theorem),
                    "--antt", "Lib.antt=" + str(here / "bounds.antt"),
                    str(here / "bounds.rt")], cwd=work, check=True, timeout=120)
    subprocess.run([str(compiler), "typing", *common, "--output", str(typing),
                    str(theorem)], cwd=work, check=True, timeout=120)
    print(json.dumps({"scope": "bounded rank arithmetic and foreign-result arithmetic, not FFI",
                      "theorem": sha(theorem), "typing": sha(typing), "compiler": sha(compiler),
                      "source": sha(here / "bounds.rt"), "proof_source": sha(here / "bounds.antt")}, indent=2))
