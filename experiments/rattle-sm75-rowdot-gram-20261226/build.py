#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Apply the RowDot extension in a fresh directory and check it with Rattle."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "rattle-gpu-full-isa-zero-axiom-elf-20261225"
CRATE = "rattle_gpu_full_isa_elf"
SOURCE = "src/rattle_gpu_full_isa_v2.rt"
PIN = {
    SOURCE: "0f35fbf9c55c0b2ffcded616a48c7abeb254ce2282238543925d2997fb42625e",
    "proofs/SassFullIsaV2.antt": "121082344c3821a228506b24b7d5b95f55cabf6366529cde1d26ce5d119cf013",
    "proofs/ElfLib.antt": "92fab11d69af6b6a3c41ab96d8e390c72207c4fee36dde208ee72930bcb0cce5",
}


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def run(*args, **kwargs):
    start = time.monotonic()
    print("Starting", args[1] if len(args) > 1 else args[0], flush=True)
    subprocess.run(args, check=True, **kwargs)
    print("Passed in %.2f s" % (time.monotonic() - start), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path, help="New output directory")
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--negative", action="store_true", help="Also prove that selecting the broadcast index is rejected")
    cfg = parser.parse_args()
    base = cfg.base.resolve()
    out = cfg.directory.resolve()
    for name, expected in PIN.items():
        if digest(base / name) != expected:
            raise ValueError(f"Base source mismatch in {name}")
    compiler = Path(os.environ["RATTLE_GPU_COMPILER"]).resolve()
    core = Path(os.environ["RATTLE_GPU_CORE"]).resolve()
    logicdir = Path(os.environ["RATTLE_GPU_CHECKED_LOGIC"]).resolve()
    profile = json.loads(Path(os.environ["RATTLE_GPU_PROFILE"]).read_text())
    host = Path(os.environ["RATTLE_GPU_HOST_LOGIC"]).resolve()
    out.mkdir()
    for folder in ("src", "proofs"):
        shutil.copytree(base / folder, out / folder)
    shutil.copyfile(base / "results/cubin_manifest.json", out / "baseline.json")
    os.chdir(out)
    run("patch", "--batch", "--fuzz=0", "-p1", "-i", HERE / "rowdot.patch")
    logic = ["--checked-logic", logicdir, "--logic-hashes", Path(os.environ["RATTLE_GPU_LOGIC_HASHES"]).resolve()]
    for name, path in profile["logic"]:
        logic.extend(["--logic", f"{name}={path}"])
    logic.extend(["--logic", f"RattleLinuxHost={host}"])
    unit = ["--threads", "1", "--crate-name", CRATE, "--library-crates", "core"]
    interface = ["--interface", core / "core.rti"]
    theory = [*unit, *interface, "--contracts", core / "core.contracts", *logic]
    spec = ["--spec", "Lib.antt=proofs/SpecLib.antt"]
    for name in ("GpuFp32RoundingContracts", "GpuSfuAndDotContracts", "SassFullIsaV2"):
        spec.extend(["--spec", f"{name}.antt=proofs/{name}.antt"])
    spec.extend(["--antt", "Invariants.antt=proofs/ElfInvariants.antt", "--antt", "Lib.antt=proofs/ElfLib.antt"])

    run(compiler, "theorem", *theory, *spec, "--output", "rowdot.theorem", SOURCE)
    run(compiler, "typing", *theory, "--output", "rowdot.typing", "rowdot.theorem")
    verdict = [compiler, "verdict", "-O3", "--no-fallback", *unit, *logic]
    proofs = [core / "core.theorem", "rowdot.theorem"]
    run(*verdict, "--output", "rowdot.elf", *proofs)
    run("./rowdot.elf", timeout=5)
    run(compiler, "bodies", *unit, *interface, "--codegen-interface", core / "core.rtc",
        "--output", "rowdot.rtb", SOURCE)
    run(compiler, "object", "-O3", "--no-fallback", *unit, "--output", "rowdot.rto", "rowdot.rtb")
    run(compiler, "imports", "--library", "--crate-name", CRATE, "--output", "rowdot.o",
        core / "core.rto", "rowdot.rto")
    run("cc", "-shared", "-Wl,-z,nodelete", "rowdot.o", "-pthread", "-o", "base.so")
    run(*verdict, "--image", "base.so", "--output", "rowdot.so", *proofs)
    receipt = {
        "compiler_sha256": digest(compiler),
        "core_sha256": digest(core / "core.theorem"),
        "logic_sha256": digest(Path(os.environ["RATTLE_GPU_LOGIC_HASHES"]).resolve()),
        "patch_sha256": digest(HERE / "rowdot.patch"),
        "standalone_axioms_file": Path("rowdot.elf.axioms").exists(),
        "shared_axioms_file": Path("rowdot.so.axioms").exists(),
        "outputs": {n: digest(n) for n in ("rowdot.elf", "rowdot.so", "rowdot.theorem", "rowdot.typing", *PIN)},
    }
    if cfg.negative:
        original = Path(SOURCE).read_text()
        marker = "const_word(0x7625, 4, 8, 0x170)"
        if original.count(marker) != 1:
            raise ValueError("The RowDot row index was not uniquely identified")
        mutant = original.replace(marker, "const_word(0x7625, 4, 0, 0x170)")
        Path("mutant.rt").write_text(mutant)
        p = subprocess.run([compiler, "theorem", *theory, *spec, "--output", "mutant.theorem", "mutant.rt"],
                           text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        Path("mutant.log").write_text(p.stdout)
        if p.returncode != 1 or Path("mutant.theorem").exists() or "put_rowdot-put_verified_rowdot-requires" not in p.stdout:
            raise RuntimeError("Check mutant.log for unexpected rejection or acceptance")
        receipt["broadcast_index_rejected"] = True
    Path("build.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
