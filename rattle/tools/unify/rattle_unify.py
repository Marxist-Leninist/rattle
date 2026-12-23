#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unified Rattle code + proof gate.

Merges Rattle's separated coding (compilation/verdict/run) and proving
(contracts/theorem/typing) steps into a single fail-closed entrypoint.

Policy:
  - Proofs are MANDATORY by default. There is no implicit --unproved fallback.
  - Emits a verified binary/theorem artifact ONLY when every required proof,
    typing check, and verdict compilation succeeds.
  - On any failure (unproved obligation, violated contract, mutant, typing or
    compiler error), removes any candidate artifact, writes a structured JSON
    receipt with status="FAILED", and exits with RC=1.
  - Pure Rattle faithful: shells out directly to the pinned Rattle compiler
    with zero mocks, zero proof weakening, and zero Rust substitutions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple


DEFAULT_COMPILER = "/opt/sg-private/rattle-toolchain-20261219/compiler"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def tail_text(text: str, max_lines: int = 25, max_chars: int = 2500) -> str:
    lines = text.splitlines()
    joined = "\n".join(lines[-max_lines:])
    if len(joined) > max_chars:
        joined = joined[-max_chars:]
    return joined


def load_logic_args(path: Path) -> List[str]:
    raw = path.read_text(encoding="utf-8")
    tokens: List[str] = []
    for line in raw.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        tokens.extend(shlex.split(s))
    return tokens


def discover_inputs(target: Path) -> Tuple[Path, List[Tuple[str, Path]], List[Tuple[str, Path]]]:
    """Discover root .rt file, specs/*.antt, and proofs/*.antt."""
    specs: List[Tuple[str, Path]] = []
    proofs: List[Tuple[str, Path]] = []

    if target.is_file():
        root_rt = target.resolve()
        parent = root_rt.parent
        spec_dir = parent / "specs"
        proof_dir = parent / "proofs"
        sibling_lib = parent / "Lib.antt"
        if spec_dir.is_dir():
            for p in sorted(spec_dir.glob("*.antt")):
                specs.append((p.name, p.resolve()))
        if proof_dir.is_dir():
            for p in sorted(proof_dir.glob("*.antt")):
                proofs.append((p.name, p.resolve()))
        elif sibling_lib.is_file():
            proofs.append((sibling_lib.name, sibling_lib.resolve()))
        return root_rt, specs, proofs

    if not target.is_dir():
        raise FileNotFoundError(f"Target does not exist: {target}")

    base = target.resolve()
    candidates = [
        base / "src" / "main.rt",
        base / "src" / "lib.rt",
        base / "main.rt",
        base / "lib.rt",
    ]
    root_rt = next((c for c in candidates if c.is_file()), None)
    if root_rt is None:
        rt_files = sorted((base / "src").glob("*.rt")) if (base / "src").is_dir() else sorted(base.glob("*.rt"))
        if len(rt_files) == 1:
            root_rt = rt_files[0]
        else:
            raise FileNotFoundError(
                f"Could not find unique root .rt file under {base} "
                f"(checked src/main.rt, src/lib.rt, main.rt, lib.rt)"
            )

    spec_dir = base / "specs"
    if spec_dir.is_dir():
        for p in sorted(spec_dir.glob("*.antt")):
            specs.append((p.name, p.resolve()))

    proof_dir = base / "proofs"
    if proof_dir.is_dir():
        for p in sorted(proof_dir.glob("*.antt")):
            proofs.append((p.name, p.resolve()))
    elif (base / "Lib.antt").is_file():
        proofs.append(("Lib.antt", (base / "Lib.antt").resolve()))

    return root_rt, specs, proofs


def run_step(
    cmd: List[str],
    *,
    timeout_s: int,
    max_vmem_kib: Optional[int],
    log_path: Path,
) -> Dict[str, object]:
    t0 = time.monotonic()
    env = os.environ.copy()

    def _preexec() -> None:
        if max_vmem_kib is not None and max_vmem_kib > 0:
            import resource
            limit_bytes = max_vmem_kib * 1024
            resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))

    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout_s,
            env=env,
            preexec_fn=_preexec if max_vmem_kib else None,
        )
        elapsed = round(time.monotonic() - t0, 3)
        log_path.write_text(proc.stdout, encoding="utf-8")
        return {
            "rc": proc.returncode,
            "elapsed_s": elapsed,
            "output_tail": tail_text(proc.stdout),
            "log": str(log_path),
            "cmd": cmd,
        }
    except subprocess.TimeoutExpired as exc:
        elapsed = round(time.monotonic() - t0, 3)
        out = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        log_path.write_text(out + f"\n[TIMEOUT after {timeout_s}s]\n", encoding="utf-8")
        return {
            "rc": 124,
            "elapsed_s": elapsed,
            "output_tail": tail_text(out + f"\n[TIMEOUT after {timeout_s}s]"),
            "log": str(log_path),
            "cmd": cmd,
        }


def build_common_args(args: argparse.Namespace) -> List[str]:
    common: List[str] = [
        "--threads", str(args.threads),
        "--crate-name", args.crate_name,
    ]
    if args.library_crates:
        common.extend(["--library-crates", args.library_crates])
    for item in args.interface:
        common.extend(["--interface", item])
    for item in args.contracts_dep:
        common.extend(["--contracts", item])
    if args.checked_logic:
        common.extend(["--checked-logic", str(Path(args.checked_logic).resolve())])
    if args.logic_hashes:
        common.extend(["--logic-hashes", str(Path(args.logic_hashes).resolve())])
    if args.logic_args_file:
        common.extend(load_logic_args(Path(args.logic_args_file)))
    for item in args.logic:
        common.extend(["--logic", item])
    if args.untracked:
        common.append("--untracked")
    return common


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="rattle-unify",
        description="Unified pure-Rattle compile + prove + typecheck + verdict gate (fail-closed).",
    )
    ap.add_argument("target", help="Path to a Rattle crate directory or root .rt file")
    ap.add_argument("--crate-name", required=True, help="Rattle crate name")
    ap.add_argument("--compiler", default=os.environ.get("RATTLE_COMPILER", DEFAULT_COMPILER))
    ap.add_argument("--out-dir", required=True, help="Output directory for verified artifacts and receipt.json")
    ap.add_argument("--artifact-name", default=None, help="Name of verified executable artifact (for --verdict)")
    ap.add_argument("--verdict", action="store_true", help="Run verdict step to emit a verified native executable")
    ap.add_argument("--run", action="store_true", help="Execute the verified artifact after verdict passes")
    ap.add_argument("--run-args", nargs="*", default=[], help="Arguments passed when --run is enabled")
    ap.add_argument("--library-crates", default="core", help="Comma-separated std library crate names (default: core)")
    ap.add_argument("--interface", action="append", default=[], help="Dependency .rti file (repeatable)")
    ap.add_argument("--contracts-dep", action="append", default=[], help="Dependency .contracts file (repeatable)")
    ap.add_argument("--checked-logic", default=os.environ.get("RATTLE_CHECKED_LOGIC"))
    ap.add_argument("--logic-hashes", default=os.environ.get("RATTLE_LOGIC_HASHES"))
    ap.add_argument("--logic-args-file", default=os.environ.get("RATTLE_LOGIC_ARGS_FILE"))
    ap.add_argument("--logic", action="append", default=[], help="Extra NAME=DIR logic mapping (repeatable)")
    ap.add_argument("--antt", action="append", default=[], help="Explicit NAME=FILE spec/proof override (repeatable)")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--timeout", type=int, default=60, help="Per-step timeout in seconds")
    ap.add_argument("--max-vmem-kib", type=int, default=3145728, help="RLIMIT_AS cap per compiler step (0 disables)")
    ap.add_argument("--untracked", action="store_true", help="Pass --untracked to compiler steps")
    ap.add_argument("--keep-intermediates", action="store_true", help="Keep .theorem/.typing/.contracts intermediates")
    ap.add_argument("--receipt", default=None, help="Custom path for JSON receipt (default: <out-dir>/receipt.json)")
    args = ap.parse_args(argv)

    compiler = Path(args.compiler).resolve()
    if not compiler.is_file() or not os.access(compiler, os.X_OK):
        print(f"[rattle-unify] ERROR: compiler not executable: {compiler}", file=sys.stderr)
        return 1

    target = Path(args.target)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = Path(args.receipt).resolve() if args.receipt else (out_dir / "receipt.json")
    artifact_path = out_dir / (args.artifact_name or args.crate_name)

    # Fail-closed: never leave a stale artifact behind if this run fails.
    if artifact_path.exists():
        artifact_path.unlink()

    try:
        root_rt, specs, proofs = discover_inputs(target)
    except Exception as exc:
        receipt = {
            "tool": "rattle-unify",
            "status": "FAILED",
            "failed_stage": "discover",
            "error": str(exc),
            "crate_name": args.crate_name,
            "target": str(target),
        }
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(f"[rattle-unify] FAIL discover: {exc}", file=sys.stderr)
        return 1

    input_hashes: Dict[str, str] = {str(root_rt): sha256_file(root_rt)}
    antt_args: List[str] = []
    for name, p in specs:
        input_hashes[str(p)] = sha256_file(p)
        antt_args.extend(["--antt", f"{name}={p}"])
    for name, p in proofs:
        input_hashes[str(p)] = sha256_file(p)
        antt_args.extend(["--antt", f"{name}={p}"])
    for explicit in args.antt:
        antt_args.extend(["--antt", explicit])
        if "=" in explicit:
            _, fp = explicit.split("=", 1)
            p = Path(fp).resolve()
            if p.is_file():
                input_hashes[str(p)] = sha256_file(p)

    common = build_common_args(args) + antt_args
    max_vmem = args.max_vmem_kib if args.max_vmem_kib > 0 else None

    work_dir = out_dir if args.keep_intermediates else Path(tempfile.mkdtemp(prefix="rattle_unify_"))
    stages: Dict[str, Dict[str, object]] = {}
    receipt: Dict[str, object] = {
        "tool": "rattle-unify",
        "mode": "verdict" if args.verdict else "theorem+typing",
        "crate_name": args.crate_name,
        "target": str(target.resolve()),
        "root_rt": str(root_rt),
        "compiler": str(compiler),
        "compiler_sha256": sha256_file(compiler),
        "input_hashes": input_hashes,
        "unproved_allowed": False,
        "stages": stages,
        "status": "FAILED",
    }

    def _fail(stage_name: str, msg: str) -> int:
        if artifact_path.exists():
            artifact_path.unlink()
        receipt["status"] = "FAILED"
        receipt["failed_stage"] = stage_name
        receipt["error"] = msg
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(f"[rattle-unify] FAIL stage={stage_name}: {msg}", file=sys.stderr)
        if not args.keep_intermediates and work_dir != out_dir and work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)
        return 1

    try:
        # Stage 1: contracts (when crate provides specs/*.antt)
        contracts_out: Optional[Path] = None
        if specs:
            contracts_out = work_dir / f"{args.crate_name}.contracts"
            res = run_step(
                [str(compiler), "contracts", "--output", str(contracts_out)] + common + [str(root_rt)],
                timeout_s=args.timeout,
                max_vmem_kib=max_vmem,
                log_path=out_dir / f"{args.crate_name}-contracts.log",
            )
            stages["contracts"] = res
            if res["rc"] != 0 or not contracts_out.is_file() or contracts_out.stat().st_size == 0:
                return _fail("contracts", f"contracts failed (rc={res['rc']})")
            res["output_bytes"] = contracts_out.stat().st_size
            res["output_sha256"] = sha256_file(contracts_out)

        # Stage 2: theorem (always required)
        theorem_out = work_dir / f"{args.crate_name}.theorem"
        theorem_cmd = [str(compiler), "theorem", "--output", str(theorem_out)] + common
        if contracts_out is not None:
            theorem_cmd.extend(["--contracts", str(contracts_out)])
        theorem_cmd.append(str(root_rt))
        res = run_step(
            theorem_cmd,
            timeout_s=args.timeout,
            max_vmem_kib=max_vmem,
            log_path=out_dir / f"{args.crate_name}-theorem.log",
        )
        stages["theorem"] = res
        if res["rc"] != 0 or not theorem_out.is_file() or theorem_out.stat().st_size == 0:
            return _fail("theorem", f"theorem failed (rc={res['rc']})")
        res["output_bytes"] = theorem_out.stat().st_size
        res["output_sha256"] = sha256_file(theorem_out)

        # Stage 3: typing (always required)
        typing_out = work_dir / f"{args.crate_name}.typing"
        res = run_step(
            [str(compiler), "typing", "--output", str(typing_out)] + common + [str(theorem_out)],
            timeout_s=args.timeout,
            max_vmem_kib=max_vmem,
            log_path=out_dir / f"{args.crate_name}-typing.log",
        )
        stages["typing"] = res
        if res["rc"] != 0 or not typing_out.is_file() or typing_out.stat().st_size == 0:
            return _fail("typing", f"typing failed (rc={res['rc']})")
        res["output_bytes"] = typing_out.stat().st_size
        res["output_sha256"] = sha256_file(typing_out)

        # Stage 4: verdict (only when emitting a verified executable artifact)
        if args.verdict:
            res = run_step(
                [str(compiler), "verdict", "--output", str(artifact_path)] + common + [str(theorem_out)],
                timeout_s=args.timeout,
                max_vmem_kib=max_vmem,
                log_path=out_dir / f"{args.crate_name}-verdict.log",
            )
            stages["verdict"] = res
            if res["rc"] != 0 or not artifact_path.is_file() or artifact_path.stat().st_size == 0:
                return _fail("verdict", f"verdict failed (rc={res['rc']})")
            os.chmod(artifact_path, 0o755)
            artifact_sha = sha256_file(artifact_path)
            res["output_bytes"] = artifact_path.stat().st_size
            res["output_sha256"] = artifact_sha
            receipt["artifact"] = {
                "path": str(artifact_path),
                "bytes": artifact_path.stat().st_size,
                "sha256": artifact_sha,
            }

            if args.run:
                run_res = run_step(
                    [str(artifact_path)] + list(args.run_args),
                    timeout_s=args.timeout,
                    max_vmem_kib=None,
                    log_path=out_dir / f"{args.crate_name}-run.log",
                )
                stages["run"] = run_res
                if run_res["rc"] != 0:
                    return _fail("run", f"verified artifact exited non-zero (rc={run_res['rc']})")

        receipt["status"] = "VERIFIED"
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(
            f"[rattle-unify] VERIFIED crate={args.crate_name} "
            f"mode={receipt['mode']} receipt={receipt_path}"
        )
        return 0
    finally:
        if not args.keep_intermediates and work_dir != out_dir and work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
