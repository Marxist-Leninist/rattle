#!/usr/bin/env python3
# Copyright 2026 ScAGI / Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Native Windows MIR Verdict runner for Rattle (NO WSL, NO Bazel required).

Drives native Windows `rattle.exe` (which links `rattle_host.dll` with AnTT) to:
  1. Generate `windows_logic.hashes` for all 43 AnTT libraries from `rattle/bazel/BUILD.bazel`
     (16 compiler_logic + 22 stated_logic including RattleWindows + 4 logic + RattleWindowsHost).
  2. Check and cache `checked_windows_logic` via `rattle.exe @words`.
  3. Prove and cache `core` (`--sliced`) for `--target x86_64-windows`.
  4. Prove any library + binary crate chain for `--target x86_64-windows` and emit an honest
     machine-checked Windows MIR verdict (supporting both Windows win64 FFI axioms and 0-axiom
     pure-Rattle programs).
  5. Run the full `rattle/tests/windows/proved/sum` positive + negative mutant test suite natively.
"""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time


SYMLINK_RE = re.compile(r"^(\.\./|\./)[\w./%-]+\s*$")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def resolve_git_symlink(path: Path, max_hops: int = 8) -> Path:
    cur = path
    for _ in range(max_hops):
        if cur.is_symlink():
            cur = cur.resolve()
            continue
        if cur.is_file() and cur.stat().st_size < 300:
            try:
                txt = cur.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                return cur
            if SYMLINK_RE.match(txt):
                target = (cur.parent / txt.strip()).resolve()
                if target.exists():
                    cur = target
                    continue
        return cur
    return cur


def strip_model_header(raw: bytes) -> bytes:
    lines = raw.splitlines(keepends=True)
    header_len = 0
    for idx, ln in enumerate(lines):
        if idx == 0 and not ln.startswith(b"-- Copyright "):
            break
        if not re.match(rb"^--( [^\r\n]*)?\r?\n?$", ln):
            break
        header_len = idx + 1
        if ln.startswith((b"-- SPDX-License-Identifier: ", b"-- Modified by ")):
            break
    return b"".join(lines[header_len:])


def write_call_table(rattle_dir: Path, out_src: Path) -> None:
    if out_src.parent.exists():
        shutil.rmtree(out_src.parent)
    out_src.mkdir(parents=True, exist_ok=True)
    x86_model = Path(os.environ.get("X86_MODEL", str(rattle_dir.parent / "x86-model")))
    lock_path = rattle_dir / "logic" / "linux" / "table" / "model.lock"
    modules: list[str] = []
    for line in lock_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected_sum, rel_file = line.split(None, 1)
        parts = rel_file.split("/")
        module = "/".join(parts[3:])
        modules.append(module)
        src_file = resolve_git_symlink(x86_model / rel_file)
        body_lf = strip_model_header(src_file.read_bytes()).replace(b"\r\n", b"\n")
        actual = sha256_bytes(body_lf)
        if actual != expected_sum:
            raise RuntimeError(f"{rel_file} hash mismatch vs model.lock: {actual} != {expected_sum}")
        rewritten = re.sub(rb"\bX86(?:User)?\.([A-Z])", rb"RattleCallTable.\1", body_lf)
        dst_file = out_src / module
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        dst_file.write_bytes(rewritten)

    for module in modules:
        parent = out_src
        for part in module[:-5].split("/"):
            if not Path(str(parent) + ".antt").exists():
                lib_file = parent / "Lib.antt"
                existing = lib_file.read_text(encoding="utf-8").splitlines() if lib_file.exists() else []
                decl = f"pub mod {part}"
                if decl not in existing:
                    with lib_file.open("ab") as f:
                        f.write((decl + "\n").encode("utf-8"))
            parent = parent / part


def hash_library(name: str, folder: Path) -> str:
    rel_files = sorted(
        p.relative_to(folder).as_posix()
        for p in folder.rglob("*.antt")
        if p.is_file()
    )
    chunks: list[bytes] = []
    for rf in rel_files:
        data = resolve_git_symlink(folder / rf).read_bytes()
        if b"\r\n" in data:
            raise RuntimeError(f"{folder / rf} contains CRLF line endings; convert to LF before proving")
        chunks.append(data)
        chunks.append(b"\x00")
    total_len = sum(len(c) for c in chunks)
    h = hashlib.sha256()
    h.update(struct.pack("<Q", total_len))
    for c in chunks:
        h.update(c)
    return " ".join([name, h.hexdigest(), *rel_files])


def parse_windows_logic_entries(rattle_dir: Path) -> list[tuple[str, str]]:
    """Parse compiler_logic, stated_logic, logic, and windows_logic from rattle/bazel/BUILD.bazel."""
    bazel_text = (rattle_dir / "bazel" / "BUILD.bazel").read_text(encoding="utf-8")
    wanted = ("compiler_logic", "stated_logic", "logic", "windows_logic")
    blocks: dict[str, list[tuple[str, str]]] = {w: [] for w in wanted}
    current: str | None = None
    for line in bazel_text.splitlines():
        m_name = re.search(r'name = "(compiler_logic|stated_logic|logic|windows_logic)"', line)
        if m_name:
            current = m_name.group(1)
            continue
        if current is not None and line.startswith(")"):
            current = None
            continue
        if current is not None:
            m = re.search(r'"//([^"]*)": "([^"]*)"', line)
            if m:
                blocks[current].append((m.group(1), m.group(2)))
    entries: list[tuple[str, str]] = []
    for w in wanted:
        if not blocks[w]:
            raise RuntimeError(f"Failed to parse `{w}` block from {rattle_dir / 'bazel/BUILD.bazel'}")
        entries.extend(blocks[w])
    return entries


def resolve_logic_folder(rattle_dir: Path, work_dir: Path, raw_folder: str) -> Path:
    repo_root = rattle_dir.parent
    if raw_folder == "antt:std":
        return repo_root / "antt/lib/src"
    if raw_folder == "antt:native":
        return repo_root / "antt/lib/native/src"
    if raw_folder == "antt:text":
        return repo_root / "antt/lib/native-text/src"
    if raw_folder == "antt:reals":
        return repo_root / "antt/lib/reals/src"
    if raw_folder == "antt:reals_classical":
        return repo_root / "antt/lib/reals-classical/src"
    if raw_folder.startswith("antt:"):
        return repo_root / "antt/port" / raw_folder[5:] / "src"
    if raw_folder == "logic/linux/table":
        return work_dir / "call-table/src"
    return rattle_dir / raw_folder / "src"


def posix(path: Path) -> str:
    return path.resolve().as_posix()


def run_rattle(
    rattle_exe: Path,
    words: list[str],
    cwd: Path,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Invoke `rattle.exe` via `@FILE` so Windows' 32,767-char CLI limit is never hit."""
    with tempfile.TemporaryDirectory(prefix="rattle-win-prove-") as tmp:
        words_file = Path(tmp) / "args.txt"
        words_file.write_bytes(("".join(w + "\n" for w in words)).encode("utf-8"))
        res = subprocess.run(
            [str(rattle_exe), f"@{posix(words_file)}"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    if check and res.returncode != 0:
        msg = f"rattle {' '.join(words[:4])} failed (exit {res.returncode}):\n{res.stderr}{res.stdout}"
        raise RuntimeError(msg)
    return res


def copy_deref_antt_tree(src: Path, dst: Path) -> None:
    """Copy `.antt` files from `src` to `dst`, resolving OS symlinks and Git text-file symlinks and normalizing LF."""
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for p in sorted(src.rglob("*.antt")):
        if not p.is_file():
            continue
        rel = p.relative_to(src)
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        real = resolve_git_symlink(p)
        target.write_bytes(real.read_bytes().replace(b"\r\n", b"\n"))


def copy_deref_crate(src: Path, dst: Path) -> None:
    """Copy a crate tree (`src/`, `specs/`, `proofs/`, `lemmas/`) dereferencing Git text symlinks."""
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for sub in ("src", "specs", "proofs", "lemmas"):
        s = src / sub
        if not s.exists():
            continue
        for p in sorted(s.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(src)
            target = dst / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            real = resolve_git_symlink(p)
            target.write_bytes(real.read_bytes().replace(b"\r\n", b"\n"))


def compiler_stamp(rattle_exe: Path) -> str:
    """Fingerprint rattle.exe and its sibling rattle_host.dll so AnTT caches invalidate automatically on rebuild."""
    parts = [f"rattle.exe={sha256_bytes(rattle_exe.read_bytes())}"]
    dll = rattle_exe.with_name("rattle_host.dll")
    if dll.is_file():
        parts.append(f"rattle_host.dll={sha256_bytes(dll.read_bytes())}")
    return "\n".join(parts) + "\n"


def ensure_compiler_cache(rattle_exe: Path, work_dir: Path, force: bool) -> bool:
    """Return True if cached logic/core artifacts must be rebuilt for this compiler binary."""
    work_dir.mkdir(parents=True, exist_ok=True)
    stamp_path = work_dir / ".compiler_stamp"
    cur = compiler_stamp(rattle_exe)
    if not force and stamp_path.is_file() and stamp_path.read_text(encoding="utf-8") == cur:
        return False
    for stale in (work_dir / "checked_windows_logic", work_dir / "core"):
        if stale.exists():
            shutil.rmtree(stale)
    stamp_path.write_text(cur, encoding="utf-8", newline="\n")
    return True


def ensure_windows_logic(
    rattle_exe: Path,
    rattle_dir: Path,
    work_dir: Path,
    threads: int,
    force: bool = False,
) -> tuple[Path, list[tuple[str, Path]], Path]:
    """Prepare `windows_logic.hashes` and `checked_windows_logic` under `work_dir`."""
    force = ensure_compiler_cache(rattle_exe, work_dir, force) or force
    work_dir.mkdir(parents=True, exist_ok=True)
    call_table_src = work_dir / "call-table/src"
    if force or not (call_table_src / "Lib.antt").is_file():
        write_call_table(rattle_dir, call_table_src)

    entries = parse_windows_logic_entries(rattle_dir)
    staged_root = work_dir / "staged-logic"
    libs: list[tuple[str, Path]] = []
    hash_lines: list[str] = []
    for raw_folder, lib_name in entries:
        src_folder = resolve_logic_folder(rattle_dir, work_dir, raw_folder)
        if not src_folder.is_dir():
            raise FileNotFoundError(f"Missing logic library folder {src_folder} for {lib_name}")
        staged_folder = staged_root / lib_name
        copy_deref_antt_tree(src_folder, staged_folder)
        libs.append((lib_name, staged_folder))
        hash_lines.append(hash_library(lib_name, staged_folder))

    hashes_file = work_dir / "windows_logic.hashes"
    hashes_text = "\n".join(hash_lines) + "\n"
    hashes_file.write_bytes(hashes_text.encode("utf-8"))

    checked_dir = work_dir / "checked_windows_logic"
    stamp_file = checked_dir / "libraries"
    expected_stamp = hashes_text.encode("utf-8") + b"\x00"
    if not force and stamp_file.is_file() and stamp_file.read_bytes() == expected_stamp:
        print(f"[logic] cached checked_windows_logic ({len(libs)} libraries) up to date", flush=True)
        return hashes_file, libs, checked_dir

    if checked_dir.exists():
        shutil.rmtree(checked_dir)
    t0 = time.monotonic()
    print(f"[logic] checking {len(libs)} AnTT libraries (incl. RattleWindows + RattleWindowsHost)...", flush=True)
    words = [
        "logic",
        "--crate-name", "core",
        "--library-crates", "core",
        "--threads", str(threads),
        "--output", posix(checked_dir),
        "--untracked",
        "--logic-hashes", posix(hashes_file),
    ]
    for name, folder in libs:
        words.extend(["--logic", f"{name}={posix(folder)}"])
    run_rattle(rattle_exe, words, cwd=work_dir, check=True)
    print(f"[logic] verified {len(libs)} libraries in {time.monotonic() - t0:.1f}s", flush=True)
    return hashes_file, libs, checked_dir


def antt_files_in(folder: Path, option: str, prefix: str = "") -> list[str]:
    if not folder.is_dir():
        return []
    out: list[str] = []
    for p in sorted(folder.rglob("*.antt")):
        if p.is_file():
            rel = p.relative_to(folder).as_posix()
            out.extend([option, f"{prefix}{rel}={posix(p)}"])
    return out


def logic_flags(hashes_file: Path, libs: list[tuple[str, Path]], checked_dir: Path) -> list[str]:
    flags = [
        "--untracked",
        "--logic-hashes", posix(hashes_file),
        "--checked-logic", posix(checked_dir),
    ]
    for name, folder in libs:
        flags.extend(["--logic", f"{name}={posix(folder)}"])
    return flags


def parse_unproved_modules(crate_dir: Path) -> list[str]:
    """Read `unproved = [...]` from `BUILD.bazel` when present (e.g. `library/core`)."""
    bazel = crate_dir / "BUILD.bazel"
    if not bazel.is_file():
        return []
    m = re.search(r"unproved\s*=\s*\[(.*?)\]", bazel.read_text(encoding="utf-8"), flags=re.S)
    if not m:
        return []
    return re.findall(r'"([^"]+)"', m.group(1))


def prove_crate(
    rattle_exe: Path,
    crate_name: str,
    crate_dir: Path,
    deps: list[tuple[str, Path]],
    out_dir: Path,
    hashes_file: Path,
    libs: list[tuple[str, Path]],
    checked_dir: Path,
    threads: int,
    sliced: bool = False,
    unproved_modules: list[str] | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str] | None:
    """Build interface, codegen-interface, contracts/theorem/typing for one crate on x86_64-windows."""
    out_dir.mkdir(parents=True, exist_ok=True)
    lib_root = crate_dir / "src/lib.rt"
    bin_root = crate_dir / "src/main.rt"
    if lib_root.is_file():
        root = lib_root
        is_bin = False
    elif bin_root.is_file():
        root = bin_root
        is_bin = True
    else:
        raise FileNotFoundError(f"Crate `{crate_name}` has neither src/lib.rt nor src/main.rt in {crate_dir}")

    dep_src: list[str] = []
    dep_contracts: list[str] = []
    for dname, dout in deps:
        dep_src.extend([
            "--interface", posix(dout / f"{dname}.interface"),
            "--codegen-interface", posix(dout / f"{dname}.codegen-interface"),
        ])
        dep_contracts.extend(["--contracts", posix(dout / f"{dname}.contracts")])

    base_flags = [
        "--target", "x86_64-windows",
        "--library-crates", "core",
        "--crate-name", crate_name,
        "--threads", str(threads),
    ]
    lflags = logic_flags(hashes_file, libs, checked_dir)

    for step in ("interface", "codegen-interface"):
        res = run_rattle(
            rattle_exe,
            [step, *base_flags, "--output", posix(out_dir / f"{crate_name}.{step}"), *dep_src, posix(root)],
            cwd=out_dir,
            check=check,
        )
        if res.returncode != 0:
            return res

    if is_bin:
        specs = antt_files_in(crate_dir / "specs", "--spec")
        proofs = antt_files_in(crate_dir / "proofs", "--antt")
        res = run_rattle(
            rattle_exe,
            [
                "theorem", *base_flags,
                "--output", posix(out_dir / f"{crate_name}.theorem"),
                *dep_src, posix(root), *dep_contracts,
                *specs, *proofs, *lflags,
            ],
            cwd=out_dir,
            check=check,
        )
        return res

    specs_antt = antt_files_in(crate_dir / "specs", "--antt")
    impls_antt: list[str] = []
    proofs_dir = crate_dir / "proofs"
    if proofs_dir.is_dir():
        for p in sorted(proofs_dir.rglob("*.antt")):
            rel = p.relative_to(proofs_dir).as_posix()
            if rel.startswith("Impls"):
                impls_antt.extend(["--antt", f"../proofs/{rel}={posix(p)}"])
    res = run_rattle(
        rattle_exe,
        [
            "contracts", *base_flags,
            "--output", posix(out_dir / f"{crate_name}.contracts"),
            *dep_src, posix(root), *dep_contracts,
            *specs_antt, *impls_antt, *lflags,
        ],
        cwd=out_dir,
        check=check,
    )
    if res.returncode != 0:
        return res

    proofs_antt = antt_files_in(proofs_dir, "--antt")
    sliced_flags = ["--sliced"] if sliced else []
    unproved_flags: list[str] = []
    for mod in (unproved_modules if unproved_modules is not None else parse_unproved_modules(crate_dir)):
        unproved_flags.extend(["--unproved-module", mod])
    res = run_rattle(
        rattle_exe,
        [
            "theorem", *base_flags,
            "--output", posix(out_dir / f"{crate_name}.theorem"),
            *sliced_flags, *unproved_flags, *dep_src, posix(root), *dep_contracts,
            "--contracts", posix(out_dir / f"{crate_name}.contracts"),
            *proofs_antt, *lflags,
        ],
        cwd=out_dir,
        check=check,
    )
    if res.returncode != 0:
        return res

    if sliced:
        shutil.copy2(out_dir / f"{crate_name}.theorem", out_dir / f"{crate_name}.typing")
        return res

    res = run_rattle(
        rattle_exe,
        [
            "typing", *base_flags,
            "--output", posix(out_dir / f"{crate_name}.typing"),
            *dep_contracts, posix(out_dir / f"{crate_name}.theorem"), *lflags,
        ],
        cwd=out_dir,
        check=check,
    )
    return res


def ensure_core(
    rattle_exe: Path,
    rattle_dir: Path,
    work_dir: Path,
    hashes_file: Path,
    libs: list[tuple[str, Path]],
    checked_dir: Path,
    threads: int,
    force: bool = False,
) -> Path:
    core_out = work_dir / "core"
    needed = ("core.interface", "core.codegen-interface", "core.contracts", "core.theorem", "core.typing")
    if not force and all((core_out / f).is_file() for f in needed):
        print(f"[core] cached sliced Windows core proof up to date in {core_out}", flush=True)
        return core_out

    if core_out.exists():
        shutil.rmtree(core_out)
    staged_core = work_dir / "staged-core"
    core_src = rattle_dir / "library/core"
    copy_deref_crate(core_src, staged_core)
    core_unproved = parse_unproved_modules(core_src)
    t0 = time.monotonic()
    print(f"[core] proving sliced `core` for x86_64-windows (unproved={len(core_unproved)} modules)...", flush=True)
    prove_crate(
        rattle_exe=rattle_exe,
        crate_name="core",
        crate_dir=staged_core,
        deps=[],
        out_dir=core_out,
        hashes_file=hashes_file,
        libs=libs,
        checked_dir=checked_dir,
        threads=threads,
        sliced=True,
        unproved_modules=core_unproved,
        check=True,
    )
    print(f"[core] proved sliced `core` in {time.monotonic() - t0:.1f}s", flush=True)
    return core_out


def run_verdict(
    rattle_exe: Path,
    main_crate: str,
    theorems: list[Path],
    axioms: list[str],
    output_file: Path,
    hashes_file: Path,
    libs: list[tuple[str, Path]],
    checked_dir: Path,
    threads: int,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    words = [
        "verdict",
        "--target", "x86_64-windows",
        "--library-crates", "core",
        "--crate-name", main_crate,
        "--threads", str(threads),
        "--output", posix(output_file),
    ]
    for ax in axioms:
        words.extend(["--axiom", ax])
    words.extend(posix(t) for t in theorems)
    words.extend(logic_flags(hashes_file, libs, checked_dir))
    return run_rattle(rattle_exe, words, cwd=output_file.parent, check=check)


def cmd_verify_sum(
    rattle_exe: Path,
    rattle_dir: Path,
    work_dir: Path,
    threads: int,
    force: bool,
) -> None:
    """Run positive + negative mutant verification of `rattle/tests/windows/proved/sum` natively on Windows."""
    hashes_file, libs, checked_dir = ensure_windows_logic(rattle_exe, rattle_dir, work_dir, threads, force=force)
    core_out = ensure_core(rattle_exe, rattle_dir, work_dir, hashes_file, libs, checked_dir, threads, force=force)

    proved_root = rattle_dir / "tests/windows/proved"
    expected = (proved_root / "sum.verdict.txt").read_text(encoding="utf-8")

    with tempfile.TemporaryDirectory(prefix="rattle-verify-sum-") as tmp:
        tmp_path = Path(tmp)
        winapi_src = tmp_path / "winapi"
        sum_src = tmp_path / "sum"
        out_dir = tmp_path / "out"
        shutil.copytree(proved_root / "winapi", winapi_src)
        shutil.copytree(proved_root / "sum", sum_src)

        t0 = time.monotonic()
        print("[verify-sum] 1/5 proving winapi + sum for x86_64-windows...", flush=True)
        prove_crate(rattle_exe, "winapi", winapi_src, [("core", core_out)], out_dir, hashes_file, libs, checked_dir, threads)
        prove_crate(rattle_exe, "sum", sum_src, [("core", core_out), ("winapi", out_dir)], out_dir, hashes_file, libs, checked_dir, threads)
        verdict_path = out_dir / "sum.verdict"
        res = run_verdict(
            rattle_exe, "sum",
            [core_out / "core.typing", out_dir / "winapi.typing", out_dir / "sum.theorem"],
            ["winapi"], verdict_path, hashes_file, libs, checked_dir, threads, check=True,
        )
        got = verdict_path.read_text(encoding="utf-8")
        if got != expected:
            raise AssertionError(f"sum.verdict mismatch!\n--- EXPECTED ---\n{expected}\n--- GOT ---\n{got}")
        for line in expected.splitlines():
            if line not in res.stderr:
                raise AssertionError(f"Verdict line missing from stderr note: {line!r}")
        print(f"[verify-sum] PASS: sum.verdict matches sum.verdict.txt byte-for-byte ({time.monotonic() - t0:.1f}s)", flush=True)

        print("[verify-sum] 2/5 negative mutant: false contract (leaving out exit status 254)...", flush=True)
        orig_main = (sum_src / "src/main.rt").read_text(encoding="utf-8")
        mutated = orig_main.replace("⊎ (result ≡ 254) }", "}")
        assert mutated != orig_main
        (sum_src / "src/main.rt").write_text(mutated, encoding="utf-8", newline="\n")
        bad = prove_crate(rattle_exe, "sum", sum_src, [("core", core_out), ("winapi", out_dir)], out_dir, hashes_file, libs, checked_dir, threads, check=False)
        if bad is None or bad.returncode == 0:
            raise AssertionError("False-contract mutant of `sum` unexpectedly proved!")
        print(f"[verify-sum] PASS: false-contract mutant rejected (exit {bad.returncode})", flush=True)
        (sum_src / "src/main.rt").write_text(orig_main, encoding="utf-8", newline="\n")
        prove_crate(rattle_exe, "sum", sum_src, [("core", core_out), ("winapi", out_dir)], out_dir, hashes_file, libs, checked_dir, threads)

        print("[verify-sum] 3/5 negative test: missing --axiom for winapi::CreateFileW...", flush=True)
        bad_verdict = out_dir / "bad.verdict"
        bad_ax = run_verdict(
            rattle_exe, "sum",
            [core_out / "core.typing", out_dir / "winapi.typing", out_dir / "sum.theorem"],
            ["winapi::ReadFile", "winapi::CloseHandle"], bad_verdict, hashes_file, libs, checked_dir, threads, check=False,
        )
        if bad_ax.returncode == 0 or bad_verdict.exists() or "winapi::CreateFileW" not in bad_ax.stderr:
            raise AssertionError(f"Missing-axiom check failed: rc={bad_ax.returncode} stderr={bad_ax.stderr}")
        print("[verify-sum] PASS: missing --axiom rejected with no verdict written", flush=True)

        print("[verify-sum] 4/5 negative test: Linux syscall rejected on Windows target...", flush=True)
        linux_src = tmp_path / "linux_sys"
        (linux_src / "src").mkdir(parents=True)
        (linux_src / "src/main.rt").write_text(
            'use winapi::GetLastError;\n'
            '#[system_call = "getpid"]\n'
            'unsafe fn getpid() -> isize;\n'
            'fn main() -> u8 { let _e = GetLastError(); let _id = unsafe { getpid() }; 0 }\n',
            encoding="utf-8", newline="\n",
        )
        bad_sys = prove_crate(rattle_exe, "linux_sys", linux_src, [("core", core_out), ("winapi", out_dir)], out_dir, hashes_file, libs, checked_dir, threads, check=False)
        if bad_sys is not None and bad_sys.returncode == 0:
            bad_sys = run_verdict(
                rattle_exe, "linux_sys",
                [core_out / "core.typing", out_dir / "winapi.typing", out_dir / "linux_sys.theorem"],
                ["winapi"], out_dir / "linux_sys.verdict", hashes_file, libs, checked_dir, threads, check=False,
            )
        if bad_sys is None or bad_sys.returncode == 0:
            raise AssertionError("Linux syscall program unexpectedly got a Windows verdict!")
        print("[verify-sum] PASS: Linux syscall rejected on Windows", flush=True)

        print("[verify-sum] 5/5 positive test: 0-axiom pure-Rattle Windows MIR verdict...", flush=True)
        pure_src = tmp_path / "pure_win"
        (pure_src / "src").mkdir(parents=True)
        (pure_src / "proofs").mkdir(parents=True)
        (pure_src / "proofs/Lib.antt").write_text(
            "from RattleGenerated.Prelude use ThisTarget\n"
            "mod proofs {𝓁} ⦃this_target : ThisTarget⦄ where\n"
            "pub from Rattle.core.specs.Lemmas.Auto use auto as default_tactic\n",
            encoding="utf-8", newline="\n",
        )
        (pure_src / "src/main.rt").write_text(
            'fn main() -> u8\n    ensures { result ≡ 0 }\n{\n    0\n}\n',
            encoding="utf-8", newline="\n",
        )
        prove_crate(rattle_exe, "pure_win", pure_src, [("core", core_out)], out_dir, hashes_file, libs, checked_dir, threads, check=True)
        pure_verdict = out_dir / "pure_win.verdict"
        run_verdict(
            rattle_exe, "pure_win",
            [core_out / "core.typing", out_dir / "pure_win.theorem"],
            [], pure_verdict, hashes_file, libs, checked_dir, threads, check=True,
        )
        pure_text = pure_verdict.read_text(encoding="utf-8")
        if "assumed, and not proved: none (0 foreign functions)" not in pure_text:
            raise AssertionError(f"Unexpected 0-axiom verdict text:\n{pure_text}")
        print("[verify-sum] PASS: 0-axiom pure-Rattle Windows MIR verdict verified!", flush=True)


def parse_crate_spec(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise argparse.ArgumentTypeError(f"expected NAME=DIR, got {spec!r}")
    name, folder = spec.split("=", 1)
    return name, Path(folder).resolve()


def main() -> None:
    rattle_dir = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Native Windows MIR Verdict runner (zero WSL, zero Bazel)")
    ap.add_argument("--rattle", required=True, type=Path, help="Path to Windows rattle.exe")
    ap.add_argument("--work-dir", type=Path, default=rattle_dir / "build/windows-prove",
                    help="Cache/work directory for checked_windows_logic and core")
    ap.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 4), help="AnTT worker threads")
    ap.add_argument("--force", action="store_true", help="Rebuild cached logic/core proofs")

    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("logic", help="Check and cache all 43 Windows logic libraries")
    sub.add_parser("core", help="Check logic and prove sliced `core` for x86_64-windows")
    sub.add_parser("verify-sum", help="Run full positive + negative mutant test suite for tests/windows/proved/sum")

    p_prove = sub.add_parser("prove", help="Prove a crate chain for x86_64-windows and emit a MIR verdict")
    p_prove.add_argument("--dep", action="append", default=[], type=parse_crate_spec,
                         help="Dependency library crate as NAME=DIR (in dependency order, repeatable)")
    p_prove.add_argument("--crate", required=True, type=parse_crate_spec,
                         help="Main binary crate as NAME=DIR")
    p_prove.add_argument("--axiom", action="append", default=[],
                         help="Allowed foreign axiom path (e.g. winapi or winapi::CreateFileW)")
    p_prove.add_argument("--output", type=Path, help="Output verdict file path (default: <work-dir>/out/<name>.verdict)")
    p_prove.add_argument("--link-exe", type=Path, help="Also link a verified Windows .exe with `rattle build --target x86_64-windows --verdict` (no --unproved)")
    p_prove.add_argument("--std-dir", type=Path, help="Prebuilt std/ folder beside rattle.exe for --link-exe (default: <rattle-dir>/std)")
    p_prove.add_argument("--check-pe", action="store_true", help="With --link-exe, verify the built .exe headers/imports against WinLoad.Parse via check_image.py + antt")
    p_prove.add_argument("--antt", type=Path, help="Path to antt executable for --check-pe (default: antt beside --rattle or on PATH)")

    args = ap.parse_args()
    rattle_exe = args.rattle.resolve()
    if not rattle_exe.is_file():
        sys.exit(f"error: rattle.exe not found at {rattle_exe}")

    if args.cmd == "logic":
        ensure_windows_logic(rattle_exe, rattle_dir, args.work_dir.resolve(), args.threads, force=args.force)
    elif args.cmd == "core":
        h, libs, chk = ensure_windows_logic(rattle_exe, rattle_dir, args.work_dir.resolve(), args.threads, force=args.force)
        ensure_core(rattle_exe, rattle_dir, args.work_dir.resolve(), h, libs, chk, args.threads, force=args.force)
    elif args.cmd == "verify-sum":
        cmd_verify_sum(rattle_exe, rattle_dir, args.work_dir.resolve(), args.threads, force=args.force)
    elif args.cmd == "prove":
        h, libs, chk = ensure_windows_logic(rattle_exe, rattle_dir, args.work_dir.resolve(), args.threads, force=args.force)
        core_out = ensure_core(rattle_exe, rattle_dir, args.work_dir.resolve(), h, libs, chk, args.threads, force=args.force)
        out_dir = args.work_dir.resolve() / "out" / args.crate[0]
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        deps_done: list[tuple[str, Path]] = [("core", core_out)]
        theorems: list[Path] = [core_out / "core.typing"]
        for dname, ddir in args.dep:
            print(f"[prove] proving library crate `{dname}`...", flush=True)
            prove_crate(rattle_exe, dname, ddir, deps_done, out_dir, h, libs, chk, args.threads, check=True)
            deps_done.append((dname, out_dir))
            theorems.append(out_dir / f"{dname}.typing")
        mname, mdir = args.crate
        print(f"[prove] proving main crate `{mname}` for x86_64-windows...", flush=True)
        prove_crate(rattle_exe, mname, mdir, deps_done, out_dir, h, libs, chk, args.threads, check=True)
        theorems.append(out_dir / f"{mname}.theorem")
        verdict_out = args.output.resolve() if args.output else (out_dir / f"{mname}.verdict")
        print(f"[prove] checking Windows MIR verdict for `{mname}`...", flush=True)
        run_verdict(rattle_exe, mname, theorems, args.axiom, verdict_out, h, libs, chk, args.threads, check=True)
        print(f"\n=== VERDICT WRITTEN TO {verdict_out} ===")
        print(verdict_out.read_text(encoding="utf-8"))
        if args.link_exe:
            exe_out = args.link_exe.resolve()
            exe_out.parent.mkdir(parents=True, exist_ok=True)
            std_dir = (args.std_dir.resolve() if args.std_dir else (rattle_exe.parent / "std"))
            build_cmd = [
                str(rattle_exe), "build", "--target", "x86_64-windows", "--baseline",
                "--verdict", str(verdict_out),
                "--library-crates", "core,os,access,heap,global,alloc,std",
                "--crate-name", mname,
                "--output", str(exe_out),
            ]
            for std_name in ("core", "os", "access", "heap", "global", "alloc", "std"):
                rti = std_dir / f"{std_name}.rti"
                if rti.is_file():
                    build_cmd.append(f"{std_name}={rti}")
            for dname, ddir in args.dep:
                dep_root = ddir / "src/lib.rt"
                build_cmd.append(f"{dname}={dep_root}")
            main_root = mdir / "src/main.rt"
            build_cmd.append(f"{mname}={main_root}")
            print(f"[prove] linking verified Windows executable `{exe_out}` with --verdict (no --unproved)...", flush=True)
            res = subprocess.run(build_cmd, capture_output=True, text=True)
            if res.stdout:
                print(res.stdout, end="", flush=True)
            if res.stderr:
                print(res.stderr, end="", file=sys.stderr, flush=True)
            if res.returncode != 0:
                sys.exit(f"error: verified Windows link failed (exit {res.returncode})")
            if args.check_pe:
                check_py = rattle_dir.parent / "win-model/win-load/trace/check_image.py"
                antt_bin = args.antt.resolve() if args.antt else (rattle_exe.parent / ("antt.exe" if os.name == "nt" else "antt"))
                if not antt_bin.is_file():
                    found_antt = shutil.which("antt")
                    antt_bin = Path(found_antt) if found_antt else antt_bin
                if not check_py.is_file():
                    sys.exit(f"error: --check-pe requested but {check_py} not found")
                if not antt_bin.is_file():
                    sys.exit(f"error: --check-pe requested but antt executable not found at {antt_bin}")
                pe_dir = out_dir / "pe-check"
                if pe_dir.exists():
                    shutil.rmtree(pe_dir)
                print(f"[prove] checking real PE bytes of `{exe_out}` with WinLoad.Parse...", flush=True)
                subprocess.run([sys.executable, str(check_py), str(exe_out), str(pe_dir)], check=True)
                subprocess.run([str(antt_bin), "check", "-j", str(args.threads), str(pe_dir / "src")], check=True)
                print(f"[prove] PASS: `{exe_out}` accepted by machine-checked WinLoad.Parse!", flush=True)


if __name__ == "__main__":
    main()
