#!/usr/bin/env python3
# Copyright 2026 ScAGI / Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""100% Native Windows self-build & bootstrap for Rattle (NO WSL, NO bash required).

Rebuilds the Rattle compiler natively on Windows x86-64 using:
  - an existing Windows rattle.exe + rattle_host.dll (e.g. from GitHub Releases via tools/fetch-prebuilt.ps1)
  - Python 3.10+ (pure Python source-hash, logic-hashes, dependency graph, symlink dereferencing)
  - optional Cargo + MSVC/MinGW when -RebuildHostDll is passed to recompile rattle_host.dll natively on Windows.

Produces a complete, self-contained Windows compiler bundle:
  OUT/
    rattle.exe
    rattle_host.dll
    std/          (21 files: .interface, .codegen-interface, .object for 7 std crates)
    lib/          (21 files: .rti, .rtc, .rto ready for `rattle.exe build`)
    rattle-win.ps1
    install.ps1
    VERSION.txt
    SHA256SUMS
"""
from __future__ import annotations

import argparse
import filecmp
import hashlib
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone

LIBRARIES = "core,os,access,heap,global,alloc,std"
STD_CRATES = ("core", "os", "access", "heap", "global", "alloc", "std")
TARGET_FLAGS = ["--target", "x86_64-windows", "--library-crates", LIBRARIES]
SYMLINK_RE = re.compile(r"^(\.\./|\./)[\w./%-]+\s*$")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_git_symlink(path: Path, max_hops: int = 8) -> Path:
    """Resolve both real OS symlinks and Git-for-Windows text-file symlinks."""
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


def copy_deref_tree(src: Path, dst: Path) -> None:
    """Copy a directory tree dereferencing both OS symlinks and Git text-file symlinks."""
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for root, dirs, files in os.walk(src):
        rel = Path(root).relative_to(src)
        (dst / rel).mkdir(parents=True, exist_ok=True)
        for name in files:
            s = resolve_git_symlink(Path(root) / name)
            shutil.copy2(s, dst / rel / name)


def crate_name(label: str) -> str:
    return re.split(r"[/:]", label)[-1]


def crate_root(rattle_dir: Path, build_dir: Path, label: str) -> Path:
    folder = label.split(":")[0]
    for cand in (
        rattle_dir / folder / "src" / "lib.rt",
        rattle_dir / folder / "src" / "main.rt",
        build_dir / folder / "src" / "lib.rt",
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"missing root .rt file for crate {label}")


def crate_deps(rattle_dir: Path, label: str, include_windows_deps: bool = True) -> list[str]:
    folder = label.split(":")[0]
    deps: list[str] = []
    if label != "library/core":
        deps.append("library/core")
    bazel = rattle_dir / folder / "BUILD.bazel"
    if bazel.is_file():
        for line in bazel.read_text(encoding="utf-8").splitlines():
            m = re.match(r'^ *(?:deps = \[)?"//([^"]*).*', line)
            if m:
                deps.append(m.group(1))
    if include_windows_deps:
        win_deps = rattle_dir / folder / "windows.deps"
        if win_deps.is_file():
            for line in win_deps.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    deps.append(line)
    return deps


def ordered_crates(rattle_dir: Path, entry: str, include_windows_deps: bool = True) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []

    def visit(lbl: str) -> None:
        if lbl in seen:
            return
        seen.add(lbl)
        for d in crate_deps(rattle_dir, lbl, include_windows_deps=include_windows_deps):
            visit(d)
        out.append(lbl)

    visit(entry)
    return out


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
        body = strip_model_header(src_file.read_bytes())
        # Normalize CRLF to LF if Git checked out CRLF so model.lock SHA-256 matches exactly!
        body_lf = body.replace(b"\r\n", b"\n")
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
        data = resolve_git_symlink(folder / rf).read_bytes().replace(b"\r\n", b"\n")
        chunks.append(data)
        chunks.append(b"\x00")
    total_len = sum(len(c) for c in chunks)
    h = hashlib.sha256()
    h.update(struct.pack("<Q", total_len))
    for c in chunks:
        h.update(c)
    return " ".join([name, h.hexdigest(), *rel_files])


def generate_sources_native(rattle_dir: Path, build_dir: Path, antt_exe: Path | None) -> None:
    """Pure-Python equivalent of steps.sh generate_sources() with zero bash/WSL."""
    listings_dst = build_dir / "compiler/backend/abi/tables/listings/src/lib.rt"
    logic_dst = build_dir / "compiler/proving/logic-hashes/src/lib.rt"
    source_dst = build_dir / "compiler/cli/source-hash/src/lib.rt"
    for p in (listings_dst, logic_dst, source_dst):
        p.parent.mkdir(parents=True, exist_ok=True)

    # 1. listings/src/lib.rt (via native antt.exe if provided, else verified checked-in cache)
    line_rt = resolve_git_symlink(rattle_dir / "compiler/backend/abi/tables/listings/line.rt").read_bytes().replace(b"\r\n", b"\n")
    print_antt = resolve_git_symlink(rattle_dir / "compiler/backend/abi/tables/assembly/src/Print.antt")
    if antt_exe is not None and antt_exe.is_file():
        res = subprocess.run(
            [str(antt_exe), "nf", "--whole", "--no-cache", str(print_antt), "text"],
            cwd=rattle_dir, check=True, capture_output=True, text=True,
        )
        printed = res.stdout.replace('"', "").replace("\r\n", "\n").encode("utf-8")
        listings_dst.write_bytes(line_rt + printed)
    else:
        cache_dir = rattle_dir / "bootstrap" / "windows-generated"
        cached_lib = cache_dir / "listings_lib.rt"
        cached_meta = cache_dir / "listings.sha256"
        if not cached_lib.is_file() or not cached_meta.is_file():
            raise RuntimeError(
                "Missing native antt.exe and no cached listings_lib.rt found. "
                "Pass --antt PATH\\TO\\antt.exe (built natively via `cargo build --release -p antt` in antt/)."
            )
        meta: dict[str, str] = {}
        for ln in cached_meta.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            sha_val, name_val = ln.split(None, 1)
            meta[name_val.strip()] = sha_val.strip()
        cur_print_sha = sha256_bytes(print_antt.read_bytes().replace(b"\r\n", b"\n"))
        cur_line_sha = sha256_bytes(line_rt)
        if meta.get("Print.antt") != cur_print_sha or meta.get("line.rt") != cur_line_sha:
            raise RuntimeError(
                "Print.antt or line.rt changed since cached listings_lib.rt was generated. "
                "Build native Windows antt.exe (`cargo build --release -p antt` in antt/) and re-run with --antt."
            )
        listings_dst.write_bytes(cached_lib.read_bytes().replace(b"\r\n", b"\n"))

    # 2. logic-hashes/src/lib.rt (exact match to hash_logic in steps.sh)
    call_table_src = build_dir / "call-table" / "src"
    write_call_table(rattle_dir, call_table_src)
    bazel_text = (rattle_dir / "bazel" / "BUILD.bazel").read_text(encoding="utf-8")
    logic_entries: list[tuple[str, str]] = []
    in_block = False
    for line in bazel_text.splitlines():
        if re.search(r'name = "(compiler|stated)_logic"', line):
            in_block = True
            continue
        if in_block and line.startswith(")"):
            in_block = False
            continue
        if in_block:
            m = re.search(r'"//([^"]*)": "([^"]*)",', line)
            if m:
                logic_entries.append((m.group(1), m.group(2)))
    if not logic_entries:
        raise RuntimeError("Failed to parse stated_logic / compiler_logic from rattle/bazel/BUILD.bazel")
    repo_root = rattle_dir.parent
    hash_lines: list[str] = []
    for raw_folder, lib_name in logic_entries:
        # Resolve rattle/antt/{lib,port} directly to repo_root/antt/{lib,port} so Windows checkouts
        # with core.symlinks=false (where rattle/antt/lib is a text file) work without Developer Mode.
        if raw_folder == "antt:std":
            folder = repo_root / "antt/lib"
        elif raw_folder == "antt:native":
            folder = repo_root / "antt/lib/native"
        elif raw_folder == "antt:reals":
            folder = repo_root / "antt/lib/reals"
        elif raw_folder.startswith("antt:"):
            folder = repo_root / "antt/port" / raw_folder[5:]
        elif raw_folder == "logic/linux/table":
            folder = build_dir / "call-table"
        else:
            folder = rattle_dir / raw_folder
        hash_lines.append(hash_library(lib_name, folder / "src"))
    logic_content = '#![dialect(Rust)]\npub const HASHES: &str = "' + "\n".join(hash_lines) + '\n";\n'
    logic_dst.write_bytes(logic_content.encode("utf-8"))

    # 3. source-hash/src/lib.rt (exact match to hash_compiler + bazel/hash_sources.sh)
    rt_entries: list[str] = []
    for label in ordered_crates(rattle_dir, "compiler/cli/rattle", include_windows_deps=False):
        if "cli/source-hash" in label:
            continue
        root_p = crate_root(rattle_dir, build_dir, label)
        src_dir = root_p.parent
        for rt_file in src_dir.rglob("*.rt"):
            if not rt_file.is_file():
                continue
            if rt_file.is_relative_to(build_dir):
                norm = rt_file.relative_to(build_dir).as_posix()
            else:
                rel = rt_file.relative_to(rattle_dir).as_posix()
                norm = re.sub(r"^(?:bazel-out/[^/]+/bin/|build/)?(?:external/[^/]+/)?", "", rel)
            digest = sha256_bytes(resolve_git_symlink(rt_file).read_bytes().replace(b"\r\n", b"\n"))
            rt_entries.append(f"{digest}  {norm}\n")
    rt_entries.sort()
    short_hash = sha256_bytes("".join(rt_entries).encode("utf-8"))[:16]
    source_dst.write_bytes(f'#! [dialect(Rust)]\npub const HASH: &[u8] = b"{short_hash}";\n'.replace("#! ", "#!").encode("utf-8"))
    print(f"windows_native: generated sources cleanly (source-hash={short_hash}, logic libs={len(hash_lines)})", flush=True)


def prepare_sources_native(rattle_dir: Path, build_dir: Path, staged_dir: Path) -> Path:
    """Pure-Python equivalent of tests/windows/self-build/prepare.sh (zero bash/WSL)."""
    if staged_dir.exists():
        shutil.rmtree(staged_dir)
    staged_dir.mkdir(parents=True, exist_ok=True)
    labels = ordered_crates(rattle_dir, "compiler/cli/rattle")
    plan_lines: list[str] = []
    for label in labels:
        name = crate_name(label)
        root_p = crate_root(rattle_dir, build_dir, label)
        copy_deref_tree(root_p.parent, staged_dir / name / "src")
        deps = [crate_name(d) for d in crate_deps(rattle_dir, label)]
        plan_lines.append(" ".join([name, f"{name}/src/{root_p.name}", *deps]))
    (staged_dir / "labels").write_text("\n".join(labels) + "\n", encoding="utf-8")
    (staged_dir / "plan").write_text("\n".join(plan_lines) + "\n", encoding="utf-8")
    return staged_dir


def run_stage(
    seed_dir: Path,
    staged_dir: Path,
    out_dir: Path,
    whole: bool = False,
    optimize: bool = False,
    profile_path: Path | None = None,
    reuse_existing: bool = False,
    check_dir: Path | None = None,
    jobs: int = 1,
    rattle_version: str | None = None,
    rattle_commit: str | None = None,
) -> None:
    if not reuse_existing and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    compiler = seed_dir / "rattle.exe"
    dll = out_dir / "rattle_host.dll"
    shutil.copy2(seed_dir / "rattle_host.dll", dll)
    code_step = "bodies" if (whole or optimize) else "object"

    def check_eq(fname: str) -> None:
        if check_dir is not None and not filecmp.cmp(check_dir / fname, out_dir / fname, shallow=False):
            raise RuntimeError(f"Self-host byte mismatch: {check_dir / fname} != {out_dir / fname}")

    plan: list[tuple[str, str, list[str]]] = []
    deps_map: dict[str, set[str]] = {}
    for row in (staged_dir / "plan").read_text(encoding="utf-8").splitlines():
        crate, root_rel, *deps = row.split()
        plan.append((crate, root_rel, deps))
        deps_map[crate] = set(deps)

    # Topological transitive dependencies per crate (for per-crate -O3 inlining via .rtg)
    plan_order = [c for c, _, _ in plan]
    trans_deps: dict[str, list[str]] = {}
    for c, _, deps in plan:
        seen: set[str] = set()
        def _collect(x: str) -> None:
            for d in deps_map[x]:
                if d not in seen:
                    seen.add(d)
                    _collect(d)
        _collect(c)
        trans_deps[c] = [k for k in plan_order if k in seen]

    def compile_one(crate: str, root_rel: str, deps: list[str]) -> str:
        dep_args: list[str] = []
        for d in deps:
            dep_args.extend(["--interface", f"{d}.interface", "--codegen-interface", f"{d}.codegen-interface"])
        env_args: list[str] = []
        if crate == "cli":
            if rattle_version:
                env_args.extend(["--env", f"cli/RATTLE_VERSION={rattle_version}"])
            if rattle_commit:
                env_args.extend(["--env", f"cli/RATTLE_COMMIT={rattle_commit}"])
        for step in ("interface", "codegen-interface", code_step):
            fname = f"{crate}.{step}"
            if reuse_existing and (out_dir / fname).is_file():
                if step == "bodies" and optimize and not (out_dir / f"{crate}.rtg").is_file():
                    subprocess.run(
                        [str(compiler), "export", "--library-crates", ",".join(STD_CRATES),
                         "--crate-name", crate, "--output", f"{crate}.rtg", fname],
                        cwd=out_dir, check=True,
                    )
                continue
            flags = ["--baseline"] if step == "object" else []
            if step == "bodies" and optimize:
                flags = ["--export-output", f"{crate}.rtg"]
            subprocess.run(
                [str(compiler), step, *TARGET_FLAGS, "--crate-name", crate, "--output", fname,
                 *env_args, *dep_args, *flags, str(staged_dir / root_rel)],
                cwd=out_dir, check=True,
            )
            check_eq(fname)
        return crate

    if jobs <= 1:
        for crate, root_rel, deps in plan:
            print(f"  [{out_dir.name}] {crate}", flush=True)
            compile_one(crate, root_rel, deps)
    else:
        waiting = {c: (root_rel, deps) for c, root_rel, deps in plan}
        done: set[str] = set()
        running = {}
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            while waiting or running:
                ready = [c for c in list(waiting) if deps_map[c] <= done]
                for c in ready[: max(0, jobs - len(running))]:
                    root_rel, deps = waiting.pop(c)
                    running[pool.submit(compile_one, c, root_rel, deps)] = c
                finished, _ = wait(running, return_when=FIRST_COMPLETED)
                for fut in finished:
                    c = running.pop(fut)
                    fut.result()
                    done.add(c)
                    if len(done) % 30 == 0 or len(done) == len(plan):
                        print(f"  [{out_dir.name}] {len(done)}/{len(plan)} crates", flush=True)

    if optimize:
        # Parallel per-crate -O3 (--profile) matching bootstrap.sh Stage 4/5.
        # All 213 crates are completely independent once *.bodies + *.rtg exist; sort largest-first to eliminate tail lag.
        opt_order = sorted(plan_order, key=lambda c: (out_dir / f"{c}.bodies").stat().st_size, reverse=True)
        prof_args = ["--profile", str(profile_path)] if (profile_path and profile_path.is_file()) else []

        def opt_one(crate: str) -> str:
            out_obj = f"{crate}.compiler.object" if crate in STD_CRATES else f"{crate}.object"
            if reuse_existing and (out_dir / out_obj).is_file():
                return crate
            exports = [f"{d}.rtg" for d in trans_deps[crate]]
            subprocess.run(
                [str(compiler), "object", *TARGET_FLAGS, "--crate-name", crate,
                 "--output", out_obj, "-O3", *prof_args, f"{crate}.bodies", *exports],
                cwd=out_dir, check=True,
            )
            check_eq(out_obj)
            return crate

        print(f"  [{out_dir.name}] optimizing {len(opt_order)} crates with -O3 (jobs={jobs})...", flush=True)
        if jobs <= 1:
            for idx, c in enumerate(opt_order, 1):
                opt_one(c)
                if idx % 20 == 0 or idx == len(opt_order):
                    print(f"  [{out_dir.name} -O3] {idx}/{len(opt_order)} crates", flush=True)
        else:
            done_n = 0
            with ThreadPoolExecutor(max_workers=jobs) as pool:
                futs = {pool.submit(opt_one, c): c for c in opt_order}
                while futs:
                    finished, _ = wait(futs, return_when=FIRST_COMPLETED)
                    for fut in finished:
                        futs.pop(fut)
                        fut.result()
                        done_n += 1
                        if done_n % 20 == 0 or done_n == len(opt_order):
                            print(f"  [{out_dir.name} -O3] {done_n}/{len(opt_order)} crates", flush=True)

        objects = sorted(
            f"{c}.compiler.object" if c in STD_CRATES else f"{c}.object"
            for c in plan_order if c != "rattle"
        )
        subprocess.run(
            [str(compiler), "link", "--unproved", *TARGET_FLAGS, "--crate-name", "rattle",
             "--image", "rattle_host.dll", "--output", "rattle.exe", "rattle.object", *objects],
            cwd=out_dir, check=True,
        )
        subprocess.run([str(out_dir / "rattle.exe"), "--help"], cwd=out_dir, check=True, stdout=subprocess.DEVNULL)
        check_eq("rattle.exe")
        print(f"  [{out_dir.name}] linked -O3 rattle.exe ({(out_dir / 'rattle.exe').stat().st_size:,} bytes)", flush=True)
        build_bundle_std_native(staged_dir, out_dir)
        return

    inputs = [f"{crate}.{code_step}" for crate, _, _ in plan]

    inputs.remove(f"rattle.{code_step}")
    objects = sorted(inputs)
    if whole:
        subprocess.run(
            [str(compiler), "object", *TARGET_FLAGS, "--crate-name", "rattle", "--output", "rattle.object",
             "-O3", "--whole-program", "--no-fallback", "rattle.bodies", *objects],
            cwd=out_dir, check=True,
        )
        check_eq("rattle.object")
        objects = []

    subprocess.run(
        [str(compiler), "link", "--unproved", *TARGET_FLAGS, "--crate-name", "rattle",
         "--image", "rattle_host.dll", "--output", "rattle.exe", "rattle.object", *objects],
        cwd=out_dir, check=True,
    )
    subprocess.run([str(out_dir / "rattle.exe"), "--help"], cwd=out_dir, check=True, stdout=subprocess.DEVNULL)
    check_eq("rattle.exe")
    build_bundle_std_native(staged_dir, out_dir)


def build_bundle_std_native(staged_dir: Path, stage_dir: Path) -> Path:
    """Compile all 7 STD_CRATES with the freshly built `stage_dir/rattle.exe` into `stage_dir/_bundle_std`.

    Ensures every std/*.{interface,codegen-interface,object,bodies,rtg,optimized} file carries
    the exact compiler source-hash of the newly built `rattle.exe` (never the older seed's hash).
    """
    fast_compiler = stage_dir / "rattle.exe"
    std_dir = stage_dir / "_bundle_std"
    if std_dir.exists():
        shutil.rmtree(std_dir)
    std_dir.mkdir(parents=True, exist_ok=True)
    plan_rows = {r.split()[0]: r.split() for r in (staged_dir / "plan").read_text(encoding="utf-8").splitlines()}
    std_exports: list[str] = []
    for sc in STD_CRATES:
        _, root_rel, *deps = plan_rows[sc]
        dep_args: list[str] = []
        for d in deps:
            dep_args.extend(["--interface", f"{d}.interface", "--codegen-interface", f"{d}.codegen-interface"])
        for step in ("interface", "codegen-interface"):
            subprocess.run(
                [str(fast_compiler), step, *TARGET_FLAGS, "--crate-name", sc, "--output", f"{sc}.{step}",
                 *dep_args, str(staged_dir / root_rel)],
                cwd=std_dir, check=True,
            )
        subprocess.run(
            [str(fast_compiler), "object", *TARGET_FLAGS, "--crate-name", sc, "--output", f"{sc}.object",
             *dep_args, "--baseline", str(staged_dir / root_rel)],
            cwd=std_dir, check=True,
        )
        subprocess.run(
            [str(fast_compiler), "bodies", *TARGET_FLAGS, "--crate-name", sc,
             "--output", f"{sc}.bodies", "--export-output", f"{sc}.rtg",
             *dep_args, str(staged_dir / root_rel)],
            cwd=std_dir, check=True,
        )
        subprocess.run(
            [str(fast_compiler), "object", *TARGET_FLAGS, "--crate-name", sc, "-O3",
             "--output", f"{sc}.optimized", f"{sc}.bodies", *std_exports],
            cwd=std_dir, check=True,
        )
        std_exports.append(f"{sc}.rtg")
    print(f"windows_native: built matching std/ artifacts with new rattle.exe in {std_dir}", flush=True)
    return std_dir


def build_emit_ptx_native(
    rattle_dir: Path,
    build_dir: Path,
    staged_dir: Path,
    stage_dir: Path,
    whole: bool = False,
    optimize: bool = False,
    jobs: int = 1,
    rattle_version: str | None = None,
    rattle_commit: str | None = None,
) -> Path:
    """Build native Windows `emit_ptx.exe` using the freshly built `stage_dir/rattle.exe`."""
    compiler = stage_dir / "rattle.exe"
    ptx_work = stage_dir / "_emit_ptx"
    if ptx_work.exists():
        shutil.rmtree(ptx_work)
    ptx_work.mkdir(parents=True, exist_ok=True)
    shutil.copy2(stage_dir / "rattle_host.dll", ptx_work / "rattle_host.dll")

    labels = ordered_crates(rattle_dir, "compiler/cli/emit_ptx")
    ptx_staged = ptx_work / "src"
    ptx_staged.mkdir(parents=True, exist_ok=True)
    code_step = "bodies" if (whole or optimize) else "object"

    ptx_names = [crate_name(l) for l in labels]
    ptx_roots: dict[str, Path] = {}
    ptx_deps_map: dict[str, list[str]] = {}
    for label in labels:
        name = crate_name(label)
        root_p = crate_root(rattle_dir, build_dir, label)
        copy_deref_tree(root_p.parent, ptx_staged / name / "src")
        ptx_roots[name] = ptx_staged / name / "src" / root_p.name
        ptx_deps_map[name] = [crate_name(d) for d in crate_deps(rattle_dir, label)]

    # Reuse matching _bundle_std artifacts (compiled by the exact same `stage_dir/rattle.exe`)
    bundle_std = stage_dir / "_bundle_std"
    if bundle_std.is_dir():
        for sc in STD_CRATES:
            for ext in ("interface", "codegen-interface", "bodies", "rtg"):
                src = bundle_std / f"{sc}.{ext}"
                if src.is_file():
                    shutil.copy2(src, ptx_work / f"{sc}.{ext}")
            if optimize and (bundle_std / f"{sc}.optimized").is_file():
                shutil.copy2(bundle_std / f"{sc}.optimized", ptx_work / f"{sc}.object")
            elif not (whole or optimize) and (bundle_std / f"{sc}.object").is_file():
                shutil.copy2(bundle_std / f"{sc}.object", ptx_work / f"{sc}.object")

    ptx_trans: dict[str, list[str]] = {}
    for nm in ptx_names:
        seen: set[str] = set()
        def _walk(x: str) -> None:
            for d in ptx_deps_map[x]:
                if d not in seen:
                    seen.add(d)
                    _walk(d)
        _walk(nm)
        ptx_trans[nm] = [k for k in ptx_names if k in seen]

    def compile_ptx_crate(name: str) -> str:
        dep_args: list[str] = []
        for d in ptx_deps_map[name]:
            dep_args.extend(["--interface", f"{d}.interface", "--codegen-interface", f"{d}.codegen-interface"])
        env_args: list[str] = []
        if name in ("cli", "emit_ptx"):
            if rattle_version:
                env_args.extend(["--env", f"{name}/RATTLE_VERSION={rattle_version}"])
            if rattle_commit:
                env_args.extend(["--env", f"{name}/RATTLE_COMMIT={rattle_commit}"])
        for step in ("interface", "codegen-interface", code_step):
            fname = f"{name}.{step}"
            if (ptx_work / fname).is_file():
                continue
            flags = ["--baseline"] if step == "object" else (["--export-output", f"{name}.rtg"] if (step == "bodies" and optimize) else [])
            subprocess.run(
                [str(compiler), step, *TARGET_FLAGS, "--crate-name", name, "--output", fname,
                 *env_args, *dep_args, *flags, str(ptx_roots[name])],
                cwd=ptx_work, check=True,
            )
        return name

    print(f"windows_native: compiling {len(ptx_names)} emit_ptx crates with new rattle.exe (jobs={jobs})...", flush=True)
    if jobs <= 1:
        for nm in ptx_names:
            compile_ptx_crate(nm)
    else:
        waiting = set(ptx_names)
        done: set[str] = set()
        running = {}
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            while waiting or running:
                ready = [c for c in ptx_names if c in waiting and set(ptx_deps_map[c]) <= done]
                for c in ready[: max(0, jobs - len(running))]:
                    waiting.remove(c)
                    running[pool.submit(compile_ptx_crate, c)] = c
                finished, _ = wait(running, return_when=FIRST_COMPLETED)
                for fut in finished:
                    c = running.pop(fut)
                    fut.result()
                    done.add(c)

    if optimize:
        to_opt = sorted(
            [nm for nm in ptx_names if not (ptx_work / f"{nm}.object").is_file()],
            key=lambda c: (ptx_work / f"{c}.bodies").stat().st_size,
            reverse=True,
        )
        print(f"windows_native: optimizing {len(to_opt)} emit_ptx crates with -O3 (jobs={jobs})...", flush=True)
        def opt_ptx(nm: str) -> str:
            exports = [f"{d}.rtg" for d in ptx_trans[nm]]
            subprocess.run(
                [str(compiler), "object", *TARGET_FLAGS, "--crate-name", nm,
                 "--output", f"{nm}.object", "-O3", f"{nm}.bodies", *exports],
                cwd=ptx_work, check=True,
            )
            return nm
        if jobs <= 1:
            for nm in to_opt:
                opt_ptx(nm)
        else:
            with ThreadPoolExecutor(max_workers=jobs) as pool:
                for fut in [pool.submit(opt_ptx, nm) for nm in to_opt]:
                    fut.result()
        link_objs = sorted(f"{nm}.object" for nm in ptx_names if nm != "emit_ptx")
    elif whole:
        inputs = sorted(f"{nm}.bodies" for nm in ptx_names if nm != "emit_ptx")
        subprocess.run(
            [str(compiler), "object", *TARGET_FLAGS, "--crate-name", "emit_ptx", "--output", "emit_ptx.object",
             "-O3", "--whole-program", "--no-fallback", "emit_ptx.bodies", *inputs],
            cwd=ptx_work, check=True,
        )
        link_objs = []
    else:
        link_objs = sorted(f"{nm}.object" for nm in ptx_names if nm != "emit_ptx")

    out_exe = stage_dir / "emit_ptx.exe"
    subprocess.run(
        [str(compiler), "link", "--unproved", *TARGET_FLAGS, "--crate-name", "emit_ptx",
         "--output", str(out_exe), "emit_ptx.object", *link_objs],
        cwd=ptx_work, check=True,
    )
    probe = subprocess.run([str(out_exe), "--print", "target-list"], cwd=stage_dir, check=True, capture_output=True, text=True)
    if "sm_75" not in probe.stdout or "sm_87" not in probe.stdout:
        raise RuntimeError(f"emit_ptx.exe --print target-list missing sm_75/sm_87: {probe.stdout!r}")
    shutil.rmtree(ptx_work, ignore_errors=True)
    print(f"windows_native: built and verified {out_exe} ({probe.stdout.strip().replace(chr(10), ',')})", flush=True)
    return out_exe


def build_stack_tools_native(repo_root: Path, bundle_dir: Path, version_stamp: str) -> list[str]:
    """Build native Windows `gpu.exe` (CUDA driver + CUDA Graphs) and `cargo-rattle.exe` + scripts into `bundle_dir`."""
    added: list[str] = []
    rustc = shutil.which("rustc")
    if not rustc:
        print("windows_native: rustc not on PATH; skipping gpu.exe and cargo-rattle.exe builds", flush=True)
        return added

    stack_dir = repo_root / "stack"
    tmp_rust = bundle_dir.parent / "_stack_tools_build"
    if tmp_rust.exists():
        shutil.rmtree(tmp_rust)
    tmp_rust.mkdir(parents=True, exist_ok=True)
    try:
        # 1. gpu.exe (stack/gpu-core + stack/gpu with CUDA Graphs)
        gpu_core_lib = stack_dir / "gpu-core" / "src" / "lib.rs"
        gpu_lib = stack_dir / "gpu" / "src" / "lib.rs"
        gpu_main = stack_dir / "gpu" / "src" / "main.rs"
        if gpu_core_lib.is_file() and gpu_lib.is_file() and gpu_main.is_file():
            subprocess.run(
                [rustc, "--edition", "2024", "-O", "-C", "debuginfo=0", "-D", "warnings", "--crate-type", "rlib",
                 "--crate-name", "gpu_core", str(gpu_core_lib), "-o", str(tmp_rust / "libgpu_core.rlib")],
                check=True,
            )
            subprocess.run(
                [rustc, "--edition", "2024", "-O", "-C", "debuginfo=0", "-D", "warnings", "-L", str(tmp_rust),
                 "--extern", f"gpu_core={tmp_rust / 'libgpu_core.rlib'}", "--crate-type", "rlib",
                 "--crate-name", "gpu", str(gpu_lib), "-o", str(tmp_rust / "libgpu.rlib")],
                check=True,
            )
            subprocess.run(
                [rustc, "--edition", "2024", "-O", "-C", "debuginfo=0", "-D", "warnings", "-L", str(tmp_rust),
                 "--extern", f"gpu_core={tmp_rust / 'libgpu_core.rlib'}",
                 "--extern", f"gpu={tmp_rust / 'libgpu.rlib'}",
                 "--crate-type", "bin", "--crate-name", "gpu", str(gpu_main),
                 "-o", str(bundle_dir / "gpu.exe")],
                check=True,
            )
            (bundle_dir / "gpu.pdb").unlink(missing_ok=True)
            added.append("gpu.exe")
            print(f"windows_native: built {bundle_dir / 'gpu.exe'} (stack/gpu + CUDA Graphs)", flush=True)

        # 2. cargo-rattle.exe + cargo-rattle + cargo_rattle.py + cargo-rattle.cmd
        cr_dir = stack_dir / "cargo-rattle"
        launcher_rs = cr_dir / "windows" / "launcher.rs"
        cr_script = cr_dir / "cargo-rattle"
        if launcher_rs.is_file() and cr_script.is_file():
            subprocess.run(
                [rustc, "--edition", "2021", "-O", "-C", "debuginfo=0", "-C", "panic=abort", str(launcher_rs),
                 "-o", str(bundle_dir / "cargo-rattle.exe")],
                check=True,
            )
            (bundle_dir / "cargo-rattle.pdb").unlink(missing_ok=True)
            script_text = cr_script.read_bytes().decode("utf-8")
            old_ver = 'VERSION = "0.1.0"\n'
            if script_text.count(old_ver) == 1:
                script_text = script_text.replace(old_ver, f'VERSION = "{version_stamp}"\n')
            (bundle_dir / "cargo_rattle.py").write_bytes(script_text.encode("utf-8"))
            shutil.copy2(cr_dir / "starter.py", bundle_dir / "cargo-rattle")
            shutil.copy2(cr_dir / "cargo-rattle.cmd", bundle_dir / "cargo-rattle.cmd")
            added.extend(["cargo-rattle.exe", "cargo-rattle", "cargo_rattle.py", "cargo-rattle.cmd"])
            print(f"windows_native: built {bundle_dir / 'cargo-rattle.exe'} + cargo_rattle.py ({version_stamp})", flush=True)
    finally:
        shutil.rmtree(tmp_rust, ignore_errors=True)
    return added


def generate_shims_native(seed_dir: Path, staged_dir: Path, out_shims: Path) -> None:
    """Emit antt.shims natively on Windows via rattle.exe (no Linux/WSL needed)."""
    work = out_shims.parent / "_shims_work"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    compiler = seed_dir / "rattle.exe"
    rows = {r.split()[0]: r.split() for r in (staged_dir / "plan").read_text(encoding="utf-8").splitlines()}
    # Emit interfaces for `antt` and its transitive dependencies in plan order
    needed: set[str] = set()
    def collect(c: str) -> None:
        if c in needed:
            return
        needed.add(c)
        for d in rows[c][2:]:
            collect(d)
    collect("antt")
    for row in (staged_dir / "plan").read_text(encoding="utf-8").splitlines():
        crate, root_rel, *deps = row.split()
        if crate not in needed:
            continue
        dep_args: list[str] = []
        for d in deps:
            dep_args.extend(["--interface", f"{d}.interface", "--codegen-interface", f"{d}.codegen-interface"])
        for step in ("interface", "codegen-interface"):
            subprocess.run(
                [str(compiler), step, *TARGET_FLAGS, "--crate-name", crate, "--output", f"{crate}.{step}",
                 *dep_args, str(staged_dir / root_rel)],
                cwd=work, check=True,
            )
    crate, root_rel, *deps = rows["antt"]
    dep_args = []
    for d in deps:
        dep_args.extend(["--interface", f"{d}.interface", "--codegen-interface", f"{d}.codegen-interface"])
    subprocess.run(
        [str(compiler), "shims", *TARGET_FLAGS, "--crate-name", "antt", "--output", str(out_shims),
         *dep_args, str(staged_dir / root_rel)],
        cwd=work, check=True,
    )
    shutil.rmtree(work, ignore_errors=True)
    print(f"windows_native: wrote {out_shims} natively via rattle.exe", flush=True)


def package_windows_bundle(
    rattle_dir: Path,
    stage_dir: Path,
    bundle_dir: Path,
    host_backend: str,
    rattle_version: str | None = None,
    with_stack_tools: bool = True,
) -> None:
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    (bundle_dir / "std").mkdir(parents=True, exist_ok=True)
    (bundle_dir / "lib").mkdir(parents=True, exist_ok=True)
    shutil.copy2(stage_dir / "rattle.exe", bundle_dir / "rattle.exe")
    shutil.copy2(stage_dir / "rattle_host.dll", bundle_dir / "rattle_host.dll")
    if (stage_dir / "emit_ptx.exe").is_file():
        shutil.copy2(stage_dir / "emit_ptx.exe", bundle_dir / "emit_ptx.exe")
    std_src = (stage_dir / "_bundle_std") if (stage_dir / "_bundle_std").is_dir() else stage_dir
    for c in STD_CRATES:
        shutil.copy2(std_src / f"{c}.interface", bundle_dir / "std" / f"{c}.interface")
        shutil.copy2(std_src / f"{c}.codegen-interface", bundle_dir / "std" / f"{c}.codegen-interface")
        shutil.copy2(std_src / f"{c}.object", bundle_dir / "std" / f"{c}.object")
        shutil.copy2(std_src / f"{c}.interface", bundle_dir / "std" / f"{c}.rti")
        shutil.copy2(std_src / f"{c}.codegen-interface", bundle_dir / "std" / f"{c}.rtc")
        shutil.copy2(std_src / f"{c}.object", bundle_dir / "std" / f"{c}.rto")
        shutil.copy2(std_src / f"{c}.interface", bundle_dir / "lib" / f"{c}.rti")
        shutil.copy2(std_src / f"{c}.codegen-interface", bundle_dir / "lib" / f"{c}.rtc")
        shutil.copy2(std_src / f"{c}.object", bundle_dir / "lib" / f"{c}.rto")
        if (std_src / f"{c}.bodies").is_file():
            shutil.copy2(std_src / f"{c}.bodies", bundle_dir / "std" / f"{c}.bodies")
            shutil.copy2(std_src / f"{c}.bodies", bundle_dir / "std" / f"{c}.rtb")
            shutil.copy2(std_src / f"{c}.bodies", bundle_dir / "lib" / f"{c}.rtb")
        if (std_src / f"{c}.rtg").is_file():
            shutil.copy2(std_src / f"{c}.rtg", bundle_dir / "std" / f"{c}.rtg")
            shutil.copy2(std_src / f"{c}.rtg", bundle_dir / "lib" / f"{c}.rtg")
        if (std_src / f"{c}.optimized").is_file():
            shutil.copy2(std_src / f"{c}.optimized", bundle_dir / "std" / f"{c}.optimized")
            shutil.copy2(std_src / f"{c}.optimized", bundle_dir / "std" / f"{c}.rts")
            shutil.copy2(std_src / f"{c}.optimized", bundle_dir / "lib" / f"{c}.rts")

    win_img = rattle_dir / "bootstrap" / "image" / "windows"
    for helper in ("rattle-win.ps1", "install.ps1"):
        hp = win_img / helper
        if hp.is_file():
            shutil.copy2(hp, bundle_dir / helper)
    win_prove = rattle_dir / "bootstrap" / "windows_prove.py"
    if win_prove.is_file():
        shutil.copy2(win_prove, bundle_dir / "windows_prove.py")

    repo_root = rattle_dir.parent
    commit = "unknown"
    branch = "unknown"
    try:
        commit = subprocess.check_output(["git", "-C", str(repo_root), "rev-parse", "HEAD"], text=True).strip()
        branch = subprocess.check_output(["git", "-C", str(repo_root), "rev-parse", "--abbrev-ref", "HEAD"], text=True).strip()
    except Exception:
        pass
    short_commit = commit[:12] if commit != "unknown" else "unknown"
    ver_stamp = f"{rattle_version or '0.1.0'}+{short_commit}"
    extra_tools = build_stack_tools_native(repo_root, bundle_dir, ver_stamp) if with_stack_tools else []
    version_txt = (
        f"product=ScAGI/Rattle (Marxist-Leninist/rattle)\n"
        f"platform=windows-x86_64\n"
        f"version={rattle_version or '0.1.0'}\n"
        f"commit={commit}\n"
        f"branch={branch}\n"
        f"host_dll_backend={host_backend}\n"
        f"gpu_tools=emit_ptx.exe(sm_70,sm_75,sm_80,sm_87,sm_90),gpu.exe(CUDA-driver+CUDA-graphs),cargo-rattle(--image+ptx+prove)\n"
        f"built_utc={datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}\n"
        f"proof_status=windows-mir-verdict-supported (rattle verdict --target x86_64-windows proves MIR + stated foreign/0-axiom assumptions; Windows executables use --unproved; Linux-target proof-kit replay supported via cargo-rattle prove)\n"
    )
    (bundle_dir / "VERSION.txt").write_text(version_txt, encoding="utf-8")

    # Complete SHA256SUMS keeping all executables, DLL, std/*, lib/*, VERSION.txt, helpers together
    top_names = [
        "rattle.exe", "rattle_host.dll", "emit_ptx.exe", "gpu.exe",
        "cargo-rattle.exe", "cargo-rattle", "cargo_rattle.py", "cargo-rattle.cmd",
        "VERSION.txt", "rattle-win.ps1", "install.ps1", "windows_prove.py",
    ]
    files_to_hash: list[Path] = [bundle_dir / n for n in top_names if (bundle_dir / n).is_file()]
    for sub in ("std", "lib"):
        for p in sorted((bundle_dir / sub).iterdir()):
            if p.is_file():
                files_to_hash.append(p)
    sum_lines = [f"{sha256_file(p)}  {p.relative_to(bundle_dir).as_posix()}" for p in files_to_hash]
    (bundle_dir / "SHA256SUMS").write_text("\n".join(sum_lines) + "\n", encoding="utf-8")
    print(f"windows_native: packaged complete Windows bundle in {bundle_dir} ({len(sum_lines)} hashed files; tools={extra_tools})", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=Path, required=True, help="Directory holding prebuilt rattle.exe and rattle_host.dll")
    ap.add_argument("--out", type=Path, default=None, help="Output bundle directory (default: rattle/build/windows-native)")
    ap.add_argument("--antt", type=Path, default=None, help="Optional native antt.exe to regenerate listings/src/lib.rt")
    ap.add_argument("--whole-program", action="store_true", help="Compile compiler crates as a single -O3 --whole-program object")
    ap.add_argument("--optimize", action="store_true", help="Compile each crate in parallel with -O3 --profile (matches bootstrap.sh Stage 4/5)")
    ap.add_argument("--verify-self-host", action="store_true", help="Run 2-generation build and verify byte-identical rattle.exe")
    ap.add_argument("--rebuild-host-dll", action="store_true", help="Also rebuild rattle_host.dll natively on Windows via build.ps1")
    ap.add_argument("--host-dll", type=Path, default=None, help="Use a prebuilt verified rattle_host.dll instead of seed's DLL")
    ap.add_argument("--host-backend", default=None, help="Host DLL backend label for VERSION.txt")
    ap.add_argument("--reuse-stage1", action="store_true", help="Reuse existing stage1 artifacts in work dir when present")
    ap.add_argument("--jobs", type=int, default=1, help="Parallel crate workers respecting dependency DAG (default: 1)")
    ap.add_argument("--rattle-version", default=None, help="Version string stamped into cli/RATTLE_VERSION")
    ap.add_argument("--rattle-commit", default=None, help="Commit hash stamped into cli/RATTLE_COMMIT (defaults to git HEAD)")
    ap.add_argument("--no-gpu-tools", action="store_true", help="Skip building emit_ptx.exe, gpu.exe, and cargo-rattle.exe")
    args = ap.parse_args()

    rattle_dir = Path(__file__).resolve().parents[1]
    out_bundle = (args.out or (rattle_dir / "build" / "windows-native")).resolve()
    work_root = out_bundle.parent / (out_bundle.name + "-work")
    seed_dir = args.seed.resolve()
    if not (seed_dir / "rattle.exe").is_file() or not (seed_dir / "rattle_host.dll").is_file():
        raise SystemExit(f"Seed directory must contain rattle.exe and rattle_host.dll: {seed_dir}")

    build_dir = work_root / "gen"
    staged_dir = work_root / "sources"
    generate_sources_native(rattle_dir, build_dir, args.antt)
    prepare_sources_native(rattle_dir, build_dir, staged_dir)

    effective_seed = seed_dir
    host_backend = args.host_backend or "inherited-from-seed"
    if args.host_dll is not None:
        effective_seed = work_root / "seed-with-new-dll"
        effective_seed.mkdir(parents=True, exist_ok=True)
        shutil.copy2(seed_dir / "rattle.exe", effective_seed / "rattle.exe")
        shutil.copy2(args.host_dll.resolve(), effective_seed / "rattle_host.dll")
        host_backend = args.host_backend or "native-windows-msvc"
    elif args.rebuild_host_dll:
        shims_path = work_root / "antt.shims"
        generate_shims_native(seed_dir, staged_dir, shims_path)
        dll_work = work_root / "host-dll"
        ps1 = rattle_dir / "bootstrap" / "image" / "windows" / "build.ps1"
        subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps1),
             "-Shims", str(shims_path), "-Work", str(dll_work)],
            check=True,
        )
        effective_seed = work_root / "seed-with-new-dll"
        effective_seed.mkdir(parents=True, exist_ok=True)
        shutil.copy2(seed_dir / "rattle.exe", effective_seed / "rattle.exe")
        shutil.copy2(dll_work / "rattle_host.dll", effective_seed / "rattle_host.dll")
        host_backend = args.host_backend or "native-windows-msvc"

    rattle_commit = args.rattle_commit
    if rattle_commit is None:
        try:
            rattle_commit = subprocess.check_output(
                ["git", "-C", str(rattle_dir.parent), "rev-parse", "HEAD"], text=True
            ).strip()
        except Exception:
            rattle_commit = None

    profile_path = rattle_dir / "compiler" / "cli" / "rattle" / "profile.txt"
    stage1 = work_root / "stage1"
    run_stage(
        effective_seed,
        staged_dir,
        stage1,
        whole=args.whole_program,
        optimize=args.optimize,
        profile_path=profile_path if args.optimize else None,
        reuse_existing=args.reuse_stage1,
        jobs=args.jobs,
        rattle_version=args.rattle_version,
        rattle_commit=rattle_commit,
    )
    final_stage = stage1
    if args.verify_self_host:
        stage2 = work_root / "stage2"
        run_stage(
            stage1,
            staged_dir,
            stage2,
            whole=args.whole_program,
            optimize=args.optimize,
            profile_path=profile_path if args.optimize else None,
            check_dir=stage1,
            jobs=args.jobs,
            rattle_version=args.rattle_version,
            rattle_commit=rattle_commit,
        )
        print("windows_native: Stage 1 and Stage 2 wrote byte-identical interfaces, objects, and rattle.exe!", flush=True)
        final_stage = stage2

    if not args.no_gpu_tools:
        build_emit_ptx_native(
            rattle_dir,
            build_dir,
            staged_dir,
            final_stage,
            whole=args.whole_program,
            optimize=args.optimize,
            jobs=args.jobs,
            rattle_version=args.rattle_version,
            rattle_commit=rattle_commit,
        )

    package_windows_bundle(
        rattle_dir,
        final_stage,
        out_bundle,
        host_backend=host_backend,
        rattle_version=args.rattle_version,
        with_stack_tools=not args.no_gpu_tools,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
