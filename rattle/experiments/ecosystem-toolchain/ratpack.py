#!/usr/bin/env python3
"""Experimental offline Rattle package resolver and explicitly unproved builder."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

SCHEMA = 1
LIBRARIES = ("core", "os", "access", "global", "alloc", "heap", "std")
TARGET = "x86_64-linux"
NAME = re.compile(r"[a-z][a-z0-9_]{0,63}\Z")
VERSION = re.compile(r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)(?:-[A-Za-z0-9.-]+)?\Z")
COMPONENT = re.compile(r"[A-Za-z0-9_.-]+\Z")
MAX_PACKAGES, MAX_FILES = 128, 20000
MAX_FILE, MAX_TOTAL = 64 << 20, 512 << 20
MAX_COMPILER = 256 << 20


class PackError(ValueError):
    pass


def require(test, message):
    if not test:
        raise PackError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate JSON key: " + key)
        result[key] = value
    return result


def parse(data):
    try:
        return json.loads(data.decode("utf-8"), object_pairs_hook=unique_object)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise PackError("invalid UTF-8 JSON: " + str(exc)) from exc


def canonical(value):
    return (json.dumps(value, ensure_ascii=True, sort_keys=True,
                       separators=(",", ":")) + "\n").encode("ascii")


def package_id(name, version):
    require(isinstance(name, str) and NAME.fullmatch(name),
            "invalid crate name")
    require(isinstance(version, str) and len(version) <= 80 and VERSION.fullmatch(version),
            "version must be an exact version, not a range")
    return name, version


def relpath(value):
    require(isinstance(value, str) and 0 < len(value) <= 1024, "invalid file path")
    parts = value.split("/")
    require(all(COMPONENT.fullmatch(p) and p not in (".", "..")
                for p in parts), "unsafe relative path: " + value)
    require(parts[0] in ("src", "specs", "proofs"), "file outside package trees: " + value)
    return value


def manifest(raw, name, version):
    obj = parse(raw)
    require(isinstance(obj, dict) and set(obj) == {
        "schema", "name", "version", "root", "dependencies", "library", "files"
    }, "invalid manifest fields")
    require(type(obj["schema"]) is int and obj["schema"] == SCHEMA, "manifest schema")
    require(package_id(obj["name"], obj["version"]) == (name, version),
            "manifest identity mismatch")
    require(type(obj["library"]) is bool, "library must be boolean")
    require(obj["library"] == (name in LIBRARIES), "library crate classification mismatch")
    require(isinstance(obj["dependencies"], dict) and len(obj["dependencies"]) <= MAX_PACKAGES,
            "invalid dependencies")
    for dn, dv in obj["dependencies"].items():
        package_id(dn, dv)
    require(isinstance(obj["files"], list) and len(obj["files"]) <= MAX_FILES,
            "invalid files list")
    files = [relpath(f) for f in obj["files"]]
    require(len(set(files)) == len(files), "duplicate package path")
    root = relpath(obj["root"])
    require(root.startswith("src/") and root.endswith((".rt", ".rs")) and root in files,
            "root must be listed Rattle/Rust source")
    obj["files"] = sorted(files)
    return obj


def disk_read(base, relative, maxsize=MAX_FILE):
    """Trusted local registry only. Reject links and non-regular files."""
    base = Path(base)
    require(not base.is_symlink(), "symlink base")
    current = base
    for segment in relative.split("/"):
        current = current / segment
        require(not current.is_symlink(), "symlink is not a package input")
    require(current.is_file(), "missing/non-regular file: " + relative)
    with current.open("rb") as stream:
        value = stream.read(maxsize + 1)
    require(len(value) <= maxsize, "file exceeds configured limit")
    return value


def resolve(read, name, version, compiler_bytes):
    """Resolve a single exact-version DAG. Read is (relative path)->bytes."""
    package_id(name, version)
    require(len(compiler_bytes) <= MAX_COMPILER, "compiler exceeds size limit")
    seen, visiting, packages, snapshot = {}, set(), [], {}
    total = files_count = 0

    def visit(n, v):
        nonlocal total, files_count
        if n in seen:
            require(seen[n] == v, "version conflict for " + n)
            require(n not in visiting, "dependency cycle at " + n)
            return
        require(len(seen) < MAX_PACKAGES, "too many packages")
        seen[n], prefix = v, n + "/" + v + "/"
        visiting.add(n)
        raw = read(prefix + "package.json")
        require(len(raw) <= 1 << 20, "manifest too large")
        total += len(raw)
        require(total <= MAX_TOTAL, "package byte budget exceeded")
        mf = manifest(raw, n, v)
        for dn, dv in sorted(mf["dependencies"].items()):
            visit(dn, dv)
        values = {}
        for path in mf["files"]:
            data = read(prefix + path)
            require(len(data) <= MAX_FILE, "file exceeds configured limit")
            total += len(data)
            files_count += 1
            require(total <= MAX_TOTAL and files_count <= MAX_FILES,
                    "package byte/file budget exceeded")
            values[path] = data
        packages.append({"name": n, "version": v, "root": mf["root"],
                         "dependencies": mf["dependencies"], "library": mf["library"],
                         "manifest_sha256": digest(raw),
                         "files": {p: digest(b) for p, b in values.items()}})
        snapshot[n] = values
        visiting.remove(n)

    visit(name, version)
    return ({"schema": SCHEMA, "target": TARGET, "mode": "unproved",
             "compiler_sha256": digest(compiler_bytes),
             "root": {"name": name, "version": version},
             "packages": packages}, snapshot)


def check_lock(locked, resolved):
    # Strict serialized value equality, not Python's bool == int equivalence.
    require(canonical(locked) == canonical(resolved),
            "lock mismatch: inputs, versions, compiler or target changed")


def build_argv(lock, compiler, output, stage):
    argv = [str(compiler), "build", "--unproved", "--crate-name",
            lock["root"]["name"], "--output", str(output)]
    names = {p["name"] for p in lock["packages"] if p["library"]}
    if names:
        argv += ["--library-crates", ",".join(n for n in LIBRARIES if n in names)]
    for p in lock["packages"]:
        src = str(Path(stage) / p["name"] / p["root"])
        require("," not in src, "compiler's comma-delimited input path contains comma")
        argv.append(p["name"] + "=" + src
                    + "".join("," + d for d in sorted(p["dependencies"])))
    return argv


def vendor(args):
    n, v = package_id(args.name, args.version)
    source = Path(args.source).absolute()
    registry = Path(args.registry).absolute()
    require(not source.is_symlink() and source.is_dir(), "source directory required")
    dst = registry / n / v
    require(not dst.exists() and not dst.is_symlink(), "package version already exists")
    dependencies = {}
    for item in args.dep:
        require(item.count("=") == 1, "dependency must be NAME=VERSION")
        dn, dv = package_id(*item.split("="))
        require(dn not in dependencies, "duplicate dependency")
        dependencies[dn] = dv
    files = []
    values = {}
    total = 0
    for folder in ("src", "specs", "proofs"):
        start = source / folder
        if not start.exists() and not start.is_symlink():
            continue
        require(not start.is_symlink() and start.is_dir(), "expected package source tree")
        for curr, dirs, names in os.walk(start, followlinks=False):
            for sub in dirs:
                require(not (Path(curr) / sub).is_symlink(), "symlink directory")
            for filename in names:
                relative = (Path(curr) / filename).relative_to(source).as_posix()
                relpath(relative)
                data = disk_read(source, relative)
                total += len(data)
                require(total <= MAX_TOTAL and len(files) < MAX_FILES, "vendor budget exceeded")
                files.append(relative)
                values[relative] = data
    mf = {"schema": SCHEMA, "name": n, "version": v,
          "root": args.root, "dependencies": dependencies,
          "library": n in LIBRARIES, "files": sorted(files)}
    raw = canonical(mf)
    manifest(raw, n, v)
    require(not registry.is_symlink() and not (registry / n).is_symlink(),
            "registry path cannot be symlink")
    dst.parent.mkdir(parents=True, exist_ok=True)
    # The temporary destination is a sibling so rename stays on the same FS.
    with tempfile.TemporaryDirectory(prefix=".ratpack-", dir=dst.parent) as tmp:
        stage = Path(tmp) / "package"
        stage.mkdir()
        for filename, data in values.items():
            target = stage / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        (stage / "package.json").write_bytes(raw)
        require(not dst.exists() and not dst.is_symlink(), "package version already exists")
        stage.rename(dst)
    return {"package": n, "version": v, "manifest_sha256": digest(raw),
            "files": len(files)}


def build(lock, snapshot, compiler_bytes, output, timeout):
    target = Path(output).absolute()
    require(not target.exists() and not target.is_symlink(), "output already exists")
    require(target.parent.is_dir(), "output parent must exist")
    with tempfile.TemporaryDirectory(prefix=".ratpack-build-", dir=target.parent) as tmp:
        tmp = Path(tmp)
        require("," not in str(tmp), "staging directory cannot contain a comma")
        compiler = tmp / "rattle"
        compiler.write_bytes(compiler_bytes)
        compiler.chmod(0o500)
        for name, values in snapshot.items():
            for filename, data in values.items():
                p = tmp / "inputs" / name / filename
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(data)
        candidate = tmp / "candidate"
        argv = build_argv(lock, compiler, candidate, tmp / "inputs")
        subprocess.run(argv, shell=False, cwd=tmp, check=True, timeout=timeout,
                       stdin=subprocess.DEVNULL, stdout=sys.stderr,
                       env={"PATH": os.defpath, "LANG": "C", "LC_ALL": "C"})
        require(candidate.is_file() and not candidate.is_symlink(), "compiler emitted no regular output")
        require(candidate.stat().st_mode & 0o111, "compiler output not executable")
        # Exclusive publication: os.link fails if destination was created concurrently.
        with candidate.open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        os.link(candidate, target)
    return {"mode": "unproved", "target": TARGET, "output_sha256": sha,
            "compiler_sha256": lock["compiler_sha256"],
            "lock_sha256": digest(canonical(lock))}


def main(argv=None, *, read=disk_read, build_fn=build, out=None):
    out = out if out is not None else sys.stdout.buffer
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    v = subs.add_parser("vendor", help="copy a trusted local package into offline registry")
    for arg in ("registry", "source", "name", "version", "root"):
        v.add_argument("--" + arg, required=True)
    v.add_argument("--dep", default=[], action="append")
    for action in ("lock", "check", "plan", "build"):
        p = subs.add_parser(action)
        for arg in ("registry", "name", "version", "compiler"):
            p.add_argument("--" + arg, required=True)
        if action != "lock":
            p.add_argument("--lock", required=True)
        if action == "build":
            p.add_argument("--unproved", required=True, action="store_true")
            p.add_argument("--output", required=True)
            p.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args(argv)
    try:
        if args.action == "vendor":
            result = vendor(args)
        else:
            cp = Path(args.compiler).absolute()
            compiler = read(cp.parent, cp.name, MAX_COMPILER)
            lock, snapshot = resolve(lambda p: read(Path(args.registry), p),
                                     args.name, args.version, compiler)
            if args.action != "lock":
                lp = Path(args.lock).absolute()
                check_lock(parse(read(lp.parent, lp.name, 16 << 20)), lock)
            result = lock
            if args.action == "check":
                result = {"status": "locked", "lock_sha256": digest(canonical(lock)),
                          "mode": "unproved"}
            elif args.action == "plan":
                result = {"mode": "unproved", "argv": build_argv(lock, "STAGED_COMPILER",
                          "STAGED_OUTPUT", "STAGED_INPUTS")}
            elif args.action == "build":
                require(1 <= args.timeout <= 86400, "invalid timeout")
                result = build_fn(lock, snapshot, compiler, args.output, args.timeout)
        out.write(canonical(result))
        return 0
    except (PackError, OSError, subprocess.SubprocessError) as exc:
        print("ratpack: " + str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
