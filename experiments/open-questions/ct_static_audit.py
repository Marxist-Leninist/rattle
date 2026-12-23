#!/usr/bin/env python3
"""
Static constant-time proxy checker for #[constant_time]-annotated Rattle (.rt) functions.
HONEST LIMIT: This is a syntactic/static proxy (rejects conditional branches, data-dependent
loops, variable-latency div/mod, and array/table indexing inside #[constant_time] bodies).
It is NOT a full microarchitectural timing, cache, or speculative-execution proof.
"""
import re
import sys
from pathlib import Path

FORBIDDEN_PATTERNS = [
    (re.compile(r"\bif\b"), "conditional branch `if`"),
    (re.compile(r"\bmatch\b"), "conditional branch `match`"),
    (re.compile(r"\bwhile\b|\bfor\b"), "data-dependent loop"),
    (re.compile(r"[A-Za-z_][A-Za-z0-9_]*\s*\["), "potential secret-indexed lookup `x[...]`"),
    (re.compile(r"/|%"), "variable-latency integer division/modulo"),
]

def audit_file(path: Path):
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    findings = []
    in_ct = False
    saw_fn = False
    in_spec = False
    in_body = False
    brace_depth = 0
    fn_name = ""
    for lineno, line in enumerate(lines, 1):
        stripped = line.split("//", 1)[0].strip()
        if not stripped:
            continue
        if "#[constant_time]" in stripped:
            in_ct = True
            saw_fn = False
            in_spec = False
            in_body = False
            brace_depth = 0
            continue
        if in_ct and not saw_fn:
            m = re.search(r"\bfn\s+([A-Za-z_][A-Za-z0-9_]*)", stripped)
            if m:
                fn_name = m.group(1)
                saw_fn = True
        if in_ct and saw_fn and not in_body:
            if stripped.startswith("requires") or stripped.startswith("ensures"):
                in_spec = True
            if in_spec:
                brace_depth += stripped.count("{") - stripped.count("}")
                if brace_depth <= 0 and "}" in stripped:
                    in_spec = False
                    brace_depth = 0
                continue
            if "{" in stripped:
                in_body = True
                brace_depth = stripped.count("{") - stripped.count("}")
                body_part = stripped.split("{", 1)[1]
                for pat, desc in FORBIDDEN_PATTERNS:
                    if pat.search(body_part):
                        findings.append((lineno, fn_name, desc, line.strip()))
                if brace_depth <= 0 and "}" in stripped:
                    in_ct = False
                    in_body = False
                continue
        if in_ct and in_body:
            for pat, desc in FORBIDDEN_PATTERNS:
                if pat.search(stripped):
                    findings.append((lineno, fn_name, desc, line.strip()))
            brace_depth += stripped.count("{") - stripped.count("}")
            if brace_depth <= 0:
                in_ct = False
                in_body = False
    return findings

def main():
    if len(sys.argv) < 2:
        print("usage: ct_static_audit.py <file.rt>...", file=sys.stderr)
        sys.exit(2)
    failed = 0
    for arg in sys.argv[1:]:
        p = Path(arg)
        findings = audit_file(p)
        if findings:
            failed = 1
            for lineno, fn_name, desc, src in findings:
                print(f"CT_FAIL {p}:{lineno} in `{fn_name}`: forbidden {desc}: {src}")
        else:
            print(f"CT_PASS {p}: no forbidden constructs in #[constant_time] bodies (static proxy only)")
    sys.exit(failed)

if __name__ == "__main__":
    main()
