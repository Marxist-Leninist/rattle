#!/usr/bin/env python3
"""
Unified effect-set & human-readable contract report generator for Rattle (.rt) files.
Extracts #[total], #[never_panics], #[unconfined], #[constant_time], unsafe, extern "C",
requires, and ensures clauses into a plain-English + JSON summary.
"""
import json
import re
import sys
from pathlib import Path

ATTR_RE = re.compile(r"#\[([A-Za-z0-9_(),\"\s=]+)\]")
FN_RE = re.compile(r"^(?:pub\s+)?(?:extern\s+\"C\"\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)(?:\s*->\s*([A-Za-z0-9_<>]+))?")

def humanize_clause(expr: str) -> str:
    s = " ".join(expr.split())
    s = s.replace("×", "AND").replace("→", "implies").replace("≡", "==").replace("≤", "<=").replace("≥", ">=")
    return s

def parse_rt(path: Path):
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    funcs = []
    attrs = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("#["):
            for m in ATTR_RE.finditer(line):
                attrs.append(m.group(1).strip())
            i += 1
            continue
        m = FN_RE.match(line)
        if m:
            name, params, ret = m.group(1), m.group(2).strip(), m.group(3) or "()"
            is_ffi = 'extern "C"' in line
            # Collect requires/ensures until body '{'
            requires, ensures = [], []
            j = i + 1
            while j < len(lines) and not lines[j].strip().startswith("{"):
                s = lines[j].strip()
                if s.startswith("requires"):
                    blk = [s]
                    while "}" not in blk[-1] and j + 1 < len(lines):
                        j += 1
                        blk.append(lines[j].strip())
                    raw = " ".join(blk).split("{", 1)[-1].rsplit("}", 1)[0]
                    requires.append(humanize_clause(raw))
                elif s.startswith("ensures"):
                    blk = [s]
                    while "}" not in blk[-1] and j + 1 < len(lines):
                        j += 1
                        blk.append(lines[j].strip())
                    raw = " ".join(blk).split("{", 1)[-1].rsplit("}", 1)[0]
                    ensures.append(humanize_clause(raw))
                j += 1
            effects = []
            if "total" in attrs:
                effects.append("terminates")
            else:
                effects.append("may_diverge")
            if "never_panics" in attrs or "total" in attrs:
                effects.append("no_panic")
            else:
                effects.append("may_panic")
            if "unconfined" in attrs:
                effects.append("io_syscall")
            else:
                effects.append("pure_no_syscall")
            if is_ffi:
                effects.append("c_abi_export")
            if "constant_time" in attrs:
                effects.append("ct_static_tagged")
            funcs.append({
                "name": name,
                "signature": f"({params}) -> {ret}",
                "attrs": list(attrs),
                "effects": effects,
                "requires_plain": requires,
                "ensures_plain": ensures,
            })
            attrs = []
        elif line and not line.startswith("//") and not line.startswith("///"):
            attrs = []
        i += 1
    return {"file": str(path.name), "functions": funcs}

def main():
    if len(sys.argv) < 2:
        print("usage: effect_contract_report.py <file.rt> [--json]", file=sys.stderr)
        sys.exit(2)
    path = Path(sys.argv[1])
    rep = parse_rt(path)
    if "--json" in sys.argv[2:]:
        print(json.dumps(rep, indent=2))
        return
    print(f"# Effect & Contract Report: {rep['file']}")
    for fn in rep["functions"]:
        print(f"- `{fn['name']}{fn['signature']}`")
        print(f"  - Effects: {', '.join(fn['effects'])}")
        if fn["requires_plain"]:
            print(f"  - Requires: {'; '.join(fn['requires_plain'])}")
        else:
            print("  - Requires: none (total over full type domain)")
        if fn["ensures_plain"]:
            print(f"  - Ensures: {'; '.join(fn['ensures_plain'])}")

if __name__ == "__main__":
    main()
