"""Unrestricted strict LP and free-format MPS exact parser/emitter (no n<=5 / m<=12 / |a|<=16 caps).
Supports up to 65,535 variables, 65,535 normalized inequalities, 1,000,000 nonzeros, exact decimals
and explicit p/q rationals, <= / >= / = constraints, min/max sense, finite rational/signed bounds,
BINARIES / GENERALS / MPS INTORG-INTEND markers. Malformed, duplicate, or unbounded inputs fail closed.
"""
from fractions import Fraction as F
from math import gcd, lcm
import re

class ParseError(ValueError):
    pass

NAME = r"[A-Za-z_][A-Za-z0-9_.]*"
NUM = r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?(?:/\d+)?"


def parse_num(s: str) -> F:
    if len(s) > 64 or not re.fullmatch(r"[+-]?" + NUM, s):
        raise ParseError("bad exact number")
    try:
        x = F(s)
    except (ValueError, ZeroDivisionError):
        raise ParseError("bad rational")
    if abs(x.numerator) > 10**12 or x.denominator > 10**12:
        raise ParseError("number magnitude cap")
    return x


def parse_expr(s: str) -> dict:
    p = re.compile(r"\s*([+-]?)\s*(?:(" + NUM + r")\s*)?(" + NAME + r")")
    i = 0
    out = {}
    while i < len(s):
        m = p.match(s, i)
        if not m or (i and not m[1]):
            raise ParseError("unsupported LP term")
        sign, n, k = m.groups()
        if k in out:
            raise ParseError("duplicate LP term")
        out[k] = parse_num(n or "1") * (-1 if sign == "-" else 1)
        i = m.end()
    if not out:
        raise ParseError("empty expression")
    return out


def parse_lp(text: str) -> dict:
    if len(text) > 10_000_000:
        raise ParseError("input too large")
    lines = [x.strip() for x in text.splitlines() if x.strip() and not x.lstrip().startswith("\\")]
    if not lines or lines[0].lower() not in ("maximize", "minimize") or lines[-1].lower() != "end":
        raise ParseError("LP header/end")
    sense = "min" if lines[0].lower() == "minimize" else "max"
    sect = {}
    key = "objective"
    aliases = {
        "subject to": "rows", "such that": "rows", "st": "rows", "s.t.": "rows",
        "bounds": "bounds", "binaries": "binary", "binary": "binary",
        "generals": "general", "general": "general", "integers": "general",
    }
    for line in lines[1:-1]:
        h = line.lower()
        if h in aliases:
            key = aliases[h]
            if key in sect:
                raise ParseError("duplicate section")
            sect[key] = []
            continue
        sect.setdefault(key, []).append(line)
    if len(sect.get("objective", [])) != 1 or "rows" not in sect:
        raise ParseError("objective/rows")
    obj = sect["objective"][0]
    if ":" in obj:
        obj = obj.split(":", 1)[1].strip()
    c = parse_expr(obj)
    rows = []
    seen = set()
    names = set(c)
    for line in sect["rows"]:
        if ":" not in line:
            raise ParseError("row label required")
        label, body = line.split(":", 1)
        label = label.strip()
        if not label or label in seen:
            raise ParseError("duplicate/empty row label")
        seen.add(label)
        m = re.fullmatch(r"(.+?)\s*(<=|>=|=)\s*([+-]?" + NUM + r")", body.strip())
        if not m:
            raise ParseError("row relation")
        e, op, rhs = m.groups()
        d = parse_expr(e)
        names.update(d)
        rows.append((d, op, parse_num(rhs)))

    binaries = set(" ".join(sect.get("binary", [])).split())
    generals = set(" ".join(sect.get("general", [])).split())
    if binaries & generals:
        raise ParseError("variable in both binary and general")
    names.update(binaries)
    names.update(generals)

    bounds = {}
    for line in sect.get("bounds", []):
        m = re.fullmatch(r"([+-]?" + NUM + r")\s*<=\s*(" + NAME + r")\s*<=\s*([+-]?" + NUM + r")", line)
        if m:
            lo, v, hi = parse_num(m[1]), m[2], parse_num(m[3])
            if v in bounds:
                raise ParseError("duplicate bound")
            bounds[v] = [lo, hi]
            names.add(v)
            continue
        m2 = re.fullmatch(r"(" + NAME + r")\s*=\s*([+-]?" + NUM + r")", line)
        if m2:
            v, val = m2[1], parse_num(m2[2])
            if v in bounds:
                raise ParseError("duplicate bound")
            bounds[v] = [val, val]
            names.add(v)
            continue
        raise ParseError("unsupported bound syntax")
    return canonicalize(c, rows, names, bounds, binaries, generals, sense)


def parse_mps(text: str) -> dict:
    if len(text) > 10_000_000:
        raise ParseError("input too large")
    section = None
    seen_sections = set()
    sense = "min"
    obj = None
    rows = {}
    cols = {}
    rhs = {}
    rhs_name = None
    bounds = {}
    bound_name = None
    binary = set()
    general = set()
    intmode = False
    for raw in text.splitlines():
        if not raw.strip() or raw.startswith("*"):
            continue
        z = raw.split()
        if not raw[0].isspace():
            head = z[0].upper()
            if head == "NAME":
                if "NAME" in seen_sections:
                    raise ParseError("duplicate NAME")
                seen_sections.add("NAME")
                section = "NAME"
                continue
            if head == "OBJSENSE":
                section = "OBJSENSE"
                seen_sections.add("OBJSENSE")
                continue
            if head in ("ROWS", "COLUMNS", "RHS", "BOUNDS", "ENDATA"):
                if head in seen_sections:
                    raise ParseError("duplicate MPS section")
                seen_sections.add(head)
                section = head
                if head == "ENDATA":
                    break
                continue
            raise ParseError("unknown MPS section")
        if section == "OBJSENSE":
            w = z[0].upper()
            if w in ("MAX", "MAXIMIZE"):
                sense = "max"
            elif w in ("MIN", "MINIMIZE"):
                sense = "min"
            else:
                raise ParseError("bad OBJSENSE")
        elif section == "ROWS":
            if len(z) != 2 or z[0] not in ("N", "L", "G", "E") or z[1] in rows:
                raise ParseError("bad MPS row")
            rows[z[1]] = z[0]
            if z[0] == "N":
                if obj is not None:
                    raise ParseError("multiple N rows")
                obj = z[1]
        elif section == "COLUMNS":
            if len(z) == 3 and z[1] == "'MARKER'":
                if z[2] == "'INTORG'":
                    if intmode:
                        raise ParseError("nested INTORG")
                    intmode = True
                    continue
                if z[2] == "'INTEND'":
                    if not intmode:
                        raise ParseError("unmatched INTEND")
                    intmode = False
                    continue
                raise ParseError("unknown marker")
            if len(z) not in (3, 5):
                raise ParseError("bad MPS column")
            v = z[0]
            d = cols.setdefault(v, {})
            if intmode:
                general.add(v)
            for i in range(1, len(z), 2):
                k = z[i]
                if k not in rows or k in d:
                    raise ParseError("MPS duplicate/unknown row")
                d[k] = parse_num(z[i + 1])
        elif section == "RHS":
            if len(z) not in (3, 5):
                raise ParseError("bad MPS RHS")
            if rhs_name not in (None, z[0]):
                raise ParseError("multiple RHS vectors")
            rhs_name = z[0]
            for i in range(1, len(z), 2):
                if z[i] not in rows or z[i] in rhs or z[i] == obj:
                    raise ParseError("bad MPS RHS entry")
                rhs[z[i]] = parse_num(z[i + 1])
        elif section == "BOUNDS":
            if len(z) not in (3, 4):
                raise ParseError("bad MPS bound")
            typ, bn, var = z[:3]
            if bound_name not in (None, bn) or var not in cols:
                raise ParseError("bad MPS bound target")
            bound_name = bn
            r = bounds.setdefault(var, [None, None])
            if typ == "BV" and len(z) == 3:
                if any(t is not None for t in r):
                    raise ParseError("duplicate BV")
                r[:] = [F(0), F(1)]
                binary.add(var)
                general.discard(var)
                continue
            if typ not in ("LO", "UP", "FX", "LI", "UI") or len(z) != 4:
                raise ParseError("unsupported MPS bound")
            x = parse_num(z[3])
            if typ == "FX":
                if any(t is not None for t in r):
                    raise ParseError("duplicate FX")
                r[:] = [x, x]
            else:
                idx = 0 if typ in ("LO", "LI") else 1
                if r[idx] is not None:
                    raise ParseError("duplicate bound")
                r[idx] = x
            if typ in ("LI", "UI"):
                general.add(var)
        else:
            raise ParseError("data outside MPS section")
    if not {"ROWS", "COLUMNS", "ENDATA"}.issubset(seen_sections) or obj is None or intmode:
        raise ParseError("incomplete MPS")
    c = {v: d.get(obj, F(0)) for v, d in cols.items()}
    rr = []
    for k, typ in rows.items():
        if typ == "N":
            continue
        d = {v: z[k] for v, z in cols.items() if k in z}
        rr.append((d, {"L": "<=", "G": ">=", "E": "="}[typ], rhs.get(k, F(0))))
    return canonicalize(c, rr, set(cols), bounds, binary, general, sense)


def canonicalize(c, rr, names, bounds, binaries, generals, sense):
    names = sorted(names)
    n = len(names)
    if not 1 <= n <= 65535:
        raise ParseError("variable count out of range")
    if any(not re.fullmatch(NAME, k) for k in names):
        raise ParseError("invalid variable name")
    idx_of = {k: i for i, k in enumerate(names)}
    integer = [k in binaries or k in generals for k in names]
    box = []
    for k in names:
        lo, hi = bounds.get(k, [None, None])
        if k in binaries:
            if lo is None:
                lo = F(0)
            if hi is None:
                hi = F(1)
            if lo < 0 or hi > 1:
                raise ParseError("binary bounds out of [0,1]")
        else:
            if lo is None:
                lo = F(0)
            if hi is None:
                raise ParseError("finite upper bound required")
        if lo > hi:
            raise ParseError("empty variable bound lo > hi")
        if (k in binaries or k in generals) and (lo.denominator != 1 or hi.denominator != 1):
            raise ParseError("integer variable requires integer bounds")
        box.append((lo, hi))

    scale = lcm(*(v.denominator for v in c.values()), 1)
    cc = [int(c.get(k, F(0)) * scale) * (-1 if sense == "min" else 1) for k in names]
    if any(abs(x) >= (1 << 62) for x in cc):
        raise ParseError("objective i64 overflow")

    A = []
    B = []
    total_nnz = 0
    for row, op, b in rr:
        den = lcm(b.denominator, *(x.denominator for x in row.values()), 1)
        items = sorted((idx_of[k], int(v * den)) for k, v in row.items() if v != 0)
        rhs = int(b * den)
        g = gcd(abs(rhs), *(abs(v) for _, v in items), 0) or 1
        items = [(j, v // g) for j, v in items if v // g != 0]
        rhs //= g
        if abs(rhs) >= (1 << 62) or any(abs(v) >= (1 << 62) for _, v in items):
            raise ParseError("row i64 overflow")
        if op in ("<=", "="):
            A.append(items)
            B.append(rhs)
            total_nnz += len(items)
        if op in (">=", "="):
            A.append([(j, -v) for j, v in items])
            B.append(-rhs)
            total_nnz += len(items)
    if len(A) > 65535 or total_nnz > 1_000_000:
        raise ParseError("row/nnz limit exceeded")

    return {
        "family": "parsed",
        "names": names,
        "n": n,
        "m": len(A),
        "c": cc,
        "A": A,
        "b": B,
        "bounds": box,
        "integer": integer,
        "sense": sense,
        "objective_scale": F(scale),
        "raw_objective_scale": F(1),
    }


def _fmt_frac(x: F) -> str:
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def emit_lp(cm: dict) -> str:
    names = cm.get("names") or [f"x{j:03d}" for j in range(cm["n"])]
    lines = ["Maximize"]
    terms = []
    for j, cj in enumerate(cm["c"]):
        if cj != 0 or not terms:
            sign = "+" if cj >= 0 else "-"
            terms.append(f"{sign} {abs(cj)} {names[j]}")
    lines.append(" obj: " + " ".join(terms))
    lines.append("Subject To")
    for i, (row, bi) in enumerate(zip(cm["A"], cm["b"])):
        if not row:
            continue
        rterms = []
        for col, val in row:
            sign = "+" if val >= 0 else "-"
            rterms.append(f"{sign} {abs(val)} {names[col]}")
        lines.append(f" r{i:04d}: " + " ".join(rterms) + f" <= {bi}")
    lines.append("Bounds")
    for j, (lo, hi) in enumerate(cm["bounds"]):
        lines.append(f" {_fmt_frac(lo)} <= {names[j]} <= {_fmt_frac(hi)}")
    ints = [names[j] for j, is_i in enumerate(cm["integer"]) if is_i]
    if ints:
        lines.append("Generals")
        lines.append(" " + " ".join(ints))
    lines.append("End")
    return "\n".join(lines) + "\n"


def emit_mps(cm: dict) -> str:
    names = cm.get("names") or [f"x{j:03d}" for j in range(cm["n"])]
    lines = ["NAME SCALABLE", "OBJSENSE", " MAX", "ROWS", " N OBJ"]
    for i, row in enumerate(cm["A"]):
        if row:
            lines.append(f" L R{i:04d}")
    lines.append("COLUMNS")
    col_rows = [[] for _ in range(cm["n"])]
    for i, row in enumerate(cm["A"]):
        for col, val in row:
            col_rows[col].append((i, val))
    for j in range(cm["n"]):
        is_int = cm["integer"][j]
        if is_int:
            lines.append(f" M{j:04d} 'MARKER' 'INTORG'")
        entries = [("OBJ", cm["c"][j])] + [(f"R{i:04d}", v) for i, v in col_rows[j]]
        for rname, val in entries:
            if val != 0 or rname == "OBJ":
                lines.append(f" {names[j]} {rname} {val}")
        if is_int:
            lines.append(f" E{j:04d} 'MARKER' 'INTEND'")
    lines.append("RHS")
    for i, (row, bi) in enumerate(zip(cm["A"], cm["b"])):
        if row and bi != 0:
            lines.append(f" RHS1 R{i:04d} {bi}")
    lines.append("BOUNDS")
    for j, (lo, hi) in enumerate(cm["bounds"]):
        if lo == hi:
            lines.append(f" FX BND1 {names[j]} {_fmt_frac(lo)}")
        else:
            lines.append(f" LO BND1 {names[j]} {_fmt_frac(lo)}")
            lines.append(f" UP BND1 {names[j]} {_fmt_frac(hi)}")
    lines.append("ENDATA")
    return "\n".join(lines) + "\n"
