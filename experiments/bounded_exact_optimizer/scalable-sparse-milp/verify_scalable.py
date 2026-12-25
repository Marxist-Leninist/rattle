"""Independent pure-Python exact rational verifier and canonical sparse model packer.
Zero solver/simplex/B&B code; uses Python standard-library fractions.Fraction only.
Supports arbitrary dimensions (no n<=5, m<=12, |a|<=16, or 60-bit limits).
"""
from fractions import Fraction as F
from math import gcd, lcm
import struct


class Rejected(ValueError):
    pass


def need(ok, msg):
    if not ok:
        raise Rejected(msg)


def _to_frac(v):
    if isinstance(v, F):
        return v
    if isinstance(v, int):
        return F(v)
    if isinstance(v, str):
        return F(v)
    if isinstance(v, (list, tuple)) and len(v) == 2:
        return F(v[0], v[1])
    raise ValueError(f"unsupported rational value: {v!r}")


def canonicalize_fixture(raw):
    """Normalize any fixture dict into exact integer sparse CSR model + exact rational bounds/scale."""
    m = raw.get("model", raw)
    n = len(m["c"])
    cs = [_to_frac(x) for x in m["c"]]
    obj_scale = lcm(*(x.denominator for x in cs), 1)
    c_int = [int(x * obj_scale) for x in cs]
    sense = m.get("sense", "max")
    # Note: general-sparse FIXTURES already store normalized max c with objective_scale;
    # rational-simplex FIXTURES store direct max c (sense='max').
    existing_scale = _to_frac(m.get("objective_scale", 1))
    total_scale = existing_scale * obj_scale

    bounds = []
    for lo, hi in m["bounds"]:
        fl, fh = _to_frac(lo), _to_frac(hi)
        bounds.append((fl, fh))
    integer = [bool(x) for x in m["integer"]]

    A_sparse = []
    b_int = []
    for row, rhs in zip(m["A"], m["b"]):
        fb = _to_frac(rhs)
        if isinstance(row, dict):
            items = [(int(k), _to_frac(v)) for k, v in row.items() if _to_frac(v) != 0]
        else:
            items = [(j, _to_frac(v)) for j, v in enumerate(row) if _to_frac(v) != 0]
        items.sort(key=lambda kv: kv[0])
        den = lcm(fb.denominator, *(v.denominator for _, v in items), 1)
        iv = [(j, int(v * den)) for j, v in items]
        ib = int(fb * den)
        g = gcd(abs(ib), *(abs(v) for _, v in iv), 0) or 1
        iv = [(j, v // g) for j, v in iv if v // g != 0]
        ib //= g
        A_sparse.append(iv)
        b_int.append(ib)

    return {
        "family": raw.get("family", raw.get("name", "unnamed")),
        "n": n,
        "m": len(A_sparse),
        "c": c_int,
        "A": A_sparse,
        "b": b_int,
        "bounds": bounds,
        "integer": integer,
        "sense": sense,
        "objective_scale": total_scale,
        "raw_objective_scale": obj_scale,
    }


def pack_model(cm, node_budget=10000, pivot_budget=4000):
    """Pack canonical model into version-1 scalable wire request bytes."""
    n = cm["n"]
    m = cm["m"]
    buf = bytearray(struct.pack("<BIIII", 1, n, m, node_budget, pivot_budget))
    for cj, (lo, hi), is_int in zip(cm["c"], cm["bounds"], cm["integer"]):
        buf += struct.pack("<qqqqqB", cj, lo.numerator, lo.denominator, hi.numerator, hi.denominator, int(is_int))
    for row, bi in zip(cm["A"], cm["b"]):
        buf += struct.pack("<qI", bi, len(row))
        for col, val in row:
            buf += struct.pack("<Iq", col, val)
    return bytes(buf)


class Reader:
    def __init__(self, data):
        self.b = data
        self.i = 0

    def get(self, fmt):
        k = struct.calcsize(fmt)
        need(self.i + k <= len(self.b), "truncated frame")
        z = struct.unpack_from(fmt, self.b, self.i)
        self.i += k
        return z[0] if len(z) == 1 else z

    def read_bigint(self):
        hdr = self.get("<i")
        if hdr == 0:
            return 0
        neg = hdr < 0
        length = -hdr if neg else hdr
        need(length <= 4096 and self.i + 4 * length <= len(self.b), "bad bigint len")
        limbs = struct.unpack_from(f"<{length}I", self.b, self.i)
        self.i += 4 * length
        need(limbs[-1] != 0, "non-canonical bigint limb")
        val = 0
        for limb in reversed(limbs):
            val = (val << 32) | limb
        return -val if neg else val

    def read_bigrat(self):
        num = self.read_bigint()
        den = self.read_bigint()
        need(den > 0, "non-positive rational denominator")
        if num == 0:
            need(den == 1, "non-canonical zero rational")
            return F(0)
        return F(num, den)

    def tail(self, length):
        need(0 <= length <= len(self.b) - self.i, "bad proof length")
        out = self.b[self.i : self.i + length]
        self.i += length
        return out


def verify_primal(cm, x, box, check_int=True):
    need(len(x) == cm["n"], "primal dimension")
    for j, (lo, hi) in enumerate(box):
        need(lo <= x[j] <= hi, "primal bound violation")
        if check_int and cm["integer"][j]:
            need(x[j].denominator == 1, "primal integrality violation")
    for row, bi in zip(cm["A"], cm["b"]):
        lhs = sum(val * x[col] for col, val in row)
        need(lhs <= bi, "primal constraint violation")
    return sum(cj * xj for cj, xj in zip(cm["c"], x))


def box_upper(cm, box):
    return sum(cj * (hi if cj >= 0 else lo) for cj, (lo, hi) in zip(cm["c"], box))


def verify_response(cm, data, node_budget=10000):
    """Independently verify full solver response and proof tree using exact Fraction arithmetic."""
    r = Reader(data)
    ok = r.get("<B")
    need(ok == 0, f"solver error status {ok}")
    status, n, has_inc = r.get("<BIB")
    need(status <= 3 and n == cm["n"] and has_inc <= 1, "bad header")
    expanded, lp_calls, polish_pivots, nodes = r.get("<QQQQ")
    need(expanded <= node_budget and 1 <= nodes <= 2 * node_budget + 1, "budget/node limits")

    claimed_l = r.read_bigrat()
    has_u = r.get("<B")
    need(has_u <= 1, "bad has_u")
    claimed_u = r.read_bigrat() if has_u == 1 else None

    if has_inc == 1:
        x = [r.read_bigrat() for _ in range(n)]
        L = verify_primal(cm, x, cm["bounds"], check_int=True)
        need(L == claimed_l, "primal objective mismatch")
    else:
        need(claimed_l == 0, "nonzero lower without incumbent")
        x = None
        L = None

    proof_len = r.get("<I")
    proof = Reader(r.tail(proof_len))
    need(r.i == len(data), "trailing bytes after proof")

    m_rows = cm["m"]
    max_rows = m_rows + 2 * n
    A = cm["A"]
    b = cm["b"]
    c = cm["c"]
    integer = cm["integer"]

    all_obj_int = all(cj == 0 or is_int for cj, is_int in zip(c, integer))

    count = 0
    exp_count = 0
    frontiers = []

    def check_sparse_dual(box, farkas):
        nnz = proof.get("<I")
        need(nnz <= max_rows, "dual nnz cap")
        z = [F(0)] * n
        dual_obj = F(0)
        prev = -1
        for _ in range(nnz):
            rid = proof.get("<I")
            need(0 <= rid < max_rows and rid > prev, "duplicate/unsorted/bad dual row id")
            prev = rid
            yval = proof.read_bigrat()
            need(yval > 0, "non-positive dual multiplier in sparse support")
            if rid < m_rows:
                for col, val in A[rid]:
                    z[col] += yval * val
                if b[rid] != 0:
                    dual_obj += yval * b[rid]
            elif rid < m_rows + n:
                j = rid - m_rows
                z[j] += yval
                dual_obj += yval * box[j][1]
            else:
                j = rid - (m_rows + n)
                z[j] -= yval
                dual_obj -= yval * box[j][0]
        if farkas:
            need(all(zj == 0 for zj in z), "Farkas stationarity failed")
            need(dual_obj < 0, "Farkas objective not strictly negative")
        else:
            need(all(zj == cj for zj, cj in zip(z, c)), "dual stationarity failed")
            need(L is not None, "dual leaf without incumbent")
            eff_ub = F(dual_obj.numerator // dual_obj.denominator) if (all_obj_int and L.denominator == 1) else dual_obj
            need(eff_ub <= L, "dual upper bound does not dominate incumbent")

    def walk(box):
        nonlocal count, exp_count
        count += 1
        need(count <= nodes, "extra tree nodes beyond header")
        tag = proof.get("<B")
        if tag == 0:
            exp_count += 1
            check_sparse_dual(box, farkas=True)
        elif tag == 1:
            exp_count += 1
            check_sparse_dual(box, farkas=False)
        elif tag == 2:
            exp_count += 1
            var = proof.get("<I")
            k = proof.get("<q")
            need(var < n and integer[var], "non-integer split variable")
            lo, hi = box[var]
            need(lo <= k < hi, "improper integer split")
            left = box[:]
            right = box[:]
            left[var] = (lo, F(k))
            right[var] = (F(k + 1), hi)
            walk(left)
            walk(right)
        elif tag in (3, 4):
            if tag == 4:
                exp_count += 1
            frontiers.append(box_upper(cm, box))
        else:
            need(False, f"unknown proof tag {tag}")

    walk(list(cm["bounds"]))
    need(proof.i == len(proof.b), "trailing bytes inside proof tree")
    need(count == nodes and exp_count == expanded, "node/expanded count mismatch")

    U = max([L] + frontiers) if L is not None else (max(frontiers) if frontiers else None)
    open_gap = bool(frontiers) and (L is None or U > L)
    expected_status = (1 if L is not None else 0) if open_gap else (2 if L is not None else 3)
    need(status == expected_status, f"forged status: got {status}, expected {expected_status}")
    need(claimed_u == U, f"forged upper bound: got {claimed_u}, expected {U}")

    status_name = ["unknown", "feasible_unproven", "optimal_certified", "infeasible_certified"][status]
    gap = (U - L) if (L is not None and U is not None) else None
    rel_gap = (gap / max(F(1), abs(L))) if gap is not None else None
    raw_scale = cm["raw_objective_scale"]
    return {
        "status": status_name,
        "x": x,
        "lower": (L / raw_scale) if L is not None else None,
        "upper": (U / raw_scale) if U is not None else None,
        "lower_scaled": L,
        "upper_scaled": U,
        "gap": (gap / raw_scale) if gap is not None else None,
        "relative_gap": rel_gap,
        "expanded": expanded,
        "lp_calls": lp_calls,
        "polish_pivots": polish_pivots,
        "nodes": nodes,
        "proof_bytes": proof_len,
    }
