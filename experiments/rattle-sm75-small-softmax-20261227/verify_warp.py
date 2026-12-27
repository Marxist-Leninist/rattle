#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check small-row lane ownership and masked butterfly coverage with Z3.

Run with python3 verify_warp.py. Requires z3-solver. All masks and extents
are symbolic. The theorem is about the schedule below. It assumes each
participating lane executes the same synchronized shuffles, and treats the
reduction as a tree of disjoint input sets, without modelling arithmetic.
"""
import json
import z3 as z

FULL = (16, 8, 4, 2, 1)
FINAL = (4, 2, 1)
U32 = 1 << 32


def butterfly(seeds, deltas):
    """Return the multiset support and an explicit duplicated-input witness."""
    stage = list(seeds)
    overlap = []
    for delta in deltas:
        pairs = [(value, stage[lane ^ delta]) for lane, value in enumerate(stage)]
        overlap.extend((x & y) != 0 for x, y in pairs)
        stage = [x | y for x, y in pairs]
    return stage, z.Or(*overlap)


def small_tree(width, extent, valid, row_live, deltas=FULL, stride=32):
    # The 64-bit visibility bitset can be arbitrary, including all zeroes.
    # A 64-bit SMT shift by 64 yields zero. This is a specification only.
    allowed = z.If(row_live, valid & ((z.BitVecVal(1, 64) << extent) - 1), 0)
    seeds = []
    for lane in range(32):
        parts = []
        for col in (lane, lane + stride):
            bit = z.BitVecVal(1 << col, 64)
            selected = z.And(row_live, z.ULT(col, width), z.ULT(col, extent))
            parts.append(z.If(selected, bit & valid, 0))
        seeds.append(parts[0] | parts[1])
    outputs, overlap = butterfly(seeds, deltas)
    return z.Or(overlap, *[output != allowed for output in outputs])


def verify():
    checks, controls = [], {}

    def check(name, constraints, error, *, logic="QF_BV", mutant=False):
        solver = z.SolverFor(logic)
        solver.set(timeout=15000)
        solver.add(*constraints, error)
        answer = solver.check()
        expected = z.sat if mutant else z.unsat
        if answer != expected:
            detail = solver.model() if answer == z.sat else solver.reason_unknown()
            raise RuntimeError(f"{name} expected {expected}, got {answer} {detail}")
        if mutant:
            model = solver.model()
            controls[name] = {key.name(): str(model[key]) for key in model.decls()}
        else:
            checks.append(dict(property=name, logic=logic, violation="unsat"))

    b, n, block, tid, slot, extent = z.BitVecs("B N block tid slot extent", 32)
    grid = z.LShR(b - 1, 3) + 1
    warp, lane = z.LShR(tid, 5), tid & 31
    row, col = (block << 3) + warp, lane + (slot << 5)
    launch = [b != 0, n != 0, z.ULE(n, 64), z.ULT(block, grid),
              z.ULT(tid, 256), z.ULT(slot, 2)]
    live = z.ULT(row, b)
    physical = z.And(live, z.ULT(col, n))
    widen = lambda x: z.ZeroExt(32, x)
    # Round trips in both directions establish uniqueness, even for partial CTAs.
    check("grid_ceil_and_no_row_wrap", launch,
          z.Or(widen(grid) != z.LShR(widen(b) + 7, 3),
               widen(row) != 8*widen(block) + widen(warp)))
    check("physical_owner_inverse", launch + [physical],
          z.Or(z.LShR(row, 3) != block, ((row & 7) << 5) + (col & 31) != tid,
               z.LShR(col, 5) != slot))
    r, c = z.BitVecs("row column", 32)
    owner_block, owner_tid, owner_slot = z.LShR(r, 3), (r & 7)*32 + (c & 31), z.LShR(c, 5)
    elem = [z.ULT(r, b), z.ULT(c, n), z.ULE(n, 64)]
    check("every_valid_element_has_a_launched_owner", elem,
          z.Or(z.UGE(owner_block, grid), z.UGE(owner_tid, 256), z.UGE(owner_slot, 2),
               owner_block*8 + z.LShR(owner_tid, 5) != r,
               (owner_tid & 31) + 32*owner_slot != c))
    sibling = z.BitVec("sibling_tid", 32)
    check("whole_warp_tail_exit", launch + [z.ULT(sibling, 256), z.LShR(sibling, 5) == warp],
          live != z.ULT(8*block + z.LShR(sibling, 5), b))
    for d in FULL:
        peer = tid ^ d
        check(f"xor_{d}_in_warp_involution", launch,
              z.Or(z.UGE(peer, 256), z.LShR(peer, 5) != warp, peer == tid, peer ^ d != tid))
    # extent = N or min(N, 1 + row % causal) for causal != 0. Quantify
    # over every possible extent including 0, independently of the period.
    shape = launch + [z.ULE(extent, n)]
    read = z.And(live, z.ULT(col, extent))
    check("masked_read_subset_of_physical_stores", shape, z.And(read, z.Not(physical)))
    partial = shape + [b == 9, n == 33, extent == 17]
    check("unguarded_tail_store", partial, z.And(z.Not(live), z.ULT(col, n)), mutant=True)
    check("column_le_instead_of_lt", partial,
          z.And(live, z.ULE(col, n), z.Not(physical)), mutant=True)
    check("skip_masked_output_store", partial, z.And(physical, z.Not(read)), mutant=True)
    check("narrow_host_grid_addition_wraps", [b != 0], grid != z.LShR(b + 7, 3), mutant=True)

    # Exact split address in make_kernels.py. Slot 1 reuses the first
    # address with an additional 128 bytes. idx is row*N + lane. The
    # range lemma below bounds idx+32*slot whenever the element is live.
    idx = z.BitVec("idx", 32)
    split = [z.ULT(slot, 2), z.ULT(widen(idx) + 32*widen(slot), U32)]
    check("split_address_is_contiguous", split,
          4*widen(idx) + 128*widen(slot) != 4*widen(idx + 32*slot))
    check("wrong_second_offset", split,
          4*widen(idx) + 124*widen(slot) != 4*widen(idx + 32*slot), mutant=True)

    # rem.u32 postcondition q < divisor suffices. Quantifying over all
    # q in this range also covers every possible row residue.
    causal, q = z.BitVecs("causal q", 32)
    divisor = z.If(causal == 0, z.BitVecVal(1, 32), causal)
    residues = [z.ULT(q, divisor), z.UGT(n, 0), z.ULE(n, 64)]
    effective = z.If(causal == 0, n, z.If(z.ULT(n, q+1), n, q+1))
    check("causal_period_nonzero_and_residue_plus_one_no_wrap", residues,
          z.Or(divisor == 0, q+1 == 0, effective == 0, z.UGT(effective, n)))
    expected_read = z.And(z.ULT(c, n), z.Or(causal == 0, z.ULE(c, q)))
    check("causal_visible_prefix", residues, z.ULT(c, effective) != expected_read)
    check("causal_off_by_one", residues + [causal != 0, n == 33],
          z.And(z.ULT(c, n), z.ULT(c, q)) != expected_read, mutant=True)
    check("fixed_32_second_slot_never_live", launch + [n == 32, physical], slot != 0)
    check("fixed_32_full_first_slot", launch + [n == 32, live, slot == 0], z.Not(physical))

    # Separate integer range and bitvector truncation lemmas for mul.lo.u32,
    # add.u32, mul.wide.u32. Byte offsets exclude the base pointer.
    B, N, R, C, R2, C2 = z.Ints("B N R C R2 C2")
    bounds = [B > 0, B < U32, N >= 1, N <= 64, R >= 0, R < B, C >= 0, C < N]
    i = R*N + C
    check("row_major_uint32_index_and_34bit_byte_range", bounds + [B*N <= U32],
          z.Or(i < 0, i >= B*N, 4*i + 3 >= 4*U32), logic="QF_NIA")
    check("row_major_index_is_injective", bounds + [R2 >= 0, R2 < B, C2 >= 0, C2 < N],
          z.And(i == R2*N + C2, z.Or(R != R2, C != C2)), logic="QF_NIA")
    check("missing_element_count_limit", bounds, i >= U32, logic="QF_NIA", mutant=True)
    check("mul_lo_add_compose_mod_32", elem, r*n+c != z.Extract(31, 0, widen(r)*widen(n)+widen(c)))
    check("wide_byte_multiply_is_shift", [], widen(c)*4 != z.Concat(z.BitVecVal(0, 30), c, z.BitVecVal(0, 2)))

    width, active = z.BitVecs("width active_extent", 64)
    visible = z.BitVec("visible", 64)
    row_live = z.Bool("row_live")
    ranges = [z.ULE(active, width), z.ULE(width, 64), width != 0]
    check("each_lane_receives_each_visible_column_exactly_once", ranges,
          small_tree(width, active, visible, row_live))
    check("missing_xor_16", ranges, small_tree(width, active, visible, row_live, FULL[1:]), mutant=True)
    check("duplicate_xor_1", ranges, small_tree(width, active, visible, row_live, FULL + (1,)), mutant=True)
    check("stride_31", ranges, small_tree(width, active, visible, row_live, stride=31), mutant=True)
    # v1's second-level reduction has eight real warp summaries in lanes 0..7.
    # The remaining lanes are initialized to the empty support.
    summary = z.BitVec("warp_summaries", 8)
    seeds = [summary & (1 << lane) for lane in range(32)]
    outputs, overlap = butterfly(seeds, FINAL)
    check("eight_summaries_only_in_first_eight_lanes", [],
          z.Or(overlap, *[out != (summary if lane < 8 else 0) for lane, out in enumerate(outputs)]))
    return {"solver": z.get_version_string(), "proved": checks, "counterexamples": controls}


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2, sort_keys=True))
