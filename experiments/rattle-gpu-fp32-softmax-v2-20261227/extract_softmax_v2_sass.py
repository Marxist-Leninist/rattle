#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Assemble, disassemble, and smoke-verify all 12 Rattle GPU FP32 Softmax v2
Multi-Regime sm_75 SASS kernels (6 Forward + 6 Backward) on physical GTX 1650,
and emit zero-text ELF scaffolds + exact 128-bit SASS slot tables for Pure-Rattle emission.

Regime table (formally proved in GpuFp32SoftmaxV2Theory.antt & rattle_gpu_fp32_softmax_v2.rt):
  Regime 0 (subwarp8_v4):      N <= 32,   N%4==0, 16B aligned -> 128 thr, 16 rows/CTA, 8 lanes/row, 0 barriers
  Regime 1 (subwarp16_v4_128): N <= 128,  N%4==0, 16B aligned -> 128 thr,  8 rows/CTA, 16 lanes/row, 0 barriers
  Regime 2 (warp32_v4_256):    N <= 256,  N%4==0, 16B aligned -> 128 thr,  4 rows/CTA, 32 lanes/row, 0 barriers
  Regime 3 (warp32_v4_512):    N <= 512,  N%4==0, 16B aligned -> 128 thr,  4 rows/CTA, 32 lanes/row, 0 barriers
  Regime 4 (blk256_v4_4096):   N <= 4096, N%4==0, 16B aligned -> 256 thr,  1 row/CTA, 4 float4/thr, 4/2 BAR.SYNC
  Regime 5 (stream_online_v2): Universal fallback (any N>=1, unaligned, N%4!=0, or N>4096) -> 256 thr, 1 row/CTA
"""
import ctypes as C
import hashlib
import json
import re
import subprocess
from pathlib import Path
import numpy as np
import torch

WORK = Path("/tmp/gpu_fp32_softmax_v2_20261227")
WORK.mkdir(parents=True, exist_ok=True)


def make_fwd_subwarp_v4(lanes_per_row: int, unroll_v4: int, entry: str) -> str:
    """Warp-converged sub-warp/warp register-cached float4 Forward kernel (0 barriers, 0 smem).
    ALL 32 lanes stay active across every shfl.sync.bfly even when B is not a multiple of rows/CTA!"""
    assert lanes_per_row in (8, 16, 32)
    shift_sub = {8: 3, 16: 4, 32: 5}[lanes_per_row]
    mask_lane = lanes_per_row - 1
    rows_per_cta = 128 // lanes_per_row
    shift_cta = {16: 4, 8: 3, 4: 2}[rows_per_cta]
    stride_elem = lanes_per_row * 4
    bfly_steps = {8: [4, 2, 1], 16: [8, 4, 2, 1], 32: [16, 8, 4, 2, 1]}[lanes_per_row]

    lines = [
        ".version 8.0", ".target sm_75", ".address_size 64",
        f".visible .entry {entry}(",
        "    .param .u64 p_x, .param .u64 p_out, .param .u32 p_B, .param .u32 p_N, .param .u32 p_causal",
        ") {",
        "    .reg .u32 %rtid, %sub, %slane, %bid, %row, %B, %N, %causal, %effN, %qpos, %row_off;",
        "    .reg .u64 %x_base, %o_base, %row_bytes, %addr;",
        "    .reg .f32 %m, %mo, %s, %so, %invd, %diff, %y, %ninf, %log2e;",
        "    .reg .pred %p_rok, %p_c, %p_am, %pt, %pcb, %pcc, %pcd;",
    ]
    for k in range(unroll_v4):
        lines.append(f"    .reg .u32 %c{k}; .reg .u64 %bo{k}; .reg .pred %pin{k}, %peff{k};")
        lines.append(f"    .reg .f32 %x{k}a, %x{k}b, %x{k}c, %x{k}d, %e{k}a, %e{k}b, %e{k}c, %e{k}d;")
    lines += [
        "    mov.u32 %rtid, %tid.x;",
        f"    shr.u32 %sub, %rtid, {shift_sub};",
        f"    and.b32 %slane, %rtid, {mask_lane};",
        "    mov.u32 %bid, %ctaid.x;",
        f"    shl.b32 %row, %bid, {shift_cta};",
        "    add.u32 %row, %row, %sub;",
        "    ld.param.u32 %B, [p_B];",
        "    ld.param.u32 %N, [p_N];",
        "    ld.param.u32 %causal, [p_causal];",
        "    ld.param.u64 %x_base, [p_x];",
        "    ld.param.u64 %o_base, [p_out];",
        "    setp.lt.u32 %p_rok, %row, %B;",
    ]
    if lanes_per_row == 32:
        # 1 full warp = 1 row -> %p_rok is strictly warp-uniform, safe to exit early!
        lines.append("    @!%p_rok bra EXIT;")
    lines += [
        "    mov.u32 %effN, %N;",
        "    setp.ne.u32 %p_c, %causal, 0;",
        "    @!%p_c bra CDONE;",
        "    rem.u32 %qpos, %row, %causal; add.u32 %qpos, %qpos, 1; min.u32 %effN, %N, %qpos;",
        "CDONE:",
        "    mov.f32 %ninf, 0fFF800000; mov.f32 %log2e, 0f3FB8AA3B;",
        "    mul.lo.u32 %row_off, %row, %N;",
        "    mul.wide.u32 %row_bytes, %row_off, 4;",
        "    add.u64 %x_base, %x_base, %row_bytes;",
        "    add.u64 %o_base, %o_base, %row_bytes;",
        "    mov.f32 %m, 0fFF800000;",
    ]
    for k in range(unroll_v4):
        off_elem = k * stride_elem
        lines += [
            f"    shl.b32 %c{k}, %slane, 2;",
            f"    add.u32 %c{k}, %c{k}, {off_elem};" if off_elem > 0 else "",
            f"    mul.wide.u32 %bo{k}, %c{k}, 4;",
            f"    setp.lt.u32 %pt, %c{k}, %N;    and.pred %pin{k},  %p_rok, %pt;",
            f"    setp.lt.u32 %pt, %c{k}, %effN; and.pred %peff{k}, %p_rok, %pt;",
            f"    mov.f32 %x{k}a, 0fFF800000; mov.f32 %x{k}b, 0fFF800000; mov.f32 %x{k}c, 0fFF800000; mov.f32 %x{k}d, 0fFF800000;",
            f"    @!%peff{k} bra LD{k}_END;",
            f"    add.u64 %addr, %x_base, %bo{k}; ld.global.v4.f32 {{%x{k}a, %x{k}b, %x{k}c, %x{k}d}}, [%addr];",
            f"    @!%p_c bra LD{k}_MAX;",
            f"    add.u32 %qpos, %c{k}, 1; setp.ge.u32 %pcb, %qpos, %effN; @%pcb mov.f32 %x{k}b, %ninf;",
            f"    add.u32 %qpos, %c{k}, 2; setp.ge.u32 %pcc, %qpos, %effN; @%pcc mov.f32 %x{k}c, %ninf;",
            f"    add.u32 %qpos, %c{k}, 3; setp.ge.u32 %pcd, %qpos, %effN; @%pcd mov.f32 %x{k}d, %ninf;",
            f"LD{k}_MAX:",
            f"    max.f32 %m, %m, %x{k}a; max.f32 %m, %m, %x{k}b; max.f32 %m, %m, %x{k}c; max.f32 %m, %m, %x{k}d;",
            f"LD{k}_END:",
        ]
    for d in bfly_steps:
        lines.append(f"    shfl.sync.bfly.b32 %mo, %m, {d}, 31, 0xffffffff; max.f32 %m, %m, %mo;")
    lines += [
        "    setp.eq.f32 %p_am, %m, %ninf;",
        "    mov.f32 %s, 0f00000000;",
    ]
    for k in range(unroll_v4):
        lines += [
            f"    mov.f32 %e{k}a, 0f00000000; mov.f32 %e{k}b, 0f00000000; mov.f32 %e{k}c, 0f00000000; mov.f32 %e{k}d, 0f00000000;",
            f"    @%p_am bra EX{k}_END;",
            f"    @!%peff{k} bra EX{k}_END;",
            f"    sub.rn.f32 %diff, %x{k}a, %m; mul.rn.f32 %y, %diff, %log2e; ex2.approx.ftz.f32 %e{k}a, %y;",
            f"    sub.rn.f32 %diff, %x{k}b, %m; mul.rn.f32 %y, %diff, %log2e; ex2.approx.ftz.f32 %e{k}b, %y;",
            f"    sub.rn.f32 %diff, %x{k}c, %m; mul.rn.f32 %y, %diff, %log2e; ex2.approx.ftz.f32 %e{k}c, %y;",
            f"    sub.rn.f32 %diff, %x{k}d, %m; mul.rn.f32 %y, %diff, %log2e; ex2.approx.ftz.f32 %e{k}d, %y;",
            f"    add.rn.f32 %s, %s, %e{k}a; add.rn.f32 %s, %s, %e{k}b; add.rn.f32 %s, %s, %e{k}c; add.rn.f32 %s, %s, %e{k}d;",
            f"EX{k}_END:",
        ]
    for d in bfly_steps:
        lines.append(f"    shfl.sync.bfly.b32 %so, %s, {d}, 31, 0xffffffff; add.rn.f32 %s, %s, %so;")
    lines += [
        "    mov.f32 %invd, 0f00000000;",
        "    @!%p_am rcp.approx.ftz.f32 %invd, %s;",
    ]
    for k in range(unroll_v4):
        lines += [
            f"    @!%pin{k} bra ST{k}_END;",
            f"    mul.rn.f32 %e{k}a, %e{k}a, %invd; mul.rn.f32 %e{k}b, %e{k}b, %invd;",
            f"    mul.rn.f32 %e{k}c, %e{k}c, %invd; mul.rn.f32 %e{k}d, %e{k}d, %invd;",
            f"    add.u64 %addr, %o_base, %bo{k}; st.global.v4.f32 [%addr], {{%e{k}a, %e{k}b, %e{k}c, %e{k}d}};",
            f"ST{k}_END:",
        ]
    lines += ["EXIT:", "    ret;", "}"]
    return "\n".join(x for x in lines if x != "")


def make_bwd_subwarp_v4(lanes_per_row: int, unroll_v4: int, entry: str) -> str:
    """Warp-converged sub-warp/warp register-cached float4 Backward VJP (0 barriers, 0 smem)."""
    assert lanes_per_row in (8, 16, 32)
    shift_sub = {8: 3, 16: 4, 32: 5}[lanes_per_row]
    mask_lane = lanes_per_row - 1
    rows_per_cta = 128 // lanes_per_row
    shift_cta = {16: 4, 8: 3, 4: 2}[rows_per_cta]
    stride_elem = lanes_per_row * 4
    bfly_steps = {8: [4, 2, 1], 16: [8, 4, 2, 1], 32: [16, 8, 4, 2, 1]}[lanes_per_row]

    lines = [
        ".version 8.0", ".target sm_75", ".address_size 64",
        f".visible .entry {entry}(",
        "    .param .u64 p_P, .param .u64 p_G, .param .u64 p_dX, .param .u32 p_B, .param .u32 p_N",
        ") {",
        "    .reg .u32 %rtid, %sub, %slane, %bid, %row, %B, %N, %row_off;",
        "    .reg .u64 %p_base, %g_base, %dx_base, %row_bytes, %addr;",
        "    .reg .f32 %dot, %o, %diff;",
        "    .reg .pred %p_rok, %pt, %p_nz;",
    ]
    for k in range(unroll_v4):
        lines.append(f"    .reg .u32 %c{k}; .reg .u64 %bo{k}; .reg .pred %pin{k};")
        lines.append(f"    .reg .f32 %p{k}a, %p{k}b, %p{k}c, %p{k}d, %g{k}a, %g{k}b, %g{k}c, %g{k}d;")
    lines += [
        "    mov.u32 %rtid, %tid.x;",
        f"    shr.u32 %sub, %rtid, {shift_sub};",
        f"    and.b32 %slane, %rtid, {mask_lane};",
        "    mov.u32 %bid, %ctaid.x;",
        f"    shl.b32 %row, %bid, {shift_cta};",
        "    add.u32 %row, %row, %sub;",
        "    ld.param.u32 %B, [p_B]; ld.param.u32 %N, [p_N];",
        "    ld.param.u64 %p_base, [p_P]; ld.param.u64 %g_base, [p_G]; ld.param.u64 %dx_base, [p_dX];",
        "    setp.lt.u32 %p_rok, %row, %B;",
    ]
    if lanes_per_row == 32:
        lines.append("    @!%p_rok bra EXIT;")
    lines += [
        "    mul.lo.u32 %row_off, %row, %N; mul.wide.u32 %row_bytes, %row_off, 4;",
        "    add.u64 %p_base, %p_base, %row_bytes; add.u64 %g_base, %g_base, %row_bytes; add.u64 %dx_base, %dx_base, %row_bytes;",
        "    mov.f32 %dot, 0f00000000;",
    ]
    for k in range(unroll_v4):
        off_elem = k * stride_elem
        lines += [
            f"    shl.b32 %c{k}, %slane, 2;",
            f"    add.u32 %c{k}, %c{k}, {off_elem};" if off_elem > 0 else "",
            f"    mul.wide.u32 %bo{k}, %c{k}, 4;",
            f"    setp.lt.u32 %pt, %c{k}, %N; and.pred %pin{k}, %p_rok, %pt;",
            f"    @!%pin{k} bra LD{k}_END;",
            f"    add.u64 %addr, %p_base, %bo{k}; ld.global.v4.f32 {{%p{k}a, %p{k}b, %p{k}c, %p{k}d}}, [%addr];",
            f"    add.u64 %addr, %g_base, %bo{k}; ld.global.v4.f32 {{%g{k}a, %g{k}b, %g{k}c, %g{k}d}}, [%addr];",
            f"    setp.ne.f32 %p_nz, %p{k}a, 0f00000000; @%p_nz fma.rn.f32 %dot, %p{k}a, %g{k}a, %dot;",
            f"    setp.ne.f32 %p_nz, %p{k}b, 0f00000000; @%p_nz fma.rn.f32 %dot, %p{k}b, %g{k}b, %dot;",
            f"    setp.ne.f32 %p_nz, %p{k}c, 0f00000000; @%p_nz fma.rn.f32 %dot, %p{k}c, %g{k}c, %dot;",
            f"    setp.ne.f32 %p_nz, %p{k}d, 0f00000000; @%p_nz fma.rn.f32 %dot, %p{k}d, %g{k}d, %dot;",
            f"LD{k}_END:",
        ]
    for d in bfly_steps:
        lines.append(f"    shfl.sync.bfly.b32 %o, %dot, {d}, 31, 0xffffffff; add.rn.f32 %dot, %dot, %o;")
    for k in range(unroll_v4):
        lines += [
            f"    @!%pin{k} bra ST{k}_END;",
            f"    setp.ne.f32 %p_nz, %p{k}a, 0f00000000; @%p_nz sub.rn.f32 %diff, %g{k}a, %dot; @%p_nz mul.rn.f32 %p{k}a, %p{k}a, %diff;",
            f"    setp.ne.f32 %p_nz, %p{k}b, 0f00000000; @%p_nz sub.rn.f32 %diff, %g{k}b, %dot; @%p_nz mul.rn.f32 %p{k}b, %p{k}b, %diff;",
            f"    setp.ne.f32 %p_nz, %p{k}c, 0f00000000; @%p_nz sub.rn.f32 %diff, %g{k}c, %dot; @%p_nz mul.rn.f32 %p{k}c, %p{k}c, %diff;",
            f"    setp.ne.f32 %p_nz, %p{k}d, 0f00000000; @%p_nz sub.rn.f32 %diff, %g{k}d, %dot; @%p_nz mul.rn.f32 %p{k}d, %p{k}d, %diff;",
            f"    add.u64 %addr, %dx_base, %bo{k}; st.global.v4.f32 [%addr], {{%p{k}a, %p{k}b, %p{k}c, %p{k}d}};",
            f"ST{k}_END:",
        ]
    lines += ["EXIT:", "    ret;", "}"]
    return "\n".join(x for x in lines if x != "")


def make_fwd_blk256_v4_4096(entry: str) -> str:
    """256-thread CTA, 1 row/CTA, 4 float4/thread = 4096 floats 100% register-cached!"""
    lines = [
        ".version 8.0", ".target sm_75", ".address_size 64",
        f".visible .entry {entry}(",
        "    .param .u64 p_x, .param .u64 p_out, .param .u32 p_B, .param .u32 p_N, .param .u32 p_causal",
        ") {",
        "    .shared .align 4 .f32 smem[8];",
        "    .reg .u32 %rtid, %warp, %lane, %bid, %B, %N, %causal, %effN, %qpos, %row_off, %s_off, %s_base, %s_ptr;",
        "    .reg .u64 %x_base, %o_base, %row_bytes, %addr;",
        "    .reg .f32 %m, %mo, %s, %so, %invd, %diff, %y, %ninf, %log2e;",
        "    .reg .pred %p_oob, %p_c, %p_am, %p_l0, %p_w0, %p_wk, %pcb, %pcc, %pcd;",
    ]
    for k in range(4):
        lines.append(f"    .reg .u32 %c{k}; .reg .u64 %bo{k}; .reg .pred %pin{k}, %peff{k};")
        lines.append(f"    .reg .f32 %x{k}a, %x{k}b, %x{k}c, %x{k}d, %e{k}a, %e{k}b, %e{k}c, %e{k}d;")
    lines += [
        "    mov.u32 %bid, %ctaid.x; ld.param.u32 %B, [p_B]; setp.ge.u32 %p_oob, %bid, %B; @%p_oob bra EXIT;",
        "    mov.u32 %rtid, %tid.x; shr.u32 %warp, %rtid, 5; and.b32 %lane, %rtid, 31;",
        "    ld.param.u32 %N, [p_N]; ld.param.u32 %causal, [p_causal];",
        "    ld.param.u64 %x_base, [p_x]; ld.param.u64 %o_base, [p_out];",
        "    mov.u32 %effN, %N; setp.ne.u32 %p_c, %causal, 0; @!%p_c bra CDONE;",
        "    rem.u32 %qpos, %bid, %causal; add.u32 %qpos, %qpos, 1; min.u32 %effN, %N, %qpos;",
        "CDONE:",
        "    mov.f32 %ninf, 0fFF800000; mov.f32 %log2e, 0f3FB8AA3B;",
        "    mul.lo.u32 %row_off, %bid, %N; mul.wide.u32 %row_bytes, %row_off, 4;",
        "    add.u64 %x_base, %x_base, %row_bytes; add.u64 %o_base, %o_base, %row_bytes;",
        "    mov.f32 %m, 0fFF800000;",
    ]
    for k in range(4):
        off_elem = k * 1024
        lines += [
            f"    shl.b32 %c{k}, %rtid, 2;",
            f"    add.u32 %c{k}, %c{k}, {off_elem};" if off_elem > 0 else "",
            f"    mul.wide.u32 %bo{k}, %c{k}, 4; setp.lt.u32 %pin{k}, %c{k}, %N; setp.lt.u32 %peff{k}, %c{k}, %effN;",
            f"    mov.f32 %x{k}a, 0fFF800000; mov.f32 %x{k}b, 0fFF800000; mov.f32 %x{k}c, 0fFF800000; mov.f32 %x{k}d, 0fFF800000;",
            f"    @!%peff{k} bra LD{k}_END;",
            f"    add.u64 %addr, %x_base, %bo{k}; ld.global.v4.f32 {{%x{k}a, %x{k}b, %x{k}c, %x{k}d}}, [%addr];",
            f"    @!%p_c bra LD{k}_MAX;",
            f"    add.u32 %qpos, %c{k}, 1; setp.ge.u32 %pcb, %qpos, %effN; @%pcb mov.f32 %x{k}b, %ninf;",
            f"    add.u32 %qpos, %c{k}, 2; setp.ge.u32 %pcc, %qpos, %effN; @%pcc mov.f32 %x{k}c, %ninf;",
            f"    add.u32 %qpos, %c{k}, 3; setp.ge.u32 %pcd, %qpos, %effN; @%pcd mov.f32 %x{k}d, %ninf;",
            f"LD{k}_MAX:",
            f"    max.f32 %m, %m, %x{k}a; max.f32 %m, %m, %x{k}b; max.f32 %m, %m, %x{k}c; max.f32 %m, %m, %x{k}d;",
            f"LD{k}_END:",
        ]
    lines += [
        "    shfl.sync.bfly.b32 %mo, %m, 16, 31, 0xffffffff; max.f32 %m, %m, %mo;",
        "    shfl.sync.bfly.b32 %mo, %m, 8,  31, 0xffffffff; max.f32 %m, %m, %mo;",
        "    shfl.sync.bfly.b32 %mo, %m, 4,  31, 0xffffffff; max.f32 %m, %m, %mo;",
        "    shfl.sync.bfly.b32 %mo, %m, 2,  31, 0xffffffff; max.f32 %m, %m, %mo;",
        "    shfl.sync.bfly.b32 %mo, %m, 1,  31, 0xffffffff; max.f32 %m, %m, %mo;",
        "    setp.eq.u32 %p_l0, %lane, 0; @!%p_l0 bra SM1_SKIP;",
        "    shl.b32 %s_off, %warp, 2; mov.u32 %s_base, smem; add.u32 %s_ptr, %s_base, %s_off; st.shared.f32 [%s_ptr], %m;",
        "SM1_SKIP: bar.sync 0;",
        "    setp.eq.u32 %p_w0, %warp, 0; @!%p_w0 bra W0M_SKIP;",
        "    setp.lt.u32 %p_wk, %lane, 8; mov.f32 %m, 0fFF800000; @!%p_wk bra W0M_R;",
        "    shl.b32 %s_off, %lane, 2; mov.u32 %s_base, smem; add.u32 %s_ptr, %s_base, %s_off; ld.shared.f32 %m, [%s_ptr];",
        "W0M_R:",
        "    shfl.sync.bfly.b32 %mo, %m, 4, 31, 0xffffffff; max.f32 %m, %m, %mo;",
        "    shfl.sync.bfly.b32 %mo, %m, 2, 31, 0xffffffff; max.f32 %m, %m, %mo;",
        "    shfl.sync.bfly.b32 %mo, %m, 1, 31, 0xffffffff; max.f32 %m, %m, %mo;",
        "    @%p_l0 st.shared.f32 [smem], %m;",
        "W0M_SKIP: bar.sync 0;",
        "    ld.shared.f32 %m, [smem];",
        "    setp.eq.f32 %p_am, %m, %ninf; @%p_am bra ALL_MASKED;",
        "    mov.f32 %s, 0f00000000;",
    ]
    for k in range(4):
        lines += [
            f"    mov.f32 %e{k}a, 0f00000000; mov.f32 %e{k}b, 0f00000000; mov.f32 %e{k}c, 0f00000000; mov.f32 %e{k}d, 0f00000000;",
            f"    @!%peff{k} bra EX{k}_END;",
            f"    sub.rn.f32 %diff, %x{k}a, %m; mul.rn.f32 %y, %diff, %log2e; ex2.approx.ftz.f32 %e{k}a, %y;",
            f"    sub.rn.f32 %diff, %x{k}b, %m; mul.rn.f32 %y, %diff, %log2e; ex2.approx.ftz.f32 %e{k}b, %y;",
            f"    sub.rn.f32 %diff, %x{k}c, %m; mul.rn.f32 %y, %diff, %log2e; ex2.approx.ftz.f32 %e{k}c, %y;",
            f"    sub.rn.f32 %diff, %x{k}d, %m; mul.rn.f32 %y, %diff, %log2e; ex2.approx.ftz.f32 %e{k}d, %y;",
            f"    add.rn.f32 %s, %s, %e{k}a; add.rn.f32 %s, %s, %e{k}b; add.rn.f32 %s, %s, %e{k}c; add.rn.f32 %s, %s, %e{k}d;",
            f"EX{k}_END:",
        ]
    lines += [
        "    shfl.sync.bfly.b32 %so, %s, 16, 31, 0xffffffff; add.rn.f32 %s, %s, %so;",
        "    shfl.sync.bfly.b32 %so, %s, 8,  31, 0xffffffff; add.rn.f32 %s, %s, %so;",
        "    shfl.sync.bfly.b32 %so, %s, 4,  31, 0xffffffff; add.rn.f32 %s, %s, %so;",
        "    shfl.sync.bfly.b32 %so, %s, 2,  31, 0xffffffff; add.rn.f32 %s, %s, %so;",
        "    shfl.sync.bfly.b32 %so, %s, 1,  31, 0xffffffff; add.rn.f32 %s, %s, %so;",
        "    @!%p_l0 bra SS1_SKIP;",
        "    shl.b32 %s_off, %warp, 2; mov.u32 %s_base, smem; add.u32 %s_ptr, %s_base, %s_off; st.shared.f32 [%s_ptr], %s;",
        "SS1_SKIP: bar.sync 0;",
        "    @!%p_w0 bra W0S_SKIP;",
        "    setp.lt.u32 %p_wk, %lane, 8; mov.f32 %s, 0f00000000; @!%p_wk bra W0S_R;",
        "    shl.b32 %s_off, %lane, 2; mov.u32 %s_base, smem; add.u32 %s_ptr, %s_base, %s_off; ld.shared.f32 %s, [%s_ptr];",
        "W0S_R:",
        "    shfl.sync.bfly.b32 %so, %s, 4, 31, 0xffffffff; add.rn.f32 %s, %s, %so;",
        "    shfl.sync.bfly.b32 %so, %s, 2, 31, 0xffffffff; add.rn.f32 %s, %s, %so;",
        "    shfl.sync.bfly.b32 %so, %s, 1, 31, 0xffffffff; add.rn.f32 %s, %s, %so;",
        "    @%p_l0 rcp.approx.ftz.f32 %invd, %s;",
        "    @%p_l0 st.shared.f32 [smem], %invd;",
        "W0S_SKIP: bar.sync 0;",
        "    ld.shared.f32 %invd, [smem];",
    ]
    for k in range(4):
        lines += [
            f"    @!%pin{k} bra ST{k}_END;",
            f"    mul.rn.f32 %e{k}a, %e{k}a, %invd; mul.rn.f32 %e{k}b, %e{k}b, %invd;",
            f"    mul.rn.f32 %e{k}c, %e{k}c, %invd; mul.rn.f32 %e{k}d, %e{k}d, %invd;",
            f"    add.u64 %addr, %o_base, %bo{k}; st.global.v4.f32 [%addr], {{%e{k}a, %e{k}b, %e{k}c, %e{k}d}};",
            f"ST{k}_END:",
        ]
    lines += ["    bra EXIT;", "ALL_MASKED:", "    mov.f32 %invd, 0f00000000;"]
    for k in range(4):
        lines += [
            f"    @!%pin{k} bra AM{k}_END;",
            f"    add.u64 %addr, %o_base, %bo{k}; st.global.v4.f32 [%addr], {{%invd, %invd, %invd, %invd}};",
            f"AM{k}_END:",
        ]
    lines += ["EXIT:", "    ret;", "}"]
    return "\n".join(x for x in lines if x != "")


def make_bwd_blk256_v4_4096(entry: str) -> str:
    """256-thread CTA, 1 row/CTA, 4 float4/thread = 4096 floats 100% register-cached VJP!"""
    lines = [
        ".version 8.0", ".target sm_75", ".address_size 64",
        f".visible .entry {entry}(",
        "    .param .u64 p_P, .param .u64 p_G, .param .u64 p_dX, .param .u32 p_B, .param .u32 p_N",
        ") {",
        "    .shared .align 4 .f32 smem[8];",
        "    .reg .u32 %rtid, %warp, %lane, %bid, %B, %N, %row_off, %s_off, %s_base, %s_ptr;",
        "    .reg .u64 %p_base, %g_base, %dx_base, %row_bytes, %addr;",
        "    .reg .f32 %dot, %o, %diff;",
        "    .reg .pred %p_oob, %p_nz, %p_l0, %p_w0, %p_wk;",
    ]
    for k in range(4):
        lines.append(f"    .reg .u32 %c{k}; .reg .u64 %bo{k}; .reg .pred %pin{k};")
        lines.append(f"    .reg .f32 %p{k}a, %p{k}b, %p{k}c, %p{k}d, %g{k}a, %g{k}b, %g{k}c, %g{k}d;")
    lines += [
        "    mov.u32 %bid, %ctaid.x; ld.param.u32 %B, [p_B]; setp.ge.u32 %p_oob, %bid, %B; @%p_oob bra EXIT;",
        "    mov.u32 %rtid, %tid.x; shr.u32 %warp, %rtid, 5; and.b32 %lane, %rtid, 31;",
        "    ld.param.u32 %N, [p_N];",
        "    ld.param.u64 %p_base, [p_P]; ld.param.u64 %g_base, [p_G]; ld.param.u64 %dx_base, [p_dX];",
        "    mul.lo.u32 %row_off, %bid, %N; mul.wide.u32 %row_bytes, %row_off, 4;",
        "    add.u64 %p_base, %p_base, %row_bytes; add.u64 %g_base, %g_base, %row_bytes; add.u64 %dx_base, %dx_base, %row_bytes;",
        "    mov.f32 %dot, 0f00000000;",
    ]
    for k in range(4):
        off_elem = k * 1024
        lines += [
            f"    shl.b32 %c{k}, %rtid, 2;",
            f"    add.u32 %c{k}, %c{k}, {off_elem};" if off_elem > 0 else "",
            f"    mul.wide.u32 %bo{k}, %c{k}, 4; setp.lt.u32 %pin{k}, %c{k}, %N;",
            f"    @!%pin{k} bra LD{k}_END;",
            f"    add.u64 %addr, %p_base, %bo{k}; ld.global.v4.f32 {{%p{k}a, %p{k}b, %p{k}c, %p{k}d}}, [%addr];",
            f"    add.u64 %addr, %g_base, %bo{k}; ld.global.v4.f32 {{%g{k}a, %g{k}b, %g{k}c, %g{k}d}}, [%addr];",
            f"    setp.ne.f32 %p_nz, %p{k}a, 0f00000000; @%p_nz fma.rn.f32 %dot, %p{k}a, %g{k}a, %dot;",
            f"    setp.ne.f32 %p_nz, %p{k}b, 0f00000000; @%p_nz fma.rn.f32 %dot, %p{k}b, %g{k}b, %dot;",
            f"    setp.ne.f32 %p_nz, %p{k}c, 0f00000000; @%p_nz fma.rn.f32 %dot, %p{k}c, %g{k}c, %dot;",
            f"    setp.ne.f32 %p_nz, %p{k}d, 0f00000000; @%p_nz fma.rn.f32 %dot, %p{k}d, %g{k}d, %dot;",
            f"LD{k}_END:",
        ]
    lines += [
        "    shfl.sync.bfly.b32 %o, %dot, 16, 31, 0xffffffff; add.rn.f32 %dot, %dot, %o;",
        "    shfl.sync.bfly.b32 %o, %dot, 8,  31, 0xffffffff; add.rn.f32 %dot, %dot, %o;",
        "    shfl.sync.bfly.b32 %o, %dot, 4,  31, 0xffffffff; add.rn.f32 %dot, %dot, %o;",
        "    shfl.sync.bfly.b32 %o, %dot, 2,  31, 0xffffffff; add.rn.f32 %dot, %dot, %o;",
        "    shfl.sync.bfly.b32 %o, %dot, 1,  31, 0xffffffff; add.rn.f32 %dot, %dot, %o;",
        "    setp.eq.u32 %p_l0, %lane, 0; @!%p_l0 bra S1_SKIP;",
        "    shl.b32 %s_off, %warp, 2; mov.u32 %s_base, smem; add.u32 %s_ptr, %s_base, %s_off; st.shared.f32 [%s_ptr], %dot;",
        "S1_SKIP: bar.sync 0;",
        "    setp.eq.u32 %p_w0, %warp, 0; @!%p_w0 bra W0_SKIP;",
        "    setp.lt.u32 %p_wk, %lane, 8; mov.f32 %dot, 0f00000000; @!%p_wk bra W0_R;",
        "    shl.b32 %s_off, %lane, 2; mov.u32 %s_base, smem; add.u32 %s_ptr, %s_base, %s_off; ld.shared.f32 %dot, [%s_ptr];",
        "W0_R:",
        "    shfl.sync.bfly.b32 %o, %dot, 4, 31, 0xffffffff; add.rn.f32 %dot, %dot, %o;",
        "    shfl.sync.bfly.b32 %o, %dot, 2, 31, 0xffffffff; add.rn.f32 %dot, %dot, %o;",
        "    shfl.sync.bfly.b32 %o, %dot, 1, 31, 0xffffffff; add.rn.f32 %dot, %dot, %o;",
        "    @%p_l0 st.shared.f32 [smem], %dot;",
        "W0_SKIP: bar.sync 0;",
        "    ld.shared.f32 %dot, [smem];",
    ]
    for k in range(4):
        lines += [
            f"    @!%pin{k} bra ST{k}_END;",
            f"    setp.ne.f32 %p_nz, %p{k}a, 0f00000000; @%p_nz sub.rn.f32 %diff, %g{k}a, %dot; @%p_nz mul.rn.f32 %p{k}a, %p{k}a, %diff;",
            f"    setp.ne.f32 %p_nz, %p{k}b, 0f00000000; @%p_nz sub.rn.f32 %diff, %g{k}b, %dot; @%p_nz mul.rn.f32 %p{k}b, %p{k}b, %diff;",
            f"    setp.ne.f32 %p_nz, %p{k}c, 0f00000000; @%p_nz sub.rn.f32 %diff, %g{k}c, %dot; @%p_nz mul.rn.f32 %p{k}c, %p{k}c, %diff;",
            f"    setp.ne.f32 %p_nz, %p{k}d, 0f00000000; @%p_nz sub.rn.f32 %diff, %g{k}d, %dot; @%p_nz mul.rn.f32 %p{k}d, %p{k}d, %diff;",
            f"    add.u64 %addr, %dx_base, %bo{k}; st.global.v4.f32 [%addr], {{%p{k}a, %p{k}b, %p{k}c, %p{k}d}};",
            f"ST{k}_END:",
        ]
    lines += ["EXIT:", "    ret;", "}"]
    return "\n".join(x for x in lines if x != "")


PTX_FWD_STREAM_ONLINE_V2 = r"""
.version 8.0
.target sm_75
.address_size 64
.visible .entry rattle_sm75_fwd_stream_online_v2(
    .param .u64 p_x, .param .u64 p_out, .param .u32 p_B, .param .u32 p_N, .param .u32 p_causal
) {
    .shared .align 4 .f32 smem_m[8];
    .shared .align 4 .f32 smem_d[8];
    .reg .u32 %rtid, %bid, %B, %N, %causal, %effN, %qpos, %c, %warp, %lane, %row_off, %idx, %s_off, %s_base, %s_ptr;
    .reg .u64 %x_base, %o_base, %byte_off, %addr;
    .reg .f32 %mt, %dt, %x, %x0, %mo, %do, %diff, %y, %sc, %mrow, %invd, %prob, %log2e, %ninf;
    .reg .pred %p_oob, %p_vis, %p_c, %p_gt, %p_mvis, %p_l0, %p_w0, %p_w8, %p_has0, %p_am;

    mov.u32 %bid, %ctaid.x; ld.param.u32 %B, [p_B]; setp.ge.u32 %p_oob, %bid, %B; @%p_oob bra EXIT;
    mov.u32 %rtid, %tid.x; ld.param.u32 %N, [p_N]; ld.param.u32 %causal, [p_causal];
    ld.param.u64 %x_base, [p_x]; ld.param.u64 %o_base, [p_out];

    mov.u32 %effN, %N; setp.ne.u32 %p_c, %causal, 0; @!%p_c bra CDONE;
    rem.u32 %qpos, %bid, %causal; add.u32 %qpos, %qpos, 1; min.u32 %effN, %N, %qpos;
CDONE:
    mul.lo.u32 %row_off, %bid, %N;
    mov.f32 %ninf, 0fFF800000; mov.f32 %log2e, 0f3FB8AA3B;
    mov.f32 %mt, 0fFF800000; mov.f32 %dt, 0f00000000; mov.f32 %x0, 0fFF800000;

    mov.u32 %c, %rtid; setp.lt.u32 %p_has0, %rtid, %effN; @!%p_has0 bra L1_END;
    add.u32 %idx, %row_off, %c; mul.wide.u32 %byte_off, %idx, 4; add.u64 %addr, %x_base, %byte_off;
    ld.global.f32 %x0, [%addr];
    setp.ne.f32 %p_vis, %x0, %ninf;
    @%p_vis mov.f32 %mt, %x0;
    @%p_vis mov.f32 %dt, 0f3F800000;

    add.u32 %c, %c, 256;
L1:
    setp.ge.u32 %p_oob, %c, %effN; @%p_oob bra L1_END;
    add.u32 %idx, %row_off, %c; mul.wide.u32 %byte_off, %idx, 4; add.u64 %addr, %x_base, %byte_off;
    ld.global.f32 %x, [%addr];
    setp.ne.f32 %p_vis, %x, %ninf; @!%p_vis bra L1_CONT;
    setp.gt.f32 %p_gt, %x, %mt;
    @%p_gt bra L1_NEWMAX;
    sub.rn.f32 %diff, %x, %mt; mul.rn.f32 %y, %diff, %log2e; ex2.approx.ftz.f32 %sc, %y;
    add.rn.f32 %dt, %dt, %sc;
    bra L1_CONT;
L1_NEWMAX:
    setp.ne.f32 %p_mvis, %mt, %ninf;
    mov.f32 %sc, 0f00000000;
    @%p_mvis sub.rn.f32 %diff, %mt, %x;
    @%p_mvis mul.rn.f32 %y, %diff, %log2e;
    @%p_mvis ex2.approx.ftz.f32 %sc, %y;
    fma.rn.f32 %dt, %dt, %sc, 0f3F800000;
    mov.f32 %mt, %x;
L1_CONT:
    add.u32 %c, %c, 256; bra L1;
L1_END:
    mov.f32 %mrow, %mt;
    shfl.sync.bfly.b32 %mo, %mrow, 16, 31, 0xffffffff; max.f32 %mrow, %mrow, %mo;
    shfl.sync.bfly.b32 %mo, %mrow, 8,  31, 0xffffffff; max.f32 %mrow, %mrow, %mo;
    shfl.sync.bfly.b32 %mo, %mrow, 4,  31, 0xffffffff; max.f32 %mrow, %mrow, %mo;
    shfl.sync.bfly.b32 %mo, %mrow, 2,  31, 0xffffffff; max.f32 %mrow, %mrow, %mo;
    shfl.sync.bfly.b32 %mo, %mrow, 1,  31, 0xffffffff; max.f32 %mrow, %mrow, %mo;

    shr.u32 %warp, %rtid, 5; and.b32 %lane, %rtid, 31; setp.eq.u32 %p_l0, %lane, 0;
    @!%p_l0 bra SM1;
    shl.b32 %s_off, %warp, 2; mov.u32 %s_base, smem_m; add.u32 %s_ptr, %s_base, %s_off; st.shared.f32 [%s_ptr], %mrow;
SM1: bar.sync 0;
    setp.eq.u32 %p_w0, %warp, 0; @!%p_w0 bra W0M_END;
    setp.lt.u32 %p_w8, %lane, 8; mov.f32 %mo, 0fFF800000; @!%p_w8 bra W0M_R;
    shl.b32 %s_off, %lane, 2; mov.u32 %s_base, smem_m; add.u32 %s_ptr, %s_base, %s_off; ld.shared.f32 %mo, [%s_ptr];
W0M_R:
    shfl.sync.bfly.b32 %sc, %mo, 4, 31, 0xffffffff; max.f32 %mo, %mo, %sc;
    shfl.sync.bfly.b32 %sc, %mo, 2, 31, 0xffffffff; max.f32 %mo, %mo, %sc;
    shfl.sync.bfly.b32 %sc, %mo, 1, 31, 0xffffffff; max.f32 %mo, %mo, %sc;
    @%p_l0 st.shared.f32 [smem_m], %mo;
W0M_END: bar.sync 0;
    ld.shared.f32 %mrow, [smem_m];

    setp.eq.f32 %p_am, %mrow, %ninf;
    @%p_am bra ALL_MASKED;

    setp.ne.f32 %p_mvis, %mt, %ninf;
    mov.f32 %sc, 0f00000000;
    @%p_mvis sub.rn.f32 %diff, %mt, %mrow;
    @%p_mvis mul.rn.f32 %y, %diff, %log2e;
    @%p_mvis ex2.approx.ftz.f32 %sc, %y;
    mul.rn.f32 %dt, %dt, %sc;

    shfl.sync.bfly.b32 %do, %dt, 16, 31, 0xffffffff; add.rn.f32 %dt, %dt, %do;
    shfl.sync.bfly.b32 %do, %dt, 8,  31, 0xffffffff; add.rn.f32 %dt, %dt, %do;
    shfl.sync.bfly.b32 %do, %dt, 4,  31, 0xffffffff; add.rn.f32 %dt, %dt, %do;
    shfl.sync.bfly.b32 %do, %dt, 2,  31, 0xffffffff; add.rn.f32 %dt, %dt, %do;
    shfl.sync.bfly.b32 %do, %dt, 1,  31, 0xffffffff; add.rn.f32 %dt, %dt, %do;
    @!%p_l0 bra SD1;
    shl.b32 %s_off, %warp, 2; mov.u32 %s_base, smem_d; add.u32 %s_ptr, %s_base, %s_off; st.shared.f32 [%s_ptr], %dt;
SD1: bar.sync 0;
    @!%p_w0 bra W0D_END;
    setp.lt.u32 %p_w8, %lane, 8; mov.f32 %do, 0f00000000; @!%p_w8 bra W0D_R;
    shl.b32 %s_off, %lane, 2; mov.u32 %s_base, smem_d; add.u32 %s_ptr, %s_base, %s_off; ld.shared.f32 %do, [%s_ptr];
W0D_R:
    shfl.sync.bfly.b32 %sc, %do, 4, 31, 0xffffffff; add.rn.f32 %do, %do, %sc;
    shfl.sync.bfly.b32 %sc, %do, 2, 31, 0xffffffff; add.rn.f32 %do, %do, %sc;
    shfl.sync.bfly.b32 %sc, %do, 1, 31, 0xffffffff; add.rn.f32 %do, %do, %sc;
    @%p_l0 rcp.approx.ftz.f32 %invd, %do;
    @%p_l0 st.shared.f32 [smem_d], %invd;
W0D_END: bar.sync 0;
    ld.shared.f32 %invd, [smem_d];

    mov.u32 %c, %rtid; setp.ge.u32 %p_oob, %c, %N; @%p_oob bra EXIT;
    mov.f32 %prob, 0f00000000;
    @!%p_has0 bra ST0;
    sub.rn.f32 %diff, %x0, %mrow; mul.rn.f32 %y, %diff, %log2e; ex2.approx.ftz.f32 %sc, %y;
    mul.rn.f32 %prob, %sc, %invd;
ST0:
    add.u32 %idx, %row_off, %c; mul.wide.u32 %byte_off, %idx, 4; add.u64 %addr, %o_base, %byte_off;
    st.global.f32 [%addr], %prob;

    add.u32 %c, %c, 256;
L2:
    setp.ge.u32 %p_oob, %c, %N; @%p_oob bra EXIT;
    add.u32 %idx, %row_off, %c; mul.wide.u32 %byte_off, %idx, 4;
    mov.f32 %prob, 0f00000000;
    setp.lt.u32 %p_vis, %c, %effN; @!%p_vis bra L2_ST;
    add.u64 %addr, %x_base, %byte_off; ld.global.f32 %x, [%addr];
    sub.rn.f32 %diff, %x, %mrow; mul.rn.f32 %y, %diff, %log2e; ex2.approx.ftz.f32 %sc, %y;
    mul.rn.f32 %prob, %sc, %invd;
L2_ST:
    add.u64 %addr, %o_base, %byte_off; st.global.f32 [%addr], %prob;
    add.u32 %c, %c, 256; bra L2;

ALL_MASKED:
    mov.u32 %c, %rtid; mov.f32 %prob, 0f00000000;
AM_L:
    setp.ge.u32 %p_oob, %c, %N; @%p_oob bra EXIT;
    add.u32 %idx, %row_off, %c; mul.wide.u32 %byte_off, %idx, 4; add.u64 %addr, %o_base, %byte_off;
    st.global.f32 [%addr], %prob;
    add.u32 %c, %c, 256; bra AM_L;

EXIT:
    ret;
}
"""

PTX_BWD_STREAM_V2 = r"""
.version 8.0
.target sm_75
.address_size 64
.visible .entry rattle_sm75_bwd_stream_v2(
    .param .u64 p_P, .param .u64 p_G, .param .u64 p_dX, .param .u32 p_B, .param .u32 p_N
) {
    .shared .align 4 .f32 smem_dot[8];
    .reg .u32 %rtid, %bid, %B, %N, %c, %warp, %lane, %row_off, %idx, %s_off, %s_base, %s_ptr;
    .reg .u64 %p_base, %g_base, %dx_base, %byte_off, %addr;
    .reg .f32 %dot, %o, %p0, %g0, %pv, %gv, %drow, %diff, %dxv;
    .reg .pred %p_oob, %p_has0, %p_nz, %p_l0, %p_w0, %p_w8;

    mov.u32 %bid, %ctaid.x; ld.param.u32 %B, [p_B]; setp.ge.u32 %p_oob, %bid, %B; @%p_oob bra EXIT;
    mov.u32 %rtid, %tid.x; ld.param.u32 %N, [p_N];
    ld.param.u64 %p_base, [p_P]; ld.param.u64 %g_base, [p_G]; ld.param.u64 %dx_base, [p_dX];

    mul.lo.u32 %row_off, %bid, %N;
    mov.f32 %dot, 0f00000000; mov.f32 %p0, 0f00000000; mov.f32 %g0, 0f00000000;
    mov.u32 %c, %rtid; setp.lt.u32 %p_has0, %rtid, %N; @!%p_has0 bra L1_END;

    add.u32 %idx, %row_off, %c; mul.wide.u32 %byte_off, %idx, 4;
    add.u64 %addr, %p_base, %byte_off; ld.global.f32 %p0, [%addr];
    add.u64 %addr, %g_base, %byte_off; ld.global.f32 %g0, [%addr];
    setp.ne.f32 %p_nz, %p0, 0f00000000; @%p_nz fma.rn.f32 %dot, %p0, %g0, %dot;

    add.u32 %c, %c, 256;
L1:
    setp.ge.u32 %p_oob, %c, %N; @%p_oob bra L1_END;
    add.u32 %idx, %row_off, %c; mul.wide.u32 %byte_off, %idx, 4;
    add.u64 %addr, %p_base, %byte_off; ld.global.f32 %pv, [%addr];
    add.u64 %addr, %g_base, %byte_off; ld.global.f32 %gv, [%addr];
    setp.ne.f32 %p_nz, %pv, 0f00000000; @%p_nz fma.rn.f32 %dot, %pv, %gv, %dot;
    add.u32 %c, %c, 256; bra L1;
L1_END:
    shfl.sync.bfly.b32 %o, %dot, 16, 31, 0xffffffff; add.rn.f32 %dot, %dot, %o;
    shfl.sync.bfly.b32 %o, %dot, 8,  31, 0xffffffff; add.rn.f32 %dot, %dot, %o;
    shfl.sync.bfly.b32 %o, %dot, 4,  31, 0xffffffff; add.rn.f32 %dot, %dot, %o;
    shfl.sync.bfly.b32 %o, %dot, 2,  31, 0xffffffff; add.rn.f32 %dot, %dot, %o;
    shfl.sync.bfly.b32 %o, %dot, 1,  31, 0xffffffff; add.rn.f32 %dot, %dot, %o;

    shr.u32 %warp, %rtid, 5; and.b32 %lane, %rtid, 31; setp.eq.u32 %p_l0, %lane, 0;
    @!%p_l0 bra SKIP_WS;
    shl.b32 %s_off, %warp, 2; mov.u32 %s_base, smem_dot; add.u32 %s_ptr, %s_base, %s_off; st.shared.f32 [%s_ptr], %dot;
SKIP_WS: bar.sync 0;
    setp.eq.u32 %p_w0, %warp, 0; @!%p_w0 bra SKIP_W0;
    setp.lt.u32 %p_w8, %lane, 8; mov.f32 %dot, 0f00000000; @!%p_w8 bra W0_SUM;
    shl.b32 %s_off, %lane, 2; mov.u32 %s_base, smem_dot; add.u32 %s_ptr, %s_base, %s_off; ld.shared.f32 %dot, [%s_ptr];
W0_SUM:
    shfl.sync.bfly.b32 %o, %dot, 4, 31, 0xffffffff; add.rn.f32 %dot, %dot, %o;
    shfl.sync.bfly.b32 %o, %dot, 2, 31, 0xffffffff; add.rn.f32 %dot, %dot, %o;
    shfl.sync.bfly.b32 %o, %dot, 1, 31, 0xffffffff; add.rn.f32 %dot, %dot, %o;
    @%p_l0 st.shared.f32 [smem_dot], %dot;
SKIP_W0: bar.sync 0;
    ld.shared.f32 %drow, [smem_dot];

    @!%p_has0 bra EXIT;
    mov.f32 %dxv, 0f00000000;
    setp.ne.f32 %p_nz, %p0, 0f00000000; @!%p_nz bra W0_ST;
    sub.rn.f32 %diff, %g0, %drow; mul.rn.f32 %dxv, %p0, %diff;
W0_ST:
    add.u32 %idx, %row_off, %rtid; mul.wide.u32 %byte_off, %idx, 4; add.u64 %addr, %dx_base, %byte_off;
    st.global.f32 [%addr], %dxv;

    add.u32 %c, %rtid, 256;
L2:
    setp.ge.u32 %p_oob, %c, %N; @%p_oob bra EXIT;
    add.u32 %idx, %row_off, %c; mul.wide.u32 %byte_off, %idx, 4;
    add.u64 %addr, %p_base, %byte_off; ld.global.f32 %pv, [%addr];
    mov.f32 %dxv, 0f00000000;
    setp.ne.f32 %p_nz, %pv, 0f00000000; @!%p_nz bra L2_ST;
    add.u64 %addr, %g_base, %byte_off; ld.global.f32 %gv, [%addr];
    sub.rn.f32 %diff, %gv, %drow; mul.rn.f32 %dxv, %pv, %diff;
L2_ST:
    add.u64 %addr, %dx_base, %byte_off; st.global.f32 [%addr], %dxv;
    add.u32 %c, %c, 256; bra L2;
EXIT:
    ret;
}
"""

KERNEL_SPECS = [
    # id, name, regime, direction, block_x, rows_per_cta, entry, ptx
    (0,  "fwd_r0_subwarp8_v4",     0, "fwd", 128, 16, "rattle_sm75_fwd_subwarp8_v4",     make_fwd_subwarp_v4(8,  1, "rattle_sm75_fwd_subwarp8_v4")),
    (1,  "fwd_r1_subwarp16_v4",    1, "fwd", 128,  8, "rattle_sm75_fwd_subwarp16_v4",    make_fwd_subwarp_v4(16, 2, "rattle_sm75_fwd_subwarp16_v4")),
    (2,  "fwd_r2_warp32_v4_256",   2, "fwd", 128,  4, "rattle_sm75_fwd_warp32_v4_256",   make_fwd_subwarp_v4(32, 2, "rattle_sm75_fwd_warp32_v4_256")),
    (3,  "fwd_r3_warp32_v4_512",   3, "fwd", 128,  4, "rattle_sm75_fwd_warp32_v4_512",   make_fwd_subwarp_v4(32, 4, "rattle_sm75_fwd_warp32_v4_512")),
    (4,  "fwd_r4_blk256_v4_4096",  4, "fwd", 256,  1, "rattle_sm75_fwd_blk256_v4_4096",  make_fwd_blk256_v4_4096("rattle_sm75_fwd_blk256_v4_4096")),
    (5,  "fwd_r5_stream_online",   5, "fwd", 256,  1, "rattle_sm75_fwd_stream_online_v2", PTX_FWD_STREAM_ONLINE_V2),
    (6,  "bwd_r0_subwarp8_v4",     0, "bwd", 128, 16, "rattle_sm75_bwd_subwarp8_v4",     make_bwd_subwarp_v4(8,  1, "rattle_sm75_bwd_subwarp8_v4")),
    (7,  "bwd_r1_subwarp16_v4",    1, "bwd", 128,  8, "rattle_sm75_bwd_subwarp16_v4",    make_bwd_subwarp_v4(16, 2, "rattle_sm75_bwd_subwarp16_v4")),
    (8,  "bwd_r2_warp32_v4_256",   2, "bwd", 128,  4, "rattle_sm75_bwd_warp32_v4_256",   make_bwd_subwarp_v4(32, 2, "rattle_sm75_bwd_warp32_v4_256")),
    (9,  "bwd_r3_warp32_v4_512",   3, "bwd", 128,  4, "rattle_sm75_bwd_warp32_v4_512",   make_bwd_subwarp_v4(32, 4, "rattle_sm75_bwd_warp32_v4_512")),
    (10, "bwd_r4_blk256_v4_4096",  4, "bwd", 256,  1, "rattle_sm75_bwd_blk256_v4_4096",  make_bwd_blk256_v4_4096("rattle_sm75_bwd_blk256_v4_4096")),
    (11, "bwd_r5_stream_v2",       5, "bwd", 256,  1, "rattle_sm75_bwd_stream_v2",       PTX_BWD_STREAM_V2),
]

def assemble_one(kid, name, regime, direction, block_x, rows_per_cta, entry, ptx_src):
    p_ptx = WORK / f"{name}.ptx"
    p_cub = WORK / f"{name}.cubin"
    p_ptx.write_text(ptx_src)
    r = subprocess.run(["/usr/local/cuda/bin/ptxas", "-arch=sm_75", "-O3", "-v", str(p_ptx), "-o", str(p_cub)], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ptxas failed on {name}:\n{r.stderr}")
    ptxas_log = (r.stdout + r.stderr).strip()
    assert "0 bytes spill stores, 0 bytes spill loads" in ptxas_log, f"Register spill in {name}!\n{ptxas_log}"
    dis = subprocess.check_output(["/usr/local/cuda/bin/nvdisasm", "-hex", str(p_cub)], text=True)
    cub = p_cub.read_bytes()
    e_shoff = int.from_bytes(cub[40:48], "little")
    e_shent = int.from_bytes(cub[58:60], "little")
    e_shnum = int.from_bytes(cub[60:62], "little")
    e_str   = int.from_bytes(cub[62:64], "little")
    sh = cub[e_shoff + e_str * e_shent : e_shoff + (e_str + 1) * e_shent]
    shstr = cub[int.from_bytes(sh[24:32], "little") : int.from_bytes(sh[24:32], "little") + int.from_bytes(sh[32:40], "little")]
    toff = tsz = None
    for i in range(e_shnum):
        h = cub[e_shoff + i * e_shent : e_shoff + (i + 1) * e_shent]
        nm = int.from_bytes(h[0:4], "little")
        sn = shstr[nm : shstr.index(0, nm)].decode()
        if sn == f".text.{entry}":
            toff = int.from_bytes(h[24:32], "little")
            tsz  = int.from_bytes(h[32:40], "little")
            break
    assert toff is not None and tsz <= 6400, f"Bad text section {name}: off={toff}, sz={tsz}"
    text_bytes = cub[toff : toff + tsz]
    sc = bytearray(cub)
    sc[toff : toff + tsz] = bytes(tsz)
    slots = [[int.from_bytes(text_bytes[k:k+8], "little"), int.from_bytes(text_bytes[k+8:k+16], "little")] for k in range(0, tsz, 16)]
    bar_slots = []
    for line in dis.splitlines():
        m = re.match(r"\s*/\*([0-9a-fA-F]+)\*/\s+(.*)", line)
        if m and "BAR.SYNC" in m.group(2):
            bar_slots.append(int(m.group(1), 16) // 16)
    return {
        "id": kid, "name": name, "regime": regime, "direction": direction,
        "block_x": block_x, "rows_per_cta": rows_per_cta, "entry": entry,
        "ptxas_info": " | ".join(l.strip() for l in ptxas_log.splitlines() if "Used" in l or "spill" in l),
        "cubin_bytes": len(cub), "cubin_sha256": hashlib.sha256(cub).hexdigest(),
        "text_offset": toff, "text_bytes": tsz, "n_slots": len(slots),
        "text_sha256": hashlib.sha256(text_bytes).hexdigest(),
        "scaffold_sha256": hashlib.sha256(sc).hexdigest(),
        "scaffold_hex": sc.hex(),
        "slots": slots,
        "bar_sync_slots": bar_slots,
        "has_shfl_bfly": "SHFL.BFLY" in dis,
        "has_mufu_ex2": "MUFU.EX2" in dis,
        "has_mufu_rcp": "MUFU.RCP" in dis,
        "has_ldg128": "LDG.E.128" in dis,
        "has_stg128": "STG.E.128" in dis,
    }

kernels = [assemble_one(*spec) for spec in KERNEL_SPECS]
total_slots = sum(k["n_slots"] for k in kernels)

# Smoke-test ALL 6 regimes on physical GTX 1650 (including odd B=17, all -inf row 0, causal!)
torch.cuda.init(); _ = torch.zeros(1, device="cuda")
cu = C.CDLL("libcuda.so.1")
loaded = {}
for k in kernels:
    mod = C.c_void_p(); fn = C.c_void_p()
    cub = (WORK / f"{k['name']}.cubin").read_bytes()
    assert cu.cuModuleLoadData(C.byref(mod), cub) == 0
    assert cu.cuModuleGetFunction(C.byref(fn), mod, k["entry"].encode()) == 0
    loaded[k["id"]] = (mod, fn, k["block_x"], k["rows_per_cta"])

rng = np.random.default_rng(20261227)
smoke = {}
for reg, B, N, causal in [
    (0, 17, 32, 0), (0, 16, 16, 16),
    (1, 17, 64, 0), (1, 17, 128, 64),
    (2, 17, 256, 0), (2, 16, 200, 16),
    (3, 17, 512, 0), (3, 16, 384, 16),
    (4, 17, 1024, 0), (4, 17, 4096, 0),
    (5, 17, 513, 0), (5, 17, 31, 0),
]:
    x = rng.normal(0.0, 4.0, (B, N)).astype(np.float32)
    g = rng.normal(0.0, 3.0, (B, N)).astype(np.float32)
    x[0, :] = -np.inf; g[0, :] = 1e12
    x[1, N // 2 :] = -np.inf
    tx = torch.from_numpy(x).cuda(); tg = torch.from_numpy(g).cuda()
    tp = torch.empty_like(tx); tdx = torch.empty_like(tx)
    _, ff, fbl, rcta = loaded[reg]
    _, bf, bbl, _    = loaded[reg + 6]
    gx = (B + rcta - 1) // rcta
    fp = [C.c_uint64(tx.data_ptr()), C.c_uint64(tp.data_ptr()), C.c_uint32(B), C.c_uint32(N), C.c_uint32(causal)]
    farr = (C.c_void_p * 5)(*[C.cast(C.byref(p), C.c_void_p) for p in fp])
    assert cu.cuLaunchKernel(ff, gx, 1, 1, fbl, 1, 1, 0, C.c_void_p(0), farr, C.c_void_p(0)) == 0
    bp = [C.c_uint64(tp.data_ptr()), C.c_uint64(tg.data_ptr()), C.c_uint64(tdx.data_ptr()), C.c_uint32(B), C.c_uint32(N)]
    barr = (C.c_void_p * 5)(*[C.cast(C.byref(p), C.c_void_p) for p in bp])
    assert cu.cuLaunchKernel(bf, gx, 1, 1, bbl, 1, 1, 0, C.c_void_p(0), barr, C.c_void_p(0)) == 0
    assert cu.cuCtxSynchronize() == 0
    p_got = tp.cpu().numpy(); dx_got = tdx.cpu().numpy()
    p_ref = np.zeros((B, N), dtype=np.float64); dx_ref = np.zeros((B, N), dtype=np.float64)
    for b in range(B):
        eff = min(N, (b % causal) + 1) if causal > 0 else N
        vis = ~np.isneginf(x[b, :eff])
        if np.any(vis):
            xv = x[b, :eff][vis].astype(np.float64)
            e = np.exp(xv - np.max(xv)); pv = e / np.sum(e)
            p_ref[b, :eff][vis] = pv
            gv = g[b, :eff][vis].astype(np.float64)
            dx_ref[b, :eff][vis] = pv * (gv - np.sum(pv * gv))
    ep = float(np.max(np.abs(p_got.astype(np.float64) - p_ref)))
    edx = float(np.max(np.abs(dx_got.astype(np.float64) - dx_ref)))
    am0 = bool(np.all(p_got[0] == 0.0) and np.all(dx_got[0] == 0.0))
    assert ep < 1e-6 and edx < 5e-6 and am0, f"FAIL r={reg} B={B} N={N} c={causal}: ep={ep} edx={edx} am0={am0}"
    smoke[f"r{reg}_B{B}_N{N}_c{causal}"] = {"max_abs_p": ep, "max_abs_dx": edx, "all_masked_zero": am0}

out_json = WORK / "extracted_sass_v2_specs.json"
out_json.write_text(json.dumps({"total_slots": total_slots, "kernels": kernels, "smoke": smoke}, indent=2))
print(f"EXTRACTED 12/12 V2 KERNELS ({total_slots} total SASS slots, 0 spills, 12/12 smoke PASS):")
for k in kernels:
    print(f"  [{k['id']:2d}] {k['name']:24s} | {k['n_slots']:3d} slots ({k['text_bytes']:4d}B) | bars={k['bar_sync_slots']} | ldg128={k['has_ldg128']} | {k['ptxas_info']}")
print("SMOKE:", json.dumps(smoke, indent=2))
