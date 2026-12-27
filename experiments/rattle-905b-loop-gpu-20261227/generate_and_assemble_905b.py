#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate and offline-assemble 10 sm_75 direct-SASS kernels for 905B Binary Looped Transformer
(Inference + Training). CPU-only assembly via ptxas/nvdisasm — ZERO GPU execution.

2D grids only (ZERO %ctaid.z -> ZERO EIATTR_CTAIDZ_USED -> compatible with Rattle cubincheck).
ZERO register spills enforced.
Exact IEEE-754 non-FMA epilogues for bit-identical parity with 905B serve128 bgemm_cuda.cu.
"""
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

WORK = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
WORK.mkdir(parents=True, exist_ok=True)


def ptx_header(entry: str, params: str) -> str:
    return f""".version 7.0
.target sm_75
.address_size 64

.visible .entry {entry}(
{params}
)
{{
"""


def gen_ba8_smem_multi_row(entry: str, rows_per_warp: int, fused_epilogue: bool = False) -> str:
    """SMEM-cached U (2 KB, TILE_W=32 u64 words) + R rows per warp (8*R rows per 256-thread CTA).
    Exact bit-identical drop-in for bgemm_cuda.cu binary_a8 (plus optional fused row_scale + ReLU^2).
    """
    R = rows_per_warp
    rows_per_cta = 8 * R
    extra_params = ""
    if fused_epilogue:
        extra_params = ",\n .param .u64 p_row_scale,\n .param .u32 p_relu_sq"

    params = f""" .param .u64 p_w,
 .param .u64 p_rp,
 .param .u64 p_u,
 .param .u64 p_qs,
 .param .u64 p_sc,
 .param .u64 p_out,
 .param .u32 p_rows,
 .param .u32 p_nw,
 .param .u32 p_N{extra_params}"""

    decl_w = "\n".join(f" .reg .u32 %w{k}_lo, %w{k}_hi, %acc{k};" for k in range(R))
    decl_r = "\n".join(f" .reg .u32 %r{k};" for k in range(R))
    decl_p = "\n".join(f" .reg .pred %pr{k};" for k in range(R))
    decl_wp = "\n".join(f" .reg .u64 %wp{k};" for k in range(R))

    init_rows = []
    for k in range(R):
        init_rows.append(f" add.u32 %r{k}, %rbase, {k};")
        init_rows.append(f" setp.lt.u32 %pr{k}, %r{k}, %rows;")
        init_rows.append(f" mul.wide.u32 %tmp64, %r{k}, %nw;")
        init_rows.append(f" shl.b64 %tmp64, %tmp64, 3;")
        init_rows.append(f" add.u64 %wp{k}, %w_base, %tmp64;")
        init_rows.append(f" mov.u32 %acc{k}, 0;")

    load_w = []
    for k in range(R):
        load_w.append(f" mov.u32 %w{k}_lo, 0; mov.u32 %w{k}_hi, 0;")
        load_w.append(f" and.pred %p_ld, %pj_ok, %pr{k};")
        load_w.append(f" @%p_ld add.u64 %addr, %wp{k}, %j_bytes;")
        load_w.append(f" @%p_ld ld.global.v2.u32 {{%w{k}_lo, %w{k}_hi}}, [%addr];")

    bit_unroll = []
    for b in range(8):
        bit_unroll.append(f" ld.shared.v2.u32 {{%ulo, %uhi}}, [%sm_rd + {b * 256}];")
        for k in range(R):
            bit_unroll.append(f" and.b32 %t0, %w{k}_lo, %ulo; popc.b32 %c0, %t0;")
            bit_unroll.append(f" and.b32 %t1, %w{k}_hi, %uhi; popc.b32 %c1, %t1;")
            bit_unroll.append(f" add.u32 %c0, %c0, %c1;")
            if b == 0:
                bit_unroll.append(f" add.u32 %acc{k}, %acc{k}, %c0;")
            else:
                bit_unroll.append(f" mad.lo.u32 %acc{k}, %c0, {1 << b}, %acc{k};")

    shfl_block = []
    for k in range(R):
        for d in (16, 8, 4, 2, 1):
            shfl_block.append(f" shfl.sync.down.b32 %t0, %acc{k}, {d}, 31, 0xffffffff;")
            shfl_block.append(f" add.u32 %acc{k}, %acc{k}, %t0;")

    epi_block = []
    for k in range(R):
        epi_block.append(f" @!%pr{k} bra SKIP_OUT_{k};")
        epi_block.append(f" cvt.u64.u32 %s64, %acc{k};")
        epi_block.append(f" shl.b64 %s64, %s64, 1;")
        epi_block.append(f" cvt.u64.u32 %tmp64, %r{k};")
        epi_block.append(f" shl.b64 %tmp64, %tmp64, 3;")
        epi_block.append(f" add.u64 %addr, %rp_base, %tmp64;")
        epi_block.append(f" ld.global.s64 %rpv, [%addr];")
        epi_block.append(f" shl.b64 %rpv, %rpv, 8;")
        epi_block.append(f" sub.s64 %dot, %s64, %qsv;")
        epi_block.append(f" sub.s64 %dot, %dot, %rpv;")
        epi_block.append(f" cvt.rn.f32.s64 %fdot, %dot;")
        epi_block.append(f" mul.rn.f32 %fy, %fsc, %fdot;")
        if fused_epilogue:
            epi_block.append(f" cvt.u64.u32 %tmp64, %r{k};")
            epi_block.append(f" shl.b64 %tmp64, %tmp64, 2;")
            epi_block.append(f" add.u64 %addr, %rsc_base, %tmp64;")
            epi_block.append(f" ld.global.f32 %frsc, [%addr];")
            epi_block.append(f" mul.rn.f32 %fy, %fy, %frsc;")
            epi_block.append(f" @%p_relusq max.f32 %fy, %fy, 0f00000000;")
            epi_block.append(f" @%p_relusq mul.rn.f32 %fy, %fy, %fy;")
        epi_block.append(f" cvt.u64.u32 %tmp64, %r{k};")
        epi_block.append(f" add.u64 %tmp64, %out_row_base, %tmp64;")
        epi_block.append(f" shl.b64 %tmp64, %tmp64, 2;")
        epi_block.append(f" add.u64 %addr, %out_base, %tmp64;")
        epi_block.append(f" st.global.f32 [%addr], %fy;")
        epi_block.append(f"SKIP_OUT_{k}:")

    extra_regs = ""
    extra_loads = ""
    if fused_epilogue:
        extra_regs = " .reg .u64 %rsc_base;\n .reg .u32 %relu_sq;\n .reg .f32 %frsc;\n .reg .pred %p_relusq;\n"
        extra_loads = " ld.param.u64 %rsc_base, [p_row_scale];\n ld.param.u32 %relu_sq, [p_relu_sq];\n setp.ne.u32 %p_relusq, %relu_sq, 0;\n"

    return ptx_header(entry, params) + f""" .shared .align 16 .b8 smem_u[2048];
 .reg .u64 %w_base, %rp_base, %u_base, %qs_base, %sc_base, %out_base;
 .reg .u64 %tmp64, %addr, %u_tok_base, %j_bytes, %s64, %rpv, %qsv, %dot, %out_row_base;
 .reg .u32 %rows, %nw, %N, %tidx, %lane, %warp, %cx, %t, %rbase, %j0, %j;
 .reg .u32 %sm_wr, %sm_rd, %ulo, %uhi, %t0, %t1, %c0, %c1;
 .reg .f32 %fdot, %fsc, %fy;
 .reg .pred %p0, %pj_ok, %p_ld, %p_lane0;
{extra_regs}{decl_w}
{decl_r}
{decl_p}
{decl_wp}

 ld.param.u64 %w_base, [p_w];
 ld.param.u64 %rp_base, [p_rp];
 ld.param.u64 %u_base, [p_u];
 ld.param.u64 %qs_base, [p_qs];
 ld.param.u64 %sc_base, [p_sc];
 ld.param.u64 %out_base, [p_out];
 ld.param.u32 %rows, [p_rows];
 ld.param.u32 %nw, [p_nw];
 ld.param.u32 %N, [p_N];
{extra_loads}
 mov.u32 %t, %ctaid.y;
 setp.ge.u32 %p0, %t, %N;
 @%p0 bra EXIT;

 mov.u32 %tidx, %tid.x;
 and.b32 %lane, %tidx, 31;
 shr.u32 %warp, %tidx, 5;
 mov.u32 %cx, %ctaid.x;

 // Row base for this warp: cx * {rows_per_cta} + warp * {R}
 mul.lo.u32 %rbase, %cx, {rows_per_cta};
 mad.lo.u32 %rbase, %warp, {R}, %rbase;
{chr(10).join(init_rows)}

 // U base for token t, bitplane = warp: u_base + ((t * 8 + warp) * nw) * 8
 shl.b32 %t0, %t, 3;
 add.u32 %t0, %t0, %warp;
 mul.wide.u32 %tmp64, %t0, %nw;
 shl.b64 %tmp64, %tmp64, 3;
 add.u64 %u_tok_base, %u_base, %tmp64;

 // SMEM addresses (generic-free .shared offsets via mov.u32)
 mov.u32 %sm_wr, smem_u;
 shl.b32 %t0, %tidx, 3;
 add.u32 %sm_wr, %sm_wr, %t0;

 mov.u32 %sm_rd, smem_u;
 shl.b32 %t0, %lane, 3;
 add.u32 %sm_rd, %sm_rd, %t0;

 mov.u32 %j0, 0;
TILE_LOOP:
 setp.ge.u32 %p0, %j0, %nw;
 @%p0 bra TILE_DONE;

 add.u32 %j, %j0, %lane;
 setp.lt.u32 %pj_ok, %j, %nw;
 cvt.u64.u32 %j_bytes, %j;
 shl.b64 %j_bytes, %j_bytes, 3;

 // Cooperative 256-thread coalesced load of 8x32 u64 U-tile into SMEM
 mov.u32 %ulo, 0;
 mov.u32 %uhi, 0;
 @%pj_ok add.u64 %addr, %u_tok_base, %j_bytes;
 @%pj_ok ld.global.v2.u32 {{%ulo, %uhi}}, [%addr];
 st.shared.v2.u32 [%sm_wr], {{%ulo, %uhi}};
 bar.sync 0;

 // Load {R} weight rows for this warp
{chr(10).join(load_w)}

 // Unrolled 8 bitplanes x {R} rows POPC accumulation
{chr(10).join(bit_unroll)}

 bar.sync 0;
 add.u32 %j0, %j0, 32;
 bra TILE_LOOP;

TILE_DONE:
{chr(10).join(shfl_block)}

 setp.eq.u32 %p_lane0, %lane, 0;
 @!%p_lane0 bra EXIT;

 cvt.u64.u32 %tmp64, %t;
 shl.b64 %tmp64, %tmp64, 3;
 add.u64 %addr, %qs_base, %tmp64;
 ld.global.s64 %qsv, [%addr];

 cvt.u64.u32 %tmp64, %t;
 shl.b64 %tmp64, %tmp64, 2;
 add.u64 %addr, %sc_base, %tmp64;
 ld.global.f32 %fsc, [%addr];

 mul.wide.u32 %out_row_base, %t, %rows;
{chr(10).join(epi_block)}

EXIT:
 ret;
}}
"""


def gen_ba8_batched(entry: str, toks_per_cta: int, rows_per_warp: int) -> str:
    """Batched W-reuse SMEM binary_a8: T tokens x R rows/warp (8*R rows per CTA).
    Loads W ONCE per T tokens -> T-fold global W bandwidth reduction + 8*R-fold U reuse!
    Exact bit-identical drop-in for bgemm_cuda.cu binary_a8 for ALL N >= 1.
    """
    T = toks_per_cta
    R = rows_per_warp
    rows_per_cta = 8 * R
    smem_bytes = T * 2048

    params = """ .param .u64 p_w,
 .param .u64 p_rp,
 .param .u64 p_u,
 .param .u64 p_qs,
 .param .u64 p_sc,
 .param .u64 p_out,
 .param .u32 p_rows,
 .param .u32 p_nw,
 .param .u32 p_N"""

    decl_w = "\n".join(f" .reg .u32 %w{k}_lo, %w{k}_hi, %r{k};" for k in range(R))
    decl_pr = "\n".join(f" .reg .pred %pr{k};" for k in range(R))
    decl_wp = "\n".join(f" .reg .u64 %wp{k};" for k in range(R))
    decl_acc = "\n".join(
        f" .reg .u32 %acc_t{dt}_r{k};"
        for dt in range(T) for k in range(R)
    )
    decl_tok = "\n".join(
        f" .reg .u32 %tok{dt}; .reg .pred %pt{dt}; .reg .u64 %ut{dt};"
        for dt in range(T)
    )

    init_rows = []
    for k in range(R):
        init_rows.append(f" add.u32 %r{k}, %rbase, {k};")
        init_rows.append(f" setp.lt.u32 %pr{k}, %r{k}, %rows;")
        init_rows.append(f" mul.wide.u32 %tmp64, %r{k}, %nw;")
        init_rows.append(f" shl.b64 %tmp64, %tmp64, 3;")
        init_rows.append(f" add.u64 %wp{k}, %w_base, %tmp64;")
        for dt in range(T):
            init_rows.append(f" mov.u32 %acc_t{dt}_r{k}, 0;")

    init_toks = []
    for dt in range(T):
        init_toks.append(f" add.u32 %tok{dt}, %tbase, {dt};")
        init_toks.append(f" setp.lt.u32 %pt{dt}, %tok{dt}, %N;")
        init_toks.append(f" shl.b32 %t0, %tok{dt}, 3;")
        init_toks.append(f" add.u32 %t0, %t0, %warp;")
        init_toks.append(f" mul.wide.u32 %tmp64, %t0, %nw;")
        init_toks.append(f" shl.b64 %tmp64, %tmp64, 3;")
        init_toks.append(f" add.u64 %ut{dt}, %u_base, %tmp64;")

    load_u = []
    for dt in range(T):
        load_u.append(f" mov.u32 %ulo, 0; mov.u32 %uhi, 0;")
        load_u.append(f" and.pred %p_ld, %pj_ok, %pt{dt};")
        load_u.append(f" @%p_ld add.u64 %addr, %ut{dt}, %j_bytes;")
        load_u.append(f" @%p_ld ld.global.v2.u32 {{%ulo, %uhi}}, [%addr];")
        load_u.append(f" st.shared.v2.u32 [%sm_wr + {dt * 2048}], {{%ulo, %uhi}};")

    load_w = []
    for k in range(R):
        load_w.append(f" mov.u32 %w{k}_lo, 0; mov.u32 %w{k}_hi, 0;")
        load_w.append(f" and.pred %p_ld, %pj_ok, %pr{k};")
        load_w.append(f" @%p_ld add.u64 %addr, %wp{k}, %j_bytes;")
        load_w.append(f" @%p_ld ld.global.v2.u32 {{%w{k}_lo, %w{k}_hi}}, [%addr];")

    compute = []
    for dt in range(T):
        for b in range(8):
            off = dt * 2048 + b * 256
            compute.append(f" ld.shared.v2.u32 {{%ulo, %uhi}}, [%sm_rd + {off}];")
            for k in range(R):
                compute.append(f" and.b32 %t0, %w{k}_lo, %ulo; popc.b32 %c0, %t0;")
                compute.append(f" and.b32 %t1, %w{k}_hi, %uhi; popc.b32 %c1, %t1;")
                compute.append(f" add.u32 %c0, %c0, %c1;")
                if b == 0:
                    compute.append(f" add.u32 %acc_t{dt}_r{k}, %acc_t{dt}_r{k}, %c0;")
                else:
                    compute.append(f" mad.lo.u32 %acc_t{dt}_r{k}, %c0, {1 << b}, %acc_t{dt}_r{k};")

    shfl = []
    for dt in range(T):
        for k in range(R):
            for d in (16, 8, 4, 2, 1):
                shfl.append(f" shfl.sync.down.b32 %t0, %acc_t{dt}_r{k}, {d}, 31, 0xffffffff;")
                shfl.append(f" add.u32 %acc_t{dt}_r{k}, %acc_t{dt}_r{k}, %t0;")

    epi = []
    for k in range(R):
        epi.append(f" @!%pr{k} bra SKIP_ROW_{k};")
        epi.append(f" cvt.u64.u32 %tmp64, %r{k}; shl.b64 %tmp64, %tmp64, 3;")
        epi.append(f" add.u64 %addr, %rp_base, %tmp64; ld.global.s64 %rpv, [%addr];")
        epi.append(f" shl.b64 %rpv, %rpv, 8;")
        for dt in range(T):
            epi.append(f" @!%pt{dt} bra SKIP_R{k}_T{dt};")
            epi.append(f" cvt.u64.u32 %tmp64, %tok{dt}; shl.b64 %tmp64, %tmp64, 3;")
            epi.append(f" add.u64 %addr, %qs_base, %tmp64; ld.global.s64 %qsv, [%addr];")
            epi.append(f" cvt.u64.u32 %tmp64, %tok{dt}; shl.b64 %tmp64, %tmp64, 2;")
            epi.append(f" add.u64 %addr, %sc_base, %tmp64; ld.global.f32 %fsc, [%addr];")
            epi.append(f" cvt.u64.u32 %s64, %acc_t{dt}_r{k}; shl.b64 %s64, %s64, 1;")
            epi.append(f" sub.s64 %dot, %s64, %qsv; sub.s64 %dot, %dot, %rpv;")
            epi.append(f" cvt.rn.f32.s64 %fdot, %dot; mul.rn.f32 %fy, %fsc, %fdot;")
            epi.append(f" mul.wide.u32 %tmp64, %tok{dt}, %rows;")
            epi.append(f" cvt.u64.u32 %s64, %r{k}; add.u64 %tmp64, %tmp64, %s64;")
            epi.append(f" shl.b64 %tmp64, %tmp64, 2; add.u64 %addr, %out_base, %tmp64;")
            epi.append(f" st.global.f32 [%addr], %fy;")
            epi.append(f"SKIP_R{k}_T{dt}:")
        epi.append(f"SKIP_ROW_{k}:")

    return ptx_header(entry, params) + f""" .shared .align 16 .b8 smem_u[{smem_bytes}];
 .reg .u64 %w_base, %rp_base, %u_base, %qs_base, %sc_base, %out_base;
 .reg .u64 %tmp64, %addr, %j_bytes, %s64, %rpv, %qsv, %dot;
 .reg .u32 %rows, %nw, %N, %tidx, %lane, %warp, %cx, %cy, %tbase, %rbase, %j0, %j;
 .reg .u32 %sm_wr, %sm_rd, %ulo, %uhi, %t0, %t1, %c0, %c1;
 .reg .f32 %fdot, %fsc, %fy;
 .reg .pred %p0, %pj_ok, %p_ld, %p_lane0;
{decl_w}
{decl_pr}
{decl_wp}
{decl_acc}
{decl_tok}

 ld.param.u64 %w_base, [p_w];
 ld.param.u64 %rp_base, [p_rp];
 ld.param.u64 %u_base, [p_u];
 ld.param.u64 %qs_base, [p_qs];
 ld.param.u64 %sc_base, [p_sc];
 ld.param.u64 %out_base, [p_out];
 ld.param.u32 %rows, [p_rows];
 ld.param.u32 %nw, [p_nw];
 ld.param.u32 %N, [p_N];

 mov.u32 %cy, %ctaid.y;
 mul.lo.u32 %tbase, %cy, {T};
 setp.ge.u32 %p0, %tbase, %N;
 @%p0 bra EXIT;

 mov.u32 %tidx, %tid.x;
 and.b32 %lane, %tidx, 31;
 shr.u32 %warp, %tidx, 5;
 mov.u32 %cx, %ctaid.x;

 mul.lo.u32 %rbase, %cx, {rows_per_cta};
 mad.lo.u32 %rbase, %warp, {R}, %rbase;
{chr(10).join(init_rows)}
{chr(10).join(init_toks)}

 mov.u32 %sm_wr, smem_u;
 shl.b32 %t0, %tidx, 3;
 add.u32 %sm_wr, %sm_wr, %t0;

 mov.u32 %sm_rd, smem_u;
 shl.b32 %t0, %lane, 3;
 add.u32 %sm_rd, %sm_rd, %t0;

 mov.u32 %j0, 0;
TILE_LOOP:
 setp.ge.u32 %p0, %j0, %nw;
 @%p0 bra TILE_DONE;

 add.u32 %j, %j0, %lane;
 setp.lt.u32 %pj_ok, %j, %nw;
 cvt.u64.u32 %j_bytes, %j;
 shl.b64 %j_bytes, %j_bytes, 3;

{chr(10).join(load_u)}
 bar.sync 0;

{chr(10).join(load_w)}
{chr(10).join(compute)}
 bar.sync 0;

 add.u32 %j0, %j0, 32;
 bra TILE_LOOP;

TILE_DONE:
{chr(10).join(shfl)}

 setp.eq.u32 %p_lane0, %lane, 0;
 @!%p_lane0 bra EXIT;

{chr(10).join(epi)}

EXIT:
 ret;
}}
"""


def gen_unpack_symlog4_fp16(entry: str) -> str:
    """Direct 4-bit body.lor symlog4 -> +-1.0 FP16 (0x3C00 / 0xBC00), 8 weights/thread via STG.E.128.
    Sign bit of nibble k (0..7) in u32 word is bit (4*k + 3).
    For nibble v in 0..15: v >= 8 <-> SYMLOG4[v] > 0 <-> fp16 = 0x3C00; v < 8 <-> 0xBC00.
    Formula: fp16_bits = 0xBC00 ^ (sign_bit << 15).
    """
    params = """ .param .u64 p_src,
 .param .u64 p_dst,
 .param .u64 p_n_groups8"""
    lines = []
    # 4 pairs of weights -> 4 u32 packed fp16 pairs -> v4.u32 store (16 bytes = 8 fp16s)
    for p in range(4):
        sh_lo = 4 * (2 * p) + 3
        sh_hi = 4 * (2 * p + 1) + 3
        # bit_lo = (w >> sh_lo) & 1 -> shift left 15 -> XOR with 0xBC00
        # bit_hi = (w >> sh_hi) & 1 -> shift left 31 -> XOR with 0xBC000000
        lines.append(f" shr.u32 %t0, %w, {sh_lo}; and.b32 %t0, %t0, 1; shl.b32 %t0, %t0, 15;")
        lines.append(f" shr.u32 %t1, %w, {sh_hi}; and.b32 %t1, %t1, 1; shl.b32 %t1, %t1, 31;")
        lines.append(f" or.b32 %t0, %t0, %t1;")
        lines.append(f" xor.b32 %o{p}, %t0, 0xbc00bc00;")

    return ptx_header(entry, params) + f""" .reg .u64 %src, %dst, %ng, %idx, %off;
 .reg .u32 %cx, %tidx, %w, %t0, %t1, %o0, %o1, %o2, %o3;
 .reg .pred %p0;

 ld.param.u64 %src, [p_src];
 ld.param.u64 %dst, [p_dst];
 ld.param.u64 %ng, [p_n_groups8];

 mov.u32 %cx, %ctaid.x;
 mov.u32 %tidx, %tid.x;
 cvt.u64.u32 %idx, %tidx;
 mad.wide.u32 %idx, %cx, 256, %idx;
 setp.ge.u64 %p0, %idx, %ng;
 @%p0 bra EXIT;

 shl.b64 %off, %idx, 2;
 add.u64 %src, %src, %off;
 ld.global.u32 %w, [%src];

{chr(10).join(lines)}

 shl.b64 %off, %idx, 4;
 add.u64 %dst, %dst, %off;
 st.global.v4.u32 [%dst], {{%o0, %o1, %o2, %o3}};

EXIT:
 ret;
}}
"""


def gen_unpack_1bit_fp16(entry: str) -> str:
    """Direct 1-bit packed signs (little-endian bits) -> +-1.0 FP16, 8 weights/thread via STG.E.128."""
    params = """ .param .u64 p_src,
 .param .u64 p_dst,
 .param .u64 p_n_bytes"""
    lines = []
    for p in range(4):
        b_lo = 2 * p
        b_hi = 2 * p + 1
        lines.append(f" shr.u32 %t0, %w, {b_lo}; and.b32 %t0, %t0, 1; shl.b32 %t0, %t0, 15;")
        lines.append(f" shr.u32 %t1, %w, {b_hi}; and.b32 %t1, %t1, 1; shl.b32 %t1, %t1, 31;")
        lines.append(f" or.b32 %t0, %t0, %t1;")
        lines.append(f" xor.b32 %o{p}, %t0, 0xbc00bc00;")

    return ptx_header(entry, params) + f""" .reg .u64 %src, %dst, %nb, %idx, %off;
 .reg .u32 %cx, %tidx, %w, %t0, %t1, %o0, %o1, %o2, %o3;
 .reg .pred %p0;

 ld.param.u64 %src, [p_src];
 ld.param.u64 %dst, [p_dst];
 ld.param.u64 %nb, [p_n_bytes];

 mov.u32 %cx, %ctaid.x;
 mov.u32 %tidx, %tid.x;
 cvt.u64.u32 %idx, %tidx;
 mad.wide.u32 %idx, %cx, 256, %idx;
 setp.ge.u64 %p0, %idx, %nb;
 @%p0 bra EXIT;

 add.u64 %src, %src, %idx;
 ld.global.u8 %w, [%src];

{chr(10).join(lines)}

 shl.b64 %off, %idx, 4;
 add.u64 %dst, %dst, %off;
 st.global.v4.u32 [%dst], {{%o0, %o1, %o2, %o3}};

EXIT:
 ret;
}}
"""


def gen_fused_bwd_scale_stats(entry: str) -> str:
    """Single-pass fused _BinaryMM.backward + TernLinear.update pass 1:
    1 warp per row (256 threads = 8 rows/CTA).
    Reads dw[r, c] (f32) and 1-bit packed w_bits_u32[r, c>>5] ONCE:
      - ds[r] = sum_c dw[r, c] * sign(w[r, c])
      - g[r, c] = dw[r, c] * scale[r]  (stored in-place into dw!)
      - row_sq_mean[r] = (1/n) * sum_c g[r, c]^2
      - bad_flag |= 1 if any g[r, c] is NaN/Inf
    """
    params = """ .param .u64 p_dw,
 .param .u64 p_wbits,
 .param .u64 p_scale,
 .param .u64 p_ds,
 .param .u64 p_row_sq,
 .param .u64 p_bad,
 .param .u32 p_rows,
 .param .u32 p_nw"""

    shfl_ds = "\n".join(
        f" shfl.sync.down.b32 %ft0, %ds_acc, {d}, 31, 0xffffffff;\n add.rn.f32 %ds_acc, %ds_acc, %ft0;"
        for d in (16, 8, 4, 2, 1)
    )
    shfl_rsq = "\n".join(
        f" shfl.sync.down.b32 %ft0, %rsq_acc, {d}, 31, 0xffffffff;\n add.rn.f32 %rsq_acc, %rsq_acc, %ft0;"
        for d in (16, 8, 4, 2, 1)
    )

    return ptx_header(entry, params) + f""" .reg .u64 %dw_base, %wb_base, %sc_base, %ds_base, %rsq_base, %bad_ptr;
 .reg .u64 %dw_row, %wb_row, %addr, %tmp64;
 .reg .u32 %rows, %nw, %n, %n_blks, %tidx, %lane, %warp, %cx, %r, %blk, %w32, %bit, %dbits, %gbits, %bad_l, %bad_w;
 .reg .f32 %sc_r, %fd, %fsd, %fg, %ds_acc, %rsq_acc, %ft0, %fn;
 .reg .pred %p0, %p_bad;

 ld.param.u64 %dw_base, [p_dw];
 ld.param.u64 %wb_base, [p_wbits];
 ld.param.u64 %sc_base, [p_scale];
 ld.param.u64 %ds_base, [p_ds];
 ld.param.u64 %rsq_base, [p_row_sq];
 ld.param.u64 %bad_ptr, [p_bad];
 ld.param.u32 %rows, [p_rows];
 ld.param.u32 %nw, [p_nw];

 mov.u32 %tidx, %tid.x;
 and.b32 %lane, %tidx, 31;
 shr.u32 %warp, %tidx, 5;
 mov.u32 %cx, %ctaid.x;
 mad.lo.u32 %r, %cx, 8, %warp;
 setp.ge.u32 %p0, %r, %rows;
 @%p0 bra EXIT;

 shl.b32 %n, %nw, 6;
 shl.b32 %n_blks, %nw, 1;

 cvt.u64.u32 %tmp64, %r;
 shl.b64 %tmp64, %tmp64, 2;
 add.u64 %addr, %sc_base, %tmp64;
 ld.global.f32 %sc_r, [%addr];

 mul.wide.u32 %tmp64, %r, %n;
 cvt.u64.u32 %addr, %lane;
 add.u64 %tmp64, %tmp64, %addr;
 shl.b64 %tmp64, %tmp64, 2;
 add.u64 %dw_row, %dw_base, %tmp64;

 mul.wide.u32 %tmp64, %r, %n_blks;
 shl.b64 %tmp64, %tmp64, 2;
 add.u64 %wb_row, %wb_base, %tmp64;

 mov.f32 %ds_acc, 0f00000000;
 mov.f32 %rsq_acc, 0f00000000;
 mov.u32 %bad_l, 0;
 mov.u32 %blk, 0;

BLK_LOOP:
 setp.ge.u32 %p0, %blk, %n_blks;
 @%p0 bra BLK_DONE;

 ld.global.f32 %fd, [%dw_row];
 ld.global.u32 %w32, [%wb_row];

 // Exact IEEE sign flip: if bit==0 negate fd (XOR sign bit 0x80000000)
 shr.u32 %bit, %w32, %lane;
 and.b32 %bit, %bit, 1;
 xor.b32 %bit, %bit, 1;
 shl.b32 %bit, %bit, 31;
 mov.b32 %dbits, %fd;
 xor.b32 %dbits, %dbits, %bit;
 mov.b32 %fsd, %dbits;
 add.rn.f32 %ds_acc, %ds_acc, %fsd;

 // Scale in-place: g = dw * scale[r]
 mul.rn.f32 %fg, %fd, %sc_r;
 st.global.f32 [%dw_row], %fg;

 // Check IEEE finiteness: (bits & 0x7fffffff) >= 0x7f800000
 mov.b32 %gbits, %fg;
 and.b32 %gbits, %gbits, 0x7fffffff;
 setp.ge.u32 %p_bad, %gbits, 0x7f800000;
 @%p_bad mov.u32 %bad_l, 1;

 fma.rn.f32 %rsq_acc, %fg, %fg, %rsq_acc;

 add.u64 %dw_row, %dw_row, 128;
 add.u64 %wb_row, %wb_row, 4;
 add.u32 %blk, %blk, 1;
 bra BLK_LOOP;

BLK_DONE:
{shfl_ds}
{shfl_rsq}
 setp.ne.u32 %p_bad, %bad_l, 0;
 vote.sync.ballot.b32 %bad_w, %p_bad, 0xffffffff;

 setp.ne.u32 %p0, %lane, 0;
 @%p0 bra EXIT;

 cvt.u64.u32 %tmp64, %r;
 shl.b64 %tmp64, %tmp64, 2;
 add.u64 %addr, %ds_base, %tmp64;
 st.global.f32 [%addr], %ds_acc;

 cvt.rn.f32.u32 %fn, %n;
 div.rn.f32 %rsq_acc, %rsq_acc, %fn;
 add.u64 %addr, %rsq_base, %tmp64;
 st.global.f32 [%addr], %rsq_acc;

 setp.ne.u32 %p_bad, %bad_w, 0;
 @%p_bad atom.global.or.b32 %bad_l, [%bad_ptr], 1;

EXIT:
 ret;
}}
"""


def gen_fused_usq_norm(entry: str) -> str:
    """Zero-allocation Adafactor u-norm reduction: computes sum_{r,c} (g[r,c] * r_inv[r] * c_inv[c])^2
    without ever allocating the full [rows, n] float32 u tensor!
    1 warp per row (256 threads = 8 rows/CTA); atomicAdd per-row sum to f32 out_sq.
    """
    params = """ .param .u64 p_g,
 .param .u64 p_rinv,
 .param .u64 p_cinv,
 .param .u64 p_out_sq,
 .param .u32 p_rows,
 .param .u32 p_nw"""

    shfl_sq = "\n".join(
        f" shfl.sync.down.b32 %ft0, %sq_acc, {d}, 31, 0xffffffff;\n add.rn.f32 %sq_acc, %sq_acc, %ft0;"
        for d in (16, 8, 4, 2, 1)
    )

    return ptx_header(entry, params) + f""" .reg .u64 %g_base, %ri_base, %ci_base, %out_sq, %g_row, %ci_ptr, %addr, %tmp64;
 .reg .u32 %rows, %nw, %n, %n_blks, %tidx, %lane, %warp, %cx, %r, %blk;
 .reg .f32 %fr, %fc, %fg, %fu, %sq_acc, %ft0;
 .reg .pred %p0;

 ld.param.u64 %g_base, [p_g];
 ld.param.u64 %ri_base, [p_rinv];
 ld.param.u64 %ci_base, [p_cinv];
 ld.param.u64 %out_sq, [p_out_sq];
 ld.param.u32 %rows, [p_rows];
 ld.param.u32 %nw, [p_nw];

 mov.u32 %tidx, %tid.x;
 and.b32 %lane, %tidx, 31;
 shr.u32 %warp, %tidx, 5;
 mov.u32 %cx, %ctaid.x;
 mad.lo.u32 %r, %cx, 8, %warp;
 setp.ge.u32 %p0, %r, %rows;
 @%p0 bra EXIT;

 shl.b32 %n, %nw, 6;
 shl.b32 %n_blks, %nw, 1;

 cvt.u64.u32 %tmp64, %r;
 shl.b64 %tmp64, %tmp64, 2;
 add.u64 %addr, %ri_base, %tmp64;
 ld.global.f32 %fr, [%addr];

 mul.wide.u32 %tmp64, %r, %n;
 cvt.u64.u32 %addr, %lane;
 add.u64 %tmp64, %tmp64, %addr;
 shl.b64 %tmp64, %tmp64, 2;
 add.u64 %g_row, %g_base, %tmp64;

 cvt.u64.u32 %tmp64, %lane;
 shl.b64 %tmp64, %tmp64, 2;
 add.u64 %ci_ptr, %ci_base, %tmp64;

 mov.f32 %sq_acc, 0f00000000;
 mov.u32 %blk, 0;

LOOP:
 setp.ge.u32 %p0, %blk, %n_blks;
 @%p0 bra DONE;

 ld.global.f32 %fg, [%g_row];
 ld.global.f32 %fc, [%ci_ptr];
 mul.rn.f32 %fu, %fg, %fr;
 mul.rn.f32 %fu, %fu, %fc;
 fma.rn.f32 %sq_acc, %fu, %fu, %sq_acc;

 add.u64 %g_row, %g_row, 128;
 add.u64 %ci_ptr, %ci_ptr, 128;
 add.u32 %blk, %blk, 1;
 bra LOOP;

DONE:
{shfl_sq}
 setp.ne.u32 %p0, %lane, 0;
 @%p0 bra EXIT;

 atom.global.add.f32 %ft0, [%out_sq], %sq_acc;

EXIT:
 ret;
}}
"""


def gen_fused_bink_step_pack(entry: str) -> str:
    """Single-pass fused TernLinear.update pass 2:
    Streams lat_i8 + g + r_inv + c_inv ONCE -> computes normalized u = g * r_inv[r] * c_inv[c],
    generates deterministic register counter-PRNG rnd in [0, 1), executes exact bink_step_torch:
        lat_new = clamp(lat + floor(rnd + u * (-a / rms)), -127, 127)
    writes lat_i8 AND synchronously repacks 1-bit sign bits into w_bits_u32 via 1-cycle
    warp vote.sync.ballot.b32 (zero separate packing pass, zero u/rand_like/lat_f32 tensors!).
    """
    params = """ .param .u64 p_lat,
 .param .u64 p_g,
 .param .u64 p_rinv,
 .param .u64 p_cinv,
 .param .u64 p_wbits,
 .param .f32 p_neg_lr_over_rms,
 .param .u32 p_seed,
 .param .u32 p_rows,
 .param .u32 p_nw"""

    return ptx_header(entry, params) + """ .reg .u64 %lat_base, %g_base, %ri_base, %ci_base, %wb_base;
 .reg .u64 %lat_row, %g_row, %ci_ptr, %wb_row, %addr, %tmp64;
 .reg .u32 %rows, %nw, %n, %n_blks, %tidx, %lane, %warp, %cx, %r, %blk, %seed, %idx32, %hx, %mask;
 .reg .s32 %lat_s32, %new_s32;
 .reg .f32 %scale_step, %fr, %fc, %fg, %fu, %frnd, %flat, %fstep, %fnew;
 .reg .pred %p0, %p_pos, %p_lane0;

 ld.param.u64 %lat_base, [p_lat];
 ld.param.u64 %g_base, [p_g];
 ld.param.u64 %ri_base, [p_rinv];
 ld.param.u64 %ci_base, [p_cinv];
 ld.param.u64 %wb_base, [p_wbits];
 ld.param.f32 %scale_step, [p_neg_lr_over_rms];
 ld.param.u32 %seed, [p_seed];
 ld.param.u32 %rows, [p_rows];
 ld.param.u32 %nw, [p_nw];

 mov.u32 %tidx, %tid.x;
 and.b32 %lane, %tidx, 31;
 shr.u32 %warp, %tidx, 5;
 mov.u32 %cx, %ctaid.x;
 mad.lo.u32 %r, %cx, 8, %warp;
 setp.ge.u32 %p0, %r, %rows;
 @%p0 bra EXIT;

 shl.b32 %n, %nw, 6;
 shl.b32 %n_blks, %nw, 1;
 setp.eq.u32 %p_lane0, %lane, 0;

 // Fold neg_lr_over_rms into r_inv[r] once per warp!
 cvt.u64.u32 %tmp64, %r;
 shl.b64 %tmp64, %tmp64, 2;
 add.u64 %addr, %ri_base, %tmp64;
 ld.global.f32 %fr, [%addr];
 mul.rn.f32 %fr, %fr, %scale_step;

 mul.wide.u32 %tmp64, %r, %n;
 cvt.u64.u32 %addr, %lane;
 add.u64 %tmp64, %tmp64, %addr;
 add.u64 %lat_row, %lat_base, %tmp64;
 shl.b64 %addr, %tmp64, 2;
 add.u64 %g_row, %g_base, %addr;

 cvt.u32.u64 %idx32, %tmp64;

 cvt.u64.u32 %tmp64, %lane;
 shl.b64 %tmp64, %tmp64, 2;
 add.u64 %ci_ptr, %ci_base, %tmp64;

 mul.wide.u32 %tmp64, %r, %n_blks;
 shl.b64 %tmp64, %tmp64, 2;
 add.u64 %wb_row, %wb_base, %tmp64;

 mov.u32 %blk, 0;

LOOP:
 setp.ge.u32 %p0, %blk, %n_blks;
 @%p0 bra EXIT;

 ld.global.s8 %lat_s32, [%lat_row];
 ld.global.f32 %fg, [%g_row];
 ld.global.f32 %fc, [%ci_ptr];

 // Deterministic Murmur3-32 counter PRNG in [0, 1) (24-bit mantissa exact)
 xor.b32 %hx, %idx32, %seed;
 shr.u32 %mask, %hx, 16;
 xor.b32 %hx, %hx, %mask;
 mul.lo.u32 %hx, %hx, 0x85ebca6b;
 shr.u32 %mask, %hx, 13;
 xor.b32 %hx, %hx, %mask;
 mul.lo.u32 %hx, %hx, 0xc2b2ae35;
 shr.u32 %mask, %hx, 16;
 xor.b32 %hx, %hx, %mask;
 shr.u32 %hx, %hx, 8;
 cvt.rn.f32.u32 %frnd, %hx;
 mul.rn.f32 %frnd, %frnd, 0f33800000; // 2^-24 = 5.960464477539063e-8

 // u * (-a/rms) = (g * (r_inv * (-a/rms))) * c_inv
 mul.rn.f32 %fu, %fg, %fr;
 mul.rn.f32 %fu, %fu, %fc;

 // floor(rnd + u*(-a/rms))
 add.rn.f32 %fstep, %frnd, %fu;
 cvt.rmi.f32.f32 %fstep, %fstep;

 // clamp(lat + delta, -127, 127)
 cvt.rn.f32.s32 %flat, %lat_s32;
 add.rn.f32 %fnew, %flat, %fstep;
 max.f32 %fnew, %fnew, 0fc2fe0000; // -127.0f
 min.f32 %fnew, %fnew, 0f42fe0000; // +127.0f
 cvt.rni.s32.f32 %new_s32, %fnew;
 st.global.s8 [%lat_row], %new_s32;

 // 1-cycle warp-ballot repack of updated 1-bit sign (new_s32 >= 0 -> bit=1)
 setp.ge.s32 %p_pos, %new_s32, 0;
 vote.sync.ballot.b32 %mask, %p_pos, 0xffffffff;
 @%p_lane0 st.global.u32 [%wb_row], %mask;

 add.u64 %lat_row, %lat_row, 32;
 add.u64 %g_row, %g_row, 128;
 add.u64 %ci_ptr, %ci_ptr, 128;
 add.u64 %wb_row, %wb_row, 4;
 add.u32 %idx32, %idx32, 32;
 add.u32 %blk, %blk, 1;
 bra LOOP;

EXIT:
 ret;
}
"""


def gen_fused_col_sq_mean(entry: str) -> str:
    """Zero-allocation column second-moment reduction C[c] = (1/rows) * sum_r g[r, c]^2.
    Eliminates g.square().mean(0) 1.07 GB temporary allocation in TernLinear.update!
    256 threads/CTA, grid.x = ceil(n / 256). Each thread loops over rows with coalesced stride n.
    """
    params = """ .param .u64 p_g,
 .param .u64 p_col_sq,
 .param .u32 p_rows,
 .param .u32 p_n"""

    return ptx_header(entry, params) + """ .reg .u64 %g_base, %csq_base, %ptr, %stride, %tmp64;
 .reg .u32 %rows, %n, %cx, %tidx, %c, %r;
 .reg .f32 %fg, %acc, %frows;
 .reg .pred %p0;

 ld.param.u64 %g_base, [p_g];
 ld.param.u64 %csq_base, [p_col_sq];
 ld.param.u32 %rows, [p_rows];
 ld.param.u32 %n, [p_n];

 mov.u32 %cx, %ctaid.x;
 mov.u32 %tidx, %tid.x;
 mad.lo.u32 %c, %cx, 256, %tidx;
 setp.ge.u32 %p0, %c, %n;
 @%p0 bra EXIT;

 cvt.u64.u32 %tmp64, %c;
 shl.b64 %tmp64, %tmp64, 2;
 add.u64 %ptr, %g_base, %tmp64;

 cvt.u64.u32 %stride, %n;
 shl.b64 %stride, %stride, 2;

 mov.f32 %acc, 0f00000000;
 mov.u32 %r, 0;

LOOP:
 setp.ge.u32 %p0, %r, %rows;
 @%p0 bra DONE;
 ld.global.f32 %fg, [%ptr];
 fma.rn.f32 %acc, %fg, %fg, %acc;
 add.u64 %ptr, %ptr, %stride;
 add.u32 %r, %r, 1;
 bra LOOP;

DONE:
 cvt.rn.f32.u32 %frows, %rows;
 div.rn.f32 %acc, %acc, %frows;
 add.u64 %ptr, %csq_base, %tmp64;
 st.global.f32 [%ptr], %acc;

EXIT:
 ret;
}
"""


def gen_ba8_decode_nobar_v4(entry: str, rows_per_warp: int) -> str:
    """Zero-SMEM, zero-barrier, L1-cached U + 128-bit LDG.E.128 (v4.u32) binary_a8 decode kernel.
    Optimized for N=1 single-token decode and small tile counts (no bar.sync stalls, <=40 regs,
    100% SM75 occupancy). Uses 128-bit loads for paired u64 words (2*j < nw_even) + exact u64 tail.
    """
    R = rows_per_warp
    rows_per_cta = 8 * R
    params = """ .param .u64 p_w,
 .param .u64 p_rp,
 .param .u64 p_u,
 .param .u64 p_qs,
 .param .u64 p_sc,
 .param .u64 p_out,
 .param .u32 p_rows,
 .param .u32 p_nw,
 .param .u32 p_N"""

    decl_w = "\n".join(
        f" .reg .u32 %w{k}_0, %w{k}_1, %w{k}_2, %w{k}_3, %acc{k}, %r{k}; .reg .pred %pr{k}; .reg .u64 %wp{k};"
        for k in range(R)
    )
    init_rows = []
    for k in range(R):
        init_rows.append(f" add.u32 %r{k}, %rbase, {k};")
        init_rows.append(f" setp.lt.u32 %pr{k}, %r{k}, %rows;")
        init_rows.append(f" mul.wide.u32 %tmp64, %r{k}, %nw;")
        init_rows.append(f" shl.b64 %tmp64, %tmp64, 3;")
        init_rows.append(f" add.u64 %wp{k}, %w_base, %tmp64;")
        init_rows.append(f" mov.u32 %acc{k}, 0;")

    # Early exit if warp's first row >= rows (safe because ZERO bar.sync in this kernel!)
    load_w_v4 = []
    for k in range(R):
        load_w_v4.append(f" mov.u32 %w{k}_0, 0; mov.u32 %w{k}_1, 0; mov.u32 %w{k}_2, 0; mov.u32 %w{k}_3, 0;")
        load_w_v4.append(f" @%pr{k} add.u64 %addr, %wp{k}, %j_bytes;")
        load_w_v4.append(f" @%pr{k} ld.global.nc.v4.u32 {{%w{k}_0, %w{k}_1, %w{k}_2, %w{k}_3}}, [%addr];")

    comp_v4 = []
    for b in range(8):
        if b == 0:
            comp_v4.append(" add.u64 %uaddr, %u_tok_base, %j_bytes;")
        else:
            comp_v4.append(" add.u64 %uaddr, %uaddr, %nw_bytes;")
        comp_v4.append(" ld.global.nc.v4.u32 {%u0, %u1, %u2, %u3}, [%uaddr];")
        for k in range(R):
            comp_v4.append(f" and.b32 %t0, %w{k}_0, %u0; popc.b32 %c0, %t0;")
            comp_v4.append(f" and.b32 %t1, %w{k}_1, %u1; popc.b32 %c1, %t1;")
            comp_v4.append(f" add.u32 %c0, %c0, %c1;")
            comp_v4.append(f" and.b32 %t0, %w{k}_2, %u2; popc.b32 %c1, %t0;")
            comp_v4.append(f" add.u32 %c0, %c0, %c1;")
            comp_v4.append(f" and.b32 %t1, %w{k}_3, %u3; popc.b32 %c1, %t1;")
            comp_v4.append(f" add.u32 %c0, %c0, %c1;")
            if b == 0:
                comp_v4.append(f" add.u32 %acc{k}, %acc{k}, %c0;")
            else:
                comp_v4.append(f" mad.lo.u32 %acc{k}, %c0, {1 << b}, %acc{k};")

    # Scalar u64 tail (for odd nw, lane 0 handles the final j = nw - 1 word)
    load_w_tail = []
    for k in range(R):
        load_w_tail.append(f" mov.u32 %w{k}_0, 0; mov.u32 %w{k}_1, 0;")
        load_w_tail.append(f" @%pr{k} add.u64 %addr, %wp{k}, %j_bytes;")
        load_w_tail.append(f" @%pr{k} ld.global.nc.v2.u32 {{%w{k}_0, %w{k}_1}}, [%addr];")

    comp_tail = []
    for b in range(8):
        if b == 0:
            comp_tail.append(" add.u64 %uaddr, %u_tok_base, %j_bytes;")
        else:
            comp_tail.append(" add.u64 %uaddr, %uaddr, %nw_bytes;")
        comp_tail.append(" ld.global.nc.v2.u32 {%u0, %u1}, [%uaddr];")
        for k in range(R):
            comp_tail.append(f" and.b32 %t0, %w{k}_0, %u0; popc.b32 %c0, %t0;")
            comp_tail.append(f" and.b32 %t1, %w{k}_1, %u1; popc.b32 %c1, %t1;")
            comp_tail.append(f" add.u32 %c0, %c0, %c1;")
            if b == 0:
                comp_tail.append(f" add.u32 %acc{k}, %acc{k}, %c0;")
            else:
                comp_tail.append(f" mad.lo.u32 %acc{k}, %c0, {1 << b}, %acc{k};")

    shfl_block = []
    for k in range(R):
        for d in (16, 8, 4, 2, 1):
            shfl_block.append(f" shfl.sync.down.b32 %t0, %acc{k}, {d}, 31, 0xffffffff;")
            shfl_block.append(f" add.u32 %acc{k}, %acc{k}, %t0;")

    epi_block = []
    for k in range(R):
        epi_block.append(f" @!%pr{k} bra SKIP_O_{k};")
        epi_block.append(f" cvt.u64.u32 %s64, %acc{k}; shl.b64 %s64, %s64, 1;")
        epi_block.append(f" cvt.u64.u32 %tmp64, %r{k}; shl.b64 %tmp64, %tmp64, 3;")
        epi_block.append(f" add.u64 %addr, %rp_base, %tmp64; ld.global.s64 %rpv, [%addr]; shl.b64 %rpv, %rpv, 8;")
        epi_block.append(f" sub.s64 %dot, %s64, %qsv; sub.s64 %dot, %dot, %rpv;")
        epi_block.append(f" cvt.rn.f32.s64 %fdot, %dot; mul.rn.f32 %fy, %fsc, %fdot;")
        epi_block.append(f" cvt.u64.u32 %tmp64, %r{k}; add.u64 %tmp64, %out_row_base, %tmp64;")
        epi_block.append(f" shl.b64 %tmp64, %tmp64, 2; add.u64 %addr, %out_base, %tmp64;")
        epi_block.append(f" st.global.f32 [%addr], %fy;")
        epi_block.append(f"SKIP_O_{k}:")

    return ptx_header(entry, params) + f""" .reg .u64 %w_base, %rp_base, %u_base, %qs_base, %sc_base, %out_base;
 .reg .u64 %tmp64, %addr, %uaddr, %u_tok_base, %nw_bytes, %j_bytes, %s64, %rpv, %qsv, %dot, %out_row_base;
 .reg .u32 %rows, %nw, %nw_even, %N, %tidx, %lane, %warp, %cx, %t, %rbase, %j;
 .reg .u32 %u0, %u1, %u2, %u3, %t0, %t1, %c0, %c1;
 .reg .f32 %fdot, %fsc, %fy;
 .reg .pred %p0, %p_lane0;
{decl_w}

 ld.param.u64 %w_base, [p_w];
 ld.param.u64 %rp_base, [p_rp];
 ld.param.u64 %u_base, [p_u];
 ld.param.u64 %qs_base, [p_qs];
 ld.param.u64 %sc_base, [p_sc];
 ld.param.u64 %out_base, [p_out];
 ld.param.u32 %rows, [p_rows];
 ld.param.u32 %nw, [p_nw];
 ld.param.u32 %N, [p_N];

 mov.u32 %t, %ctaid.y;
 setp.ge.u32 %p0, %t, %N;
 @%p0 bra EXIT;

 mov.u32 %tidx, %tid.x;
 and.b32 %lane, %tidx, 31;
 shr.u32 %warp, %tidx, 5;
 mov.u32 %cx, %ctaid.x;

 mul.lo.u32 %rbase, %cx, {rows_per_cta};
 mad.lo.u32 %rbase, %warp, {R}, %rbase;
 setp.ge.u32 %p0, %rbase, %rows;
 @%p0 bra EXIT;
{chr(10).join(init_rows)}

 // U base for token t, bitplane 0: u_base + (t * 8 * nw) * 8
 shl.b32 %t0, %t, 3;
 mul.wide.u32 %tmp64, %t0, %nw;
 shl.b64 %tmp64, %tmp64, 3;
 add.u64 %u_tok_base, %u_base, %tmp64;

 cvt.u64.u32 %nw_bytes, %nw;
 shl.b64 %nw_bytes, %nw_bytes, 3;

 // If nw is odd, row stride nw*8 is 8-byte aligned (not 16-byte) -> exact 64-bit v2.u32 loop.
 // If nw is even (all real models: d=512..32768), nw*8 is 16-byte aligned -> 128-bit LDG.E.128!
 and.b32 %t0, %nw, 1;
 setp.ne.u32 %p0, %t0, 0;
 @%p0 bra ODD_LOOP_INIT;

 // Vectorized 128-bit (2x u64) loop over j = 2*lane, 2*lane+64, ... < nw
 shl.b32 %j, %lane, 1;

V4_LOOP:
 setp.ge.u32 %p0, %j, %nw;
 @%p0 bra REDUCE;
 cvt.u64.u32 %j_bytes, %j;
 shl.b64 %j_bytes, %j_bytes, 3;
{chr(10).join(load_w_v4)}
{chr(10).join(comp_v4)}
 add.u32 %j, %j, 64;
 bra V4_LOOP;

ODD_LOOP_INIT:
 mov.u32 %j, %lane;
ODD_LOOP:
 setp.ge.u32 %p0, %j, %nw;
 @%p0 bra REDUCE;
 cvt.u64.u32 %j_bytes, %j;
 shl.b64 %j_bytes, %j_bytes, 3;
{chr(10).join(load_w_tail)}
{chr(10).join(comp_tail)}
 add.u32 %j, %j, 32;
 bra ODD_LOOP;

REDUCE:
{chr(10).join(shfl_block)}
 setp.eq.u32 %p_lane0, %lane, 0;
 @!%p_lane0 bra EXIT;

 cvt.u64.u32 %tmp64, %t; shl.b64 %tmp64, %tmp64, 3;
 add.u64 %addr, %qs_base, %tmp64; ld.global.s64 %qsv, [%addr];

 cvt.u64.u32 %tmp64, %t; shl.b64 %tmp64, %tmp64, 2;
 add.u64 %addr, %sc_base, %tmp64; ld.global.f32 %fsc, [%addr];

 mul.wide.u32 %out_row_base, %t, %rows;
{chr(10).join(epi_block)}

EXIT:
 ret;
}}
"""


CANDIDATES = [
    (0, "k0_ba8_smem_r4", "infer_ba8", "rattle_k0_ba8_smem_r4", 32, 1, 256, 2048, 64, lambda: gen_ba8_smem_multi_row("rattle_k0_ba8_smem_r4", 4, False)),
    (1, "k1_ba8_smem_r8", "infer_ba8", "rattle_k1_ba8_smem_r8", 64, 1, 256, 2048, None, lambda: gen_ba8_smem_multi_row("rattle_k1_ba8_smem_r8", 8, False)),
    (2, "k2_ba8_batch_t4_r4", "infer_ba8", "rattle_k2_ba8_batch_t4_r4", 32, 4, 256, 8192, 64, lambda: gen_ba8_batched("rattle_k2_ba8_batch_t4_r4", 4, 4)),
    (3, "k3_ba8_batch_t8_r2", "infer_ba8", "rattle_k3_ba8_batch_t8_r2", 16, 8, 256, 16384, 64, lambda: gen_ba8_batched("rattle_k3_ba8_batch_t8_r2", 8, 2)),
    (4, "k4_ba8_smem_r4_fused", "infer_ba8_fused", "rattle_k4_ba8_smem_r4_fused", 32, 1, 256, 2048, 64, lambda: gen_ba8_smem_multi_row("rattle_k4_ba8_smem_r4_fused", 4, True)),
    (5, "k5_unpack_symlog4_fp16", "train_unpack", "rattle_k5_unpack_symlog4_fp16", 2048, 1, 256, 0, None, lambda: gen_unpack_symlog4_fp16("rattle_k5_unpack_symlog4_fp16")),
    (6, "k6_unpack_1bit_fp16", "train_unpack", "rattle_k6_unpack_1bit_fp16", 2048, 1, 256, 0, None, lambda: gen_unpack_1bit_fp16("rattle_k6_unpack_1bit_fp16")),
    (7, "k7_fused_bwd_scale_stats", "train_bwd", "rattle_k7_fused_bwd_scale_stats", 8, 1, 256, 0, None, lambda: gen_fused_bwd_scale_stats("rattle_k7_fused_bwd_scale_stats")),
    (8, "k8_fused_usq_norm", "train_opt", "rattle_k8_fused_usq_norm", 8, 1, 256, 0, None, lambda: gen_fused_usq_norm("rattle_k8_fused_usq_norm")),
    (9, "k9_fused_bink_step_pack", "train_opt", "rattle_k9_fused_bink_step_pack", 8, 1, 256, 0, None, lambda: gen_fused_bink_step_pack("rattle_k9_fused_bink_step_pack")),
    (10, "k10_fused_col_sq_mean", "train_opt", "rattle_k10_fused_col_sq_mean", 256, 1, 256, 0, None, lambda: gen_fused_col_sq_mean("rattle_k10_fused_col_sq_mean")),
    (11, "k11_ba8_decode_nobar_r2_v4", "infer_ba8", "rattle_k11_ba8_decode_nobar_r2_v4", 16, 1, 256, 0, 64, lambda: gen_ba8_decode_nobar_v4("rattle_k11_ba8_decode_nobar_r2_v4", 2)),
    (12, "k12_ba8_decode_nobar_r1_v4", "infer_ba8", "rattle_k12_ba8_decode_nobar_r1_v4", 8, 1, 256, 0, 64, lambda: gen_ba8_decode_nobar_v4("rattle_k12_ba8_decode_nobar_r1_v4", 1)),
]


def parse_ptxas_stats(log: str):
    regs = 0
    smem = 0
    spills = 0
    m = re.search(r"Used\s+(\d+)\s+registers", log)
    if m:
        regs = int(m.group(1))
    m = re.search(r"(\d+)\s+bytes\s+smem", log)
    if m:
        smem = int(m.group(1))
    for m in re.finditer(r"(\d+)\s+bytes\s+spill\s+(stores|loads)", log):
        spills += int(m.group(1))
    return regs, smem, spills


def assemble_one(kid, name, kind, entry, tile_rows, tile_toks, threads, expected_smem, maxregs, gen_fn):
    ptx = gen_fn()
    assert "%ctaid.z" not in ptx, f"Forbidden %ctaid.z in {name}"
    p_ptx = WORK / f"{name}.ptx"
    p_cub = WORK / f"{name}.cubin"
    p_ptx.write_text(ptx)
    cmd = ["/usr/local/cuda/bin/ptxas", "-arch=sm_75", "-O3", "-v"]
    if maxregs is not None:
        cmd.append(f"--maxrregcount={maxregs}")
    cmd += [str(p_ptx), "-o", str(p_cub)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    ptxas_log = (res.stdout + "\n" + res.stderr).strip()
    if res.returncode != 0:
        raise RuntimeError(f"ptxas failed on {name}:\n{ptxas_log}")
    regs, smem, spills = parse_ptxas_stats(ptxas_log)
    assert spills == 0, f"Register spill in {name} (spills={spills}):\n{ptxas_log}"
    dis = subprocess.check_output(["/usr/local/cuda/bin/nvdisasm", "-hex", str(p_cub)], text=True)
    (WORK / f"{name}.sass").write_text(dis)
    (WORK / f"{name}.ptxas.log").write_text(ptxas_log + "\n")

    cub = p_cub.read_bytes()
    e_shoff = int.from_bytes(cub[40:48], "little")
    e_shent = int.from_bytes(cub[58:60], "little")
    e_shnum = int.from_bytes(cub[60:62], "little")
    e_str = int.from_bytes(cub[62:64], "little")
    sh = cub[e_shoff + e_str * e_shent : e_shoff + (e_str + 1) * e_shent]
    shstr = cub[
        int.from_bytes(sh[24:32], "little") : int.from_bytes(sh[24:32], "little") + int.from_bytes(sh[32:40], "little")
    ]
    toff = tsz = None
    for i in range(e_shnum):
        h = cub[e_shoff + i * e_shent : e_shoff + (i + 1) * e_shent]
        nm = int.from_bytes(h[0:4], "little")
        sn = shstr[nm : shstr.index(0, nm)].decode()
        if sn == f".text.{entry}":
            toff = int.from_bytes(h[24:32], "little")
            tsz = int.from_bytes(h[32:40], "little")
            break
    assert toff is not None and 0 < tsz <= 65536 and tsz % 16 == 0, f"Bad text section {name}: off={toff} sz={tsz}"
    text_bytes = cub[toff : toff + tsz]
    sc = bytearray(cub)
    sc[toff : toff + tsz] = bytes(tsz)
    slots = [
        [int.from_bytes(text_bytes[k : k + 8], "little"), int.from_bytes(text_bytes[k + 8 : k + 16], "little")]
        for k in range(0, tsz, 16)
    ]
    bar_slots = []
    for line in dis.splitlines():
        m = re.match(r"\s*/\*([0-9a-fA-F]+)\*/\s+(.*)", line)
        if m and "BAR.SYNC" in m.group(2):
            bar_slots.append(int(m.group(1), 16) // 16)
    return {
        "id": kid, "name": name, "kind": kind, "entry": entry,
        "tile_rows": tile_rows, "tile_toks": tile_toks, "threads": threads,
        "regs": regs, "smem_bytes": smem, "expected_smem": expected_smem, "spills": spills,
        "ptxas_info": " | ".join(l.strip() for l in ptxas_log.splitlines() if "Used" in l or "spill" in l or "smem" in l),
        "cubin_bytes": len(cub), "cubin_sha256": hashlib.sha256(cub).hexdigest(),
        "text_offset": toff, "text_bytes": tsz, "n_slots": len(slots),
        "text_sha256": hashlib.sha256(text_bytes).hexdigest(),
        "scaffold_sha256": hashlib.sha256(sc).hexdigest(),
        "scaffold_hex": sc.hex(),
        "slots": slots,
        "bar_sync_slots": bar_slots,
    }


def main():
    ptxas_sha = hashlib.sha256(Path("/usr/local/cuda/bin/ptxas").read_bytes()).hexdigest()
    nvdis_sha = hashlib.sha256(Path("/usr/local/cuda/bin/nvdisasm").read_bytes()).hexdigest()
    kernels = []
    total_slots = 0
    for c in CANDIDATES:
        info = assemble_one(*c)
        kernels.append(info)
        total_slots += info["n_slots"]
        print(
            f"[OK] id={info['id']:2d} {info['name']:26s} regs={info['regs']:2d} smem={info['smem_bytes']:5d}B "
            f"spills={info['spills']} slots={info['n_slots']:4d} ({info['text_bytes']:5d}B) "
            f"bars={info['bar_sync_slots']} cubin={info['cubin_sha256'][:12]}",
            flush=True,
        )
    out = {
        "schema": "rattle-905b-loop-gpu-specs-v1",
        "ptxas_sha256": ptxas_sha,
        "nvdisasm_sha256": nvdis_sha,
        "total_slots": total_slots,
        "max_text_bytes": max(k["text_bytes"] for k in kernels),
        "kernels": kernels,
    }
    (WORK / "extracted_905b_specs.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"TOTAL_KERNELS={len(kernels)} TOTAL_SLOTS={total_slots} MAX_TEXT_BYTES={out['max_text_bytes']}")


if __name__ == "__main__":
    main()
