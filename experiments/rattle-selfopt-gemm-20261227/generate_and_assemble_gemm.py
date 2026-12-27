#!/usr/bin/env python3
"""Generate and offline-assemble 9 sm_75 direct-SASS GEMM candidate kernels (NO GPU execution).

Uses 2D grid (gx, gy * B, 1) with exact Barrett magic-reciprocal batch decomposition
(zero %ctaid.z -> zero EIATTR_CTAIDZ_USED -> 100% compatible with Rattle cubin_check TCB).
All arithmetic is IEEE-754 FP32 (fma.rn.f32). Zero register spills enforced.
Supports arbitrary positive (B, M, K, N) with B*M*K, B*K*N, B*M*N <= 2^24.
"""
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

WORK = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
WORK.mkdir(parents=True, exist_ok=True)

UNIFORM_PARAMS = """ .param .u64 p_a, .param .u64 p_b, .param .u64 p_c,
 .param .u32 p_batch, .param .u32 p_m, .param .u32 p_k, .param .u32 p_n,
 .param .u32 p_a_sb, .param .u32 p_a_sr, .param .u32 p_a_sk,
 .param .u32 p_b_sb, .param .u32 p_b_sk, .param .u32 p_b_sc,
 .param .u32 p_c_sb, .param .u32 p_c_sr,
 .param .u32 p_gy, .param .u32 p_gy_magic"""

BATCH_DECODE_SNIPPET = """ ld.param.u32 %gy, [p_gy];
 ld.param.u32 %gy_magic, [p_gy_magic];
 setp.eq.u32 %p0, %gy, 0; @%p0 bra EXIT;
 mov.u32 %cy, %ctaid.y;
 setp.eq.u32 %p0, %gy, 1;
 @!%p0 bra BATCH_DIV;
 mov.u32 %cz, %cy;
 mov.u32 %cy, 0;
 bra BATCH_DONE;
BATCH_DIV:
 mul.hi.u32 %cz, %cy, %gy_magic;
 mul.lo.u32 %btmp, %cz, %gy;
 sub.u32 %cy, %cy, %btmp;
BATCH_ADJ:
 setp.lt.u32 %p0, %cy, %gy;
 @%p0 bra BATCH_DONE;
 sub.u32 %cy, %cy, %gy;
 add.u32 %cz, %cz, 1;
 bra BATCH_ADJ;
BATCH_DONE:
 setp.ge.u32 %p0, %cz, %batch; @%p0 bra EXIT;"""


def gen_scalar_strided(entry: str, bx: int, by: int, unroll: int) -> str:
    if unroll == 1:
        loop_body = """ mov.f32 %acc, 0f00000000;
 mov.u32 %t, 0;
LOOP:
 ld.global.f32 %av, [%pa];
 ld.global.f32 %bv, [%pb];
 fma.rn.f32 %acc, %av, %bv, %acc;
 add.u64 %pa, %pa, %sa;
 add.u64 %pb, %pb, %sb;
 add.u32 %t, %t, 1;
 setp.lt.u32 %p0, %t, %k;
 @%p0 bra LOOP;"""
    else:
        assert unroll == 4
        loop_body = """ mov.f32 %acc, 0f00000000;
 mov.u32 %t, 0;
 and.b32 %rem, %k, 3;
 sub.u32 %kmain, %k, %rem;
 setp.eq.u32 %p0, %kmain, 0;
 @%p0 bra TAIL_CHK;
LOOP4:
 ld.global.f32 %av0, [%pa]; ld.global.f32 %bv0, [%pb];
 add.u64 %pa, %pa, %sa; add.u64 %pb, %pb, %sb;
 fma.rn.f32 %acc, %av0, %bv0, %acc;
 ld.global.f32 %av1, [%pa]; ld.global.f32 %bv1, [%pb];
 add.u64 %pa, %pa, %sa; add.u64 %pb, %pb, %sb;
 fma.rn.f32 %acc, %av1, %bv1, %acc;
 ld.global.f32 %av0, [%pa]; ld.global.f32 %bv0, [%pb];
 add.u64 %pa, %pa, %sa; add.u64 %pb, %pb, %sb;
 fma.rn.f32 %acc, %av0, %bv0, %acc;
 ld.global.f32 %av1, [%pa]; ld.global.f32 %bv1, [%pb];
 add.u64 %pa, %pa, %sa; add.u64 %pb, %pb, %sb;
 fma.rn.f32 %acc, %av1, %bv1, %acc;
 add.u32 %t, %t, 4;
 setp.lt.u32 %p0, %t, %kmain;
 @%p0 bra LOOP4;
TAIL_CHK:
 setp.ge.u32 %p0, %t, %k;
 @%p0 bra STORE;
TAIL:
 ld.global.f32 %av0, [%pa]; ld.global.f32 %bv0, [%pb];
 fma.rn.f32 %acc, %av0, %bv0, %acc;
 add.u64 %pa, %pa, %sa; add.u64 %pb, %pb, %sb;
 add.u32 %t, %t, 1;
 setp.lt.u32 %p0, %t, %k;
 @%p0 bra TAIL;"""

    extra_regs = ".reg .u32 %rem, %kmain;\n .reg .f32 %av0, %bv0, %av1, %bv1;" if unroll == 4 else ".reg .f32 %av, %bv;"
    return f""".version 8.0
.target sm_75
.address_size 64
.visible .entry {entry}(
{UNIFORM_PARAMS}
)
.reqntid {bx}, {by}, 1
{{
 .reg .u32 %tx, %ty, %cx, %cy, %cz, %gy, %gy_magic, %btmp, %batch, %m, %k, %n;
 .reg .u32 %a_sb, %a_sr, %a_sk, %b_sb, %b_sk, %b_sc, %c_sb, %c_sr;
 .reg .u32 %row, %col, %t, %ao, %bo, %co;
 .reg .u64 %pa, %pb, %pc, %sa, %sb, %off64;
 .reg .f32 %acc;
 {extra_regs}
 .reg .pred %p0, %p1;

 ld.param.u32 %batch, [p_batch];
 ld.param.u32 %m, [p_m];
 ld.param.u32 %k, [p_k];
 ld.param.u32 %n, [p_n];
 setp.eq.u32 %p0, %batch, 0; @%p0 bra EXIT;
 setp.eq.u32 %p0, %m, 0; @%p0 bra EXIT;
 setp.eq.u32 %p0, %k, 0; @%p0 bra EXIT;
 setp.eq.u32 %p0, %n, 0; @%p0 bra EXIT;

{BATCH_DECODE_SNIPPET}
 mov.u32 %tx, %tid.x; mov.u32 %cx, %ctaid.x;
 mad.lo.u32 %col, %cx, {bx}, %tx;
 setp.ge.u32 %p0, %col, %n; @%p0 bra EXIT;
 mov.u32 %ty, %tid.y;
 mad.lo.u32 %row, %cy, {by}, %ty;
 setp.ge.u32 %p0, %row, %m; @%p0 bra EXIT;

 ld.param.u64 %pa, [p_a]; ld.param.u64 %pb, [p_b]; ld.param.u64 %pc, [p_c];
 ld.param.u32 %a_sb, [p_a_sb]; ld.param.u32 %a_sr, [p_a_sr]; ld.param.u32 %a_sk, [p_a_sk];
 ld.param.u32 %b_sb, [p_b_sb]; ld.param.u32 %b_sk, [p_b_sk]; ld.param.u32 %b_sc, [p_b_sc];
 ld.param.u32 %c_sb, [p_c_sb]; ld.param.u32 %c_sr, [p_c_sr];

 mul.lo.u32 %ao, %cz, %a_sb; mad.lo.u32 %ao, %row, %a_sr, %ao;
 mul.wide.u32 %off64, %ao, 4; add.u64 %pa, %pa, %off64;
 mul.lo.u32 %bo, %cz, %b_sb; mad.lo.u32 %bo, %col, %b_sc, %bo;
 mul.wide.u32 %off64, %bo, 4; add.u64 %pb, %pb, %off64;
 mul.lo.u32 %co, %cz, %c_sb; mad.lo.u32 %co, %row, %c_sr, %co; add.u32 %co, %co, %col;
 mul.wide.u32 %off64, %co, 4; add.u64 %pc, %pc, %off64;

 mul.wide.u32 %sa, %a_sk, 4;
 mul.wide.u32 %sb, %b_sk, 4;

{loop_body}
STORE:
 st.global.f32 [%pc], %acc;
EXIT:
 ret;
}}
"""


def gen_fused_bwd_scalar(entry: str, bx: int, by: int) -> str:
    """Single-launch fused dual-output backward: computes dA = dC @ B^T AND dB = A^T @ dC."""
    return f""".version 8.0
.target sm_75
.address_size 64
.visible .entry {entry}(
 .param .u64 p_a, .param .u64 p_b, .param .u64 p_dc, .param .u64 p_da, .param .u64 p_db,
 .param .u32 p_batch, .param .u32 p_m, .param .u32 p_k, .param .u32 p_n,
 .param .u32 p_gy_da, .param .u32 p_gy, .param .u32 p_gy_magic
)
.reqntid {bx}, {by}, 1
{{
 .reg .u32 %tx, %ty, %cx, %cy, %cz, %gy, %gy_magic, %btmp, %batch, %m, %k, %n, %gy_da;
 .reg .u32 %row, %col, %t, %klen, %kmain, %rem, %o1, %o2, %oo, %mn, %kn, %mk, %cy2;
 .reg .u64 %p1, %p2, %po, %s1, %s2, %off64;
 .reg .f32 %acc, %v1, %v2, %v3, %v4;
 .reg .pred %p0, %is_da;

 ld.param.u32 %batch, [p_batch];
 ld.param.u32 %m, [p_m];
 ld.param.u32 %k, [p_k];
 ld.param.u32 %n, [p_n];
 ld.param.u32 %gy_da, [p_gy_da];
 setp.eq.u32 %p0, %batch, 0; @%p0 bra EXIT;
 setp.eq.u32 %p0, %m, 0; @%p0 bra EXIT;
 setp.eq.u32 %p0, %k, 0; @%p0 bra EXIT;
 setp.eq.u32 %p0, %n, 0; @%p0 bra EXIT;

{BATCH_DECODE_SNIPPET}
 mov.u32 %tx, %tid.x; mov.u32 %cx, %ctaid.x;
 mov.u32 %ty, %tid.y;
 mul.lo.u32 %mn, %m, %n;
 mul.lo.u32 %kn, %k, %n;
 mul.lo.u32 %mk, %m, %k;

 setp.lt.u32 %is_da, %cy, %gy_da;
 @!%is_da bra DO_DB;

 mad.lo.u32 %row, %cy, {by}, %ty;
 setp.ge.u32 %p0, %row, %m; @%p0 bra EXIT;
 mad.lo.u32 %col, %cx, {bx}, %tx;
 setp.ge.u32 %p0, %col, %k; @%p0 bra EXIT;

 ld.param.u64 %p1, [p_dc]; ld.param.u64 %p2, [p_b]; ld.param.u64 %po, [p_da];
 mul.lo.u32 %o1, %cz, %mn; mad.lo.u32 %o1, %row, %n, %o1;
 mul.wide.u32 %off64, %o1, 4; add.u64 %p1, %p1, %off64;
 mul.lo.u32 %o2, %cz, %kn; mad.lo.u32 %o2, %col, %n, %o2;
 mul.wide.u32 %off64, %o2, 4; add.u64 %p2, %p2, %off64;
 mul.lo.u32 %oo, %cz, %mk; mad.lo.u32 %oo, %row, %k, %oo; add.u32 %oo, %oo, %col;
 mul.wide.u32 %off64, %oo, 4; add.u64 %po, %po, %off64;
 mov.u64 %s1, 4;
 mov.u64 %s2, 4;
 mov.u32 %klen, %n;
 bra DOT_START;

DO_DB:
 sub.u32 %cy2, %cy, %gy_da;
 mad.lo.u32 %row, %cy2, {by}, %ty;
 setp.ge.u32 %p0, %row, %k; @%p0 bra EXIT;
 mad.lo.u32 %col, %cx, {bx}, %tx;
 setp.ge.u32 %p0, %col, %n; @%p0 bra EXIT;

 ld.param.u64 %p1, [p_a]; ld.param.u64 %p2, [p_dc]; ld.param.u64 %po, [p_db];
 mul.lo.u32 %o1, %cz, %mk; add.u32 %o1, %o1, %row;
 mul.wide.u32 %off64, %o1, 4; add.u64 %p1, %p1, %off64;
 mul.lo.u32 %o2, %cz, %mn; add.u32 %o2, %o2, %col;
 mul.wide.u32 %off64, %o2, 4; add.u64 %p2, %p2, %off64;
 mul.lo.u32 %oo, %cz, %kn; mad.lo.u32 %oo, %row, %n, %oo; add.u32 %oo, %oo, %col;
 mul.wide.u32 %off64, %oo, 4; add.u64 %po, %po, %off64;
 mul.wide.u32 %s1, %k, 4;
 mul.wide.u32 %s2, %n, 4;
 mov.u32 %klen, %m;

DOT_START:
 mov.f32 %acc, 0f00000000;
 mov.u32 %t, 0;
 and.b32 %rem, %klen, 3;
 sub.u32 %kmain, %klen, %rem;
 setp.eq.u32 %p0, %kmain, 0;
 @%p0 bra TAIL_CHK;
LOOP4:
 ld.global.f32 %v1, [%p1]; ld.global.f32 %v2, [%p2];
 add.u64 %p1, %p1, %s1; add.u64 %p2, %p2, %s2;
 fma.rn.f32 %acc, %v1, %v2, %acc;
 ld.global.f32 %v3, [%p1]; ld.global.f32 %v4, [%p2];
 add.u64 %p1, %p1, %s1; add.u64 %p2, %p2, %s2;
 fma.rn.f32 %acc, %v3, %v4, %acc;
 ld.global.f32 %v1, [%p1]; ld.global.f32 %v2, [%p2];
 add.u64 %p1, %p1, %s1; add.u64 %p2, %p2, %s2;
 fma.rn.f32 %acc, %v1, %v2, %acc;
 ld.global.f32 %v3, [%p1]; ld.global.f32 %v4, [%p2];
 add.u64 %p1, %p1, %s1; add.u64 %p2, %p2, %s2;
 fma.rn.f32 %acc, %v3, %v4, %acc;
 add.u32 %t, %t, 4;
 setp.lt.u32 %p0, %t, %kmain;
 @%p0 bra LOOP4;
TAIL_CHK:
 setp.ge.u32 %p0, %t, %klen;
 @%p0 bra STORE;
TAIL:
 ld.global.f32 %v1, [%p1]; ld.global.f32 %v2, [%p2];
 fma.rn.f32 %acc, %v1, %v2, %acc;
 add.u64 %p1, %p1, %s1; add.u64 %p2, %p2, %s2;
 add.u32 %t, %t, 1;
 setp.lt.u32 %p0, %t, %klen;
 @%p0 bra TAIL;
STORE:
 st.global.f32 [%po], %acc;
EXIT:
 ret;
}}
"""


def gen_smem_16x16x16(entry: str) -> str:
    """16x16x16 shared-memory tiled GEMM (As[16][17], Bs[16][17], 2176 B SMEM)."""
    fma_lines = []
    for t in range(16):
        a_off = t * 4
        b_off = t * 17 * 4
        fma_lines.append(
            f" ld.shared.f32 %av, [%sa_row + {a_off}];"
            f" ld.shared.f32 %bv, [%sb_col + {b_off}];"
            f" fma.rn.f32 %acc, %av, %bv, %acc;"
        )
    fmas = "\n".join(fma_lines)
    return f""".version 8.0
.target sm_75
.address_size 64
.visible .entry {entry}(
{UNIFORM_PARAMS}
)
.reqntid 16, 16, 1
{{
 .shared .align 4 .f32 sA[272];
 .shared .align 4 .f32 sB[272];
 .reg .u32 %tx, %ty, %cx, %cy, %cz, %gy, %gy_magic, %btmp, %batch, %m, %k, %n;
 .reg .u32 %a_sb, %a_sr, %a_sk, %b_sb, %b_sk, %b_sc, %c_sb, %c_sr;
 .reg .u32 %row, %col, %k0, %ka, %kb, %ao, %bo, %co;
 .reg .u32 %sa_base, %sb_base, %sa_w, %sb_w, %sa_row, %sb_col, %tmp;
 .reg .u64 %pa_base, %pb_base, %pc, %pa, %pb, %off64;
 .reg .f32 %acc, %av, %bv;
 .reg .pred %p0, %p1, %p_row, %p_col, %p_in;

 ld.param.u32 %batch, [p_batch];
 ld.param.u32 %m, [p_m];
 ld.param.u32 %k, [p_k];
 ld.param.u32 %n, [p_n];
 setp.eq.u32 %p0, %batch, 0; @%p0 bra EXIT;
 setp.eq.u32 %p0, %m, 0; @%p0 bra EXIT;
 setp.eq.u32 %p0, %k, 0; @%p0 bra EXIT;
 setp.eq.u32 %p0, %n, 0; @%p0 bra EXIT;

{BATCH_DECODE_SNIPPET}
 mov.u32 %tx, %tid.x; mov.u32 %cx, %ctaid.x;
 mov.u32 %ty, %tid.y;
 mad.lo.u32 %row, %cy, 16, %ty;
 mad.lo.u32 %col, %cx, 16, %tx;
 setp.lt.u32 %p_row, %row, %m;
 setp.lt.u32 %p_col, %col, %n;

 ld.param.u64 %pa_base, [p_a]; ld.param.u64 %pb_base, [p_b]; ld.param.u64 %pc, [p_c];
 ld.param.u32 %a_sb, [p_a_sb]; ld.param.u32 %a_sr, [p_a_sr]; ld.param.u32 %a_sk, [p_a_sk];
 ld.param.u32 %b_sb, [p_b_sb]; ld.param.u32 %b_sk, [p_b_sk]; ld.param.u32 %b_sc, [p_b_sc];
 ld.param.u32 %c_sb, [p_c_sb]; ld.param.u32 %c_sr, [p_c_sr];

 mul.lo.u32 %tmp, %cz, %a_sb; mul.wide.u32 %off64, %tmp, 4; add.u64 %pa_base, %pa_base, %off64;
 mul.lo.u32 %tmp, %cz, %b_sb; mul.wide.u32 %off64, %tmp, 4; add.u64 %pb_base, %pb_base, %off64;

 mov.u32 %sa_base, sA;
 mov.u32 %sb_base, sB;
 mad.lo.u32 %tmp, %ty, 17, %tx; shl.b32 %tmp, %tmp, 2;
 add.u32 %sa_w, %sa_base, %tmp;
 add.u32 %sb_w, %sb_base, %tmp;
 mul.lo.u32 %tmp, %ty, 68; add.u32 %sa_row, %sa_base, %tmp;
 shl.b32 %tmp, %tx, 2; add.u32 %sb_col, %sb_base, %tmp;

 mov.f32 %acc, 0f00000000;
 mov.u32 %k0, 0;
KLOOP:
 add.u32 %ka, %k0, %tx;
 setp.lt.u32 %p1, %ka, %k;
 and.pred %p_in, %p_row, %p1;
 mov.f32 %av, 0f00000000;
 @!%p_in bra SKIP_A;
 mul.lo.u32 %ao, %row, %a_sr; mad.lo.u32 %ao, %ka, %a_sk, %ao;
 mul.wide.u32 %off64, %ao, 4; add.u64 %pa, %pa_base, %off64;
 ld.global.f32 %av, [%pa];
SKIP_A:
 st.shared.f32 [%sa_w], %av;

 add.u32 %kb, %k0, %ty;
 setp.lt.u32 %p1, %kb, %k;
 and.pred %p_in, %p_col, %p1;
 mov.f32 %bv, 0f00000000;
 @!%p_in bra SKIP_B;
 mul.lo.u32 %bo, %kb, %b_sk; mad.lo.u32 %bo, %col, %b_sc, %bo;
 mul.wide.u32 %off64, %bo, 4; add.u64 %pb, %pb_base, %off64;
 ld.global.f32 %bv, [%pb];
SKIP_B:
 st.shared.f32 [%sb_w], %bv;

 bar.sync 0;
{fmas}
 bar.sync 0;
 add.u32 %k0, %k0, 16;
 setp.lt.u32 %p0, %k0, %k;
 @%p0 bra KLOOP;

 and.pred %p_in, %p_row, %p_col;
 @!%p_in bra EXIT;
 mul.lo.u32 %co, %cz, %c_sb; mad.lo.u32 %co, %row, %c_sr, %co; add.u32 %co, %co, %col;
 mul.wide.u32 %off64, %co, 4; add.u64 %pc, %pc, %off64;
 st.global.f32 [%pc], %acc;
EXIT:
 ret;
}}
"""


def gen_fused_bwd_smem16(entry: str) -> str:
    """Single-launch SMEM-tiled 16x16x16 fused dual-output backward (dA + dB)."""
    fma_lines = []
    for t in range(16):
        a_off = t * 4
        b_off = t * 17 * 4
        fma_lines.append(
            f" ld.shared.f32 %av, [%sa_row + {a_off}];"
            f" ld.shared.f32 %bv, [%sb_col + {b_off}];"
            f" fma.rn.f32 %acc, %av, %bv, %acc;"
        )
    fmas = "\n".join(fma_lines)
    return f""".version 8.0
.target sm_75
.address_size 64
.visible .entry {entry}(
 .param .u64 p_a, .param .u64 p_b, .param .u64 p_dc, .param .u64 p_da, .param .u64 p_db,
 .param .u32 p_batch, .param .u32 p_m, .param .u32 p_k, .param .u32 p_n,
 .param .u32 p_gy_da, .param .u32 p_gy, .param .u32 p_gy_magic
)
.reqntid 16, 16, 1
{{
 .shared .align 4 .f32 sA[272];
 .shared .align 4 .f32 sB[272];
 .reg .u32 %tx, %ty, %cx, %cy, %cz, %gy, %gy_magic, %btmp, %batch, %m, %k, %n, %gy_da;
 .reg .u32 %me, %ke, %ne, %a_sr, %a_sk, %b_sk, %b_sc, %c_sr;
 .reg .u32 %row, %col, %k0, %ka, %kb, %ao, %bo, %co, %mn, %kn, %mk, %cy2;
 .reg .u32 %sa_base, %sb_base, %sa_w, %sb_w, %sa_row, %sb_col, %tmp;
 .reg .u64 %pa_base, %pb_base, %pc_base, %pa, %pb, %pc, %off64;
 .reg .f32 %acc, %av, %bv;
 .reg .pred %p0, %p1, %p_row, %p_col, %p_in, %is_da;

 ld.param.u32 %batch, [p_batch];
 ld.param.u32 %m, [p_m];
 ld.param.u32 %k, [p_k];
 ld.param.u32 %n, [p_n];
 ld.param.u32 %gy_da, [p_gy_da];
 setp.eq.u32 %p0, %batch, 0; @%p0 bra EXIT;
 setp.eq.u32 %p0, %m, 0; @%p0 bra EXIT;
 setp.eq.u32 %p0, %k, 0; @%p0 bra EXIT;
 setp.eq.u32 %p0, %n, 0; @%p0 bra EXIT;

{BATCH_DECODE_SNIPPET}
 mov.u32 %tx, %tid.x; mov.u32 %cx, %ctaid.x;
 mov.u32 %ty, %tid.y;
 mul.lo.u32 %mn, %m, %n;
 mul.lo.u32 %kn, %k, %n;
 mul.lo.u32 %mk, %m, %k;

 setp.lt.u32 %is_da, %cy, %gy_da;
 @!%is_da bra SETUP_DB;

 mov.u32 %me, %m; mov.u32 %ke, %n; mov.u32 %ne, %k;
 mad.lo.u32 %row, %cy, 16, %ty;
 mad.lo.u32 %col, %cx, 16, %tx;
 ld.param.u64 %pa_base, [p_dc]; ld.param.u64 %pb_base, [p_b]; ld.param.u64 %pc_base, [p_da];
 mul.lo.u32 %tmp, %cz, %mn; mul.wide.u32 %off64, %tmp, 4; add.u64 %pa_base, %pa_base, %off64;
 mul.lo.u32 %tmp, %cz, %kn; mul.wide.u32 %off64, %tmp, 4; add.u64 %pb_base, %pb_base, %off64;
 mul.lo.u32 %tmp, %cz, %mk; mul.wide.u32 %off64, %tmp, 4; add.u64 %pc_base, %pc_base, %off64;
 mov.u32 %a_sr, %n; mov.u32 %a_sk, 1;
 mov.u32 %b_sk, 1;  mov.u32 %b_sc, %n;
 mov.u32 %c_sr, %k;
 bra RUN_SMEM;

SETUP_DB:
 sub.u32 %cy2, %cy, %gy_da;
 mov.u32 %me, %k; mov.u32 %ke, %m; mov.u32 %ne, %n;
 mad.lo.u32 %row, %cy2, 16, %ty;
 mad.lo.u32 %col, %cx, 16, %tx;
 ld.param.u64 %pa_base, [p_a]; ld.param.u64 %pb_base, [p_dc]; ld.param.u64 %pc_base, [p_db];
 mul.lo.u32 %tmp, %cz, %mk; mul.wide.u32 %off64, %tmp, 4; add.u64 %pa_base, %pa_base, %off64;
 mul.lo.u32 %tmp, %cz, %mn; mul.wide.u32 %off64, %tmp, 4; add.u64 %pb_base, %pb_base, %off64;
 mul.lo.u32 %tmp, %cz, %kn; mul.wide.u32 %off64, %tmp, 4; add.u64 %pc_base, %pc_base, %off64;
 mov.u32 %a_sr, 1;  mov.u32 %a_sk, %k;
 mov.u32 %b_sk, %n; mov.u32 %b_sc, 1;
 mov.u32 %c_sr, %n;

RUN_SMEM:
 setp.lt.u32 %p_row, %row, %me;
 setp.lt.u32 %p_col, %col, %ne;
 mov.u32 %sa_base, sA;
 mov.u32 %sb_base, sB;
 mad.lo.u32 %tmp, %ty, 17, %tx; shl.b32 %tmp, %tmp, 2;
 add.u32 %sa_w, %sa_base, %tmp;
 add.u32 %sb_w, %sb_base, %tmp;
 mul.lo.u32 %tmp, %ty, 68; add.u32 %sa_row, %sa_base, %tmp;
 shl.b32 %tmp, %tx, 2; add.u32 %sb_col, %sb_base, %tmp;

 mov.f32 %acc, 0f00000000;
 mov.u32 %k0, 0;
KLOOP:
 add.u32 %ka, %k0, %tx;
 setp.lt.u32 %p1, %ka, %ke;
 and.pred %p_in, %p_row, %p1;
 mov.f32 %av, 0f00000000;
 @!%p_in bra SKIP_A;
 mul.lo.u32 %ao, %row, %a_sr; mad.lo.u32 %ao, %ka, %a_sk, %ao;
 mul.wide.u32 %off64, %ao, 4; add.u64 %pa, %pa_base, %off64;
 ld.global.f32 %av, [%pa];
SKIP_A:
 st.shared.f32 [%sa_w], %av;

 add.u32 %kb, %k0, %ty;
 setp.lt.u32 %p1, %kb, %ke;
 and.pred %p_in, %p_col, %p1;
 mov.f32 %bv, 0f00000000;
 @!%p_in bra SKIP_B;
 mul.lo.u32 %bo, %kb, %b_sk; mad.lo.u32 %bo, %col, %b_sc, %bo;
 mul.wide.u32 %off64, %bo, 4; add.u64 %pb, %pb_base, %off64;
 ld.global.f32 %bv, [%pb];
SKIP_B:
 st.shared.f32 [%sb_w], %bv;

 bar.sync 0;
{fmas}
 bar.sync 0;
 add.u32 %k0, %k0, 16;
 setp.lt.u32 %p0, %k0, %ke;
 @%p0 bra KLOOP;

 and.pred %p_in, %p_row, %p_col;
 @!%p_in bra EXIT;
 mad.lo.u32 %co, %row, %c_sr, %col;
 mul.wide.u32 %off64, %co, 4; add.u64 %pc, %pc_base, %off64;
 st.global.f32 [%pc], %acc;
EXIT:
 ret;
}}
"""


def gen_smem_reg_tiled(entry: str, bm: int, bn: int, bk: int, a_stride: int, b_stride: int) -> str:
    """Bank-conflict-free SMEM + Register-Tiled GEMM (256 threads = 16x16 CTA)."""
    assert bm == bn and bm in (32, 64) and bk in (8, 16)
    tm = bm // 16
    tn = bn // 16
    sa_len = bk * a_stride
    sb_len = bk * b_stride

    acc_regs = [f"%c{i}{j}" for i in range(tm) for j in range(tn)]
    a_regs = [f"%ar{i}" for i in range(tm)]
    b_regs = [f"%br{j}" for j in range(tn)]
    acc_init = "\n".join(f" mov.f32 {r}, 0f00000000;" for r in acc_regs)

    a_r_step = 256 // bk
    a_loads_per_thread = bm // a_r_step
    a_shift = 3 if bk == 8 else 4
    a_mask = bk - 1

    load_a_lines = [
        f" and.b32 %ak, %ltid, {a_mask};",
        f" shr.b32 %ar_base, %ltid, {a_shift};",
        f" add.u32 %gk, %k0, %ak;",
        f" setp.lt.u32 %pk, %gk, %k;",
        f" mul.lo.u32 %ak_off, %ak, {a_stride};",
    ]
    for idx in range(a_loads_per_thread):
        r_off = idx * a_r_step
        lbl = f"SKIPA_{idx}"
        load_a_lines.extend([
            f" add.u32 %lr, %ar_base, {r_off};",
            f" add.u32 %gr, %row_base, %lr;",
            f" setp.lt.u32 %pr, %gr, %m;",
            f" and.pred %pin, %pr, %pk;",
            f" mov.f32 %val, 0f00000000;",
            f" @!%pin bra {lbl};",
            f" mul.lo.u32 %goff, %gr, %a_sr; mad.lo.u32 %goff, %gk, %a_sk, %goff;",
            f" mul.wide.u32 %off64, %goff, 4; add.u64 %gptr, %pa_base, %off64;",
            f" ld.global.f32 %val, [%gptr];",
            f"{lbl}:",
            f" add.u32 %soff, %ak_off, %lr; shl.b32 %soff, %soff, 2; add.u32 %soff, %sa_base, %soff;",
            f" st.shared.f32 [%soff], %val;",
        ])

    c_steps = [0, 32] if bn == 64 else [0]
    k_steps = [0, 8] if bk == 16 else [0]
    load_b_lines = [
        " and.b32 %bc0, %ltid, 31;",
        " shr.b32 %bk0, %ltid, 5;",
    ]
    b_idx = 0
    for ks in k_steps:
        for cs in c_steps:
            lbl = f"SKIPB_{b_idx}"
            b_idx += 1
            load_b_lines.extend([
                f" add.u32 %lk, %bk0, {ks};",
                f" add.u32 %lc, %bc0, {cs};",
                f" add.u32 %gk, %k0, %lk;",
                f" add.u32 %gc, %col_base, %lc;",
                f" setp.lt.u32 %pk, %gk, %k;",
                f" setp.lt.u32 %pc_p, %gc, %n;",
                f" and.pred %pin, %pk, %pc_p;",
                f" mov.f32 %val, 0f00000000;",
                f" @!%pin bra {lbl};",
                f" mul.lo.u32 %goff, %gk, %b_sk; mad.lo.u32 %goff, %gc, %b_sc, %goff;",
                f" mul.wide.u32 %off64, %goff, 4; add.u64 %gptr, %pb_base, %off64;",
                f" ld.global.f32 %val, [%gptr];",
                f"{lbl}:",
                f" mad.lo.u32 %soff, %lk, {b_stride}, %lc; shl.b32 %soff, %soff, 2; add.u32 %soff, %sb_base, %soff;",
                f" st.shared.f32 [%soff], %val;",
            ])

    inner_lines = []
    for t in range(bk):
        for i in range(tm):
            off = (t * a_stride + i * 16) * 4
            inner_lines.append(f" ld.shared.f32 %ar{i}, [%sa_ty + {off}];")
        for j in range(tn):
            off = (t * b_stride + j * 16) * 4
            inner_lines.append(f" ld.shared.f32 %br{j}, [%sb_tx + {off}];")
        for i in range(tm):
            for j in range(tn):
                inner_lines.append(f" fma.rn.f32 %c{i}{j}, %ar{i}, %br{j}, %c{i}{j};")

    store_lines = []
    for i in range(tm):
        for j in range(tn):
            lbl = f"SKIPS_{i}_{j}"
            store_lines.extend([
                f" add.u32 %gr, %row_base, %ty; add.u32 %gr, %gr, {i * 16};",
                f" add.u32 %gc, %col_base, %tx; add.u32 %gc, %gc, {j * 16};",
                f" setp.lt.u32 %pr, %gr, %m; setp.lt.u32 %pc_p, %gc, %n;",
                f" and.pred %pin, %pr, %pc_p;",
                f" @!%pin bra {lbl};",
                f" mad.lo.u32 %goff, %gr, %c_sr, %gc;",
                f" mul.wide.u32 %off64, %goff, 4; add.u64 %gptr, %pc_base, %off64;",
                f" st.global.f32 [%gptr], %c{i}{j};",
                f"{lbl}:",
            ])

    return f""".version 8.0
.target sm_75
.address_size 64
.visible .entry {entry}(
{UNIFORM_PARAMS}
)
.reqntid 16, 16, 1
{{
 .shared .align 4 .f32 sA[{sa_len}];
 .shared .align 4 .f32 sB[{sb_len}];
 .reg .u32 %tx, %ty, %ltid, %cx, %cy, %cz, %gy, %gy_magic, %btmp, %batch, %m, %k, %n;
 .reg .u32 %a_sb, %a_sr, %a_sk, %b_sb, %b_sk, %b_sc, %c_sb, %c_sr;
 .reg .u32 %row_base, %col_base, %k0, %tmp, %goff, %soff;
 .reg .u32 %ak, %ar_base, %ak_off, %lr, %gr, %gk, %bc0, %bk0, %lk, %lc, %gc;
 .reg .u32 %sa_base, %sb_base, %sa_ty, %sb_tx;
 .reg .u64 %pa_base, %pb_base, %pc_base, %gptr, %off64;
 .reg .f32 %val, {', '.join(acc_regs)}, {', '.join(a_regs)}, {', '.join(b_regs)};
 .reg .pred %p0, %pr, %pk, %pc_p, %pin;

 ld.param.u32 %batch, [p_batch];
 ld.param.u32 %m, [p_m];
 ld.param.u32 %k, [p_k];
 ld.param.u32 %n, [p_n];
 setp.eq.u32 %p0, %batch, 0; @%p0 bra EXIT;
 setp.eq.u32 %p0, %m, 0; @%p0 bra EXIT;
 setp.eq.u32 %p0, %k, 0; @%p0 bra EXIT;
 setp.eq.u32 %p0, %n, 0; @%p0 bra EXIT;

{BATCH_DECODE_SNIPPET}
 mov.u32 %tx, %tid.x; mov.u32 %ty, %tid.y;
 mad.lo.u32 %ltid, %ty, 16, %tx;
 mov.u32 %cx, %ctaid.x;
 mul.lo.u32 %row_base, %cy, {bm};
 mul.lo.u32 %col_base, %cx, {bn};

 ld.param.u64 %pa_base, [p_a]; ld.param.u64 %pb_base, [p_b]; ld.param.u64 %pc_base, [p_c];
 ld.param.u32 %a_sb, [p_a_sb]; ld.param.u32 %a_sr, [p_a_sr]; ld.param.u32 %a_sk, [p_a_sk];
 ld.param.u32 %b_sb, [p_b_sb]; ld.param.u32 %b_sk, [p_b_sk]; ld.param.u32 %b_sc, [p_b_sc];
 ld.param.u32 %c_sb, [p_c_sb]; ld.param.u32 %c_sr, [p_c_sr];

 mul.lo.u32 %tmp, %cz, %a_sb; mul.wide.u32 %off64, %tmp, 4; add.u64 %pa_base, %pa_base, %off64;
 mul.lo.u32 %tmp, %cz, %b_sb; mul.wide.u32 %off64, %tmp, 4; add.u64 %pb_base, %pb_base, %off64;
 mul.lo.u32 %tmp, %cz, %c_sb; mul.wide.u32 %off64, %tmp, 4; add.u64 %pc_base, %pc_base, %off64;

 mov.u32 %sa_base, sA;
 mov.u32 %sb_base, sB;
 shl.b32 %tmp, %ty, 2; add.u32 %sa_ty, %sa_base, %tmp;
 shl.b32 %tmp, %tx, 2; add.u32 %sb_tx, %sb_base, %tmp;

{acc_init}
 mov.u32 %k0, 0;
KLOOP:
{chr(10).join(load_a_lines)}
{chr(10).join(load_b_lines)}
 bar.sync 0;
{chr(10).join(inner_lines)}
 bar.sync 0;
 add.u32 %k0, %k0, {bk};
 setp.lt.u32 %p0, %k0, %k;
 @%p0 bra KLOOP;

{chr(10).join(store_lines)}
EXIT:
 ret;
}}
"""


def gen_smem_pipelined_64x64(entry: str, bk: int, threads_y: int, a_stride: int, b_stride: int) -> str:
    """Round 2 Software-Pipelined Bank-Conflict-Free 64x64 GEMM (4x4 for 256t or 8x4 for 128t).

    Features:
    - Pointer-incremented global tile loaders (ZERO multiply inside main K-loop!)
    - Software-pipelined global->register prefetch overlapping the entire 128/256-FMA outer product!
    - Branchless interior fast-path for full tiles (row_base+64<=M && col_base+64<=N && k_next+BK<=K)!
    - Exact bank-conflict-free SMEM strides (68 for BK=8, 66 for BK=16; 65 for Bs).
    - Exact boundary handling for ALL arbitrary positive (B, M, K, N).
    """
    assert bk in (8, 16) and threads_y in (8, 16)
    tm = 64 // threads_y   # 4 if threads_y=16 (256t), 8 if threads_y=8 (128t)
    tn = 4                 # 64 / 16 = 4
    nthreads = 16 * threads_y
    sa_len = bk * a_stride
    sb_len = bk * b_stride

    acc_regs = [f"%c{i}{j}" for i in range(tm) for j in range(tn)]
    a_regs = [f"%ar{i}" for i in range(tm)]
    b_regs = [f"%br{j}" for j in range(tn)]

    # A tile: 64 x BK floats loaded by nthreads threads
    a_r_step = nthreads // bk  # 256/8=32, 128/8=16, 128/16=8
    a_nloads = 64 // a_r_step  # 2, 4, or 8
    a_shift = 3 if bk == 8 else 4
    a_mask = bk - 1

    # B tile: BK x 64 floats loaded by nthreads threads (32 contiguous cols per warp)
    b_k_step = nthreads // 32  # 256/32=8, 128/32=4
    k_steps = list(range(0, bk, b_k_step))
    c_steps = [0, 32]
    b_nloads = len(k_steps) * len(c_steps)  # 2, 4, or 8

    pa_regs = [f"%pfa{idx}" for idx in range(a_nloads)]
    pb_regs = [f"%pfb{idx}" for idx in range(b_nloads)]
    a_ptrs = [f"%gpa{idx}" for idx in range(a_nloads)]
    b_ptrs = [f"%gpb{idx}" for idx in range(b_nloads)]
    a_preds = [f"%pra{idx}" for idx in range(a_nloads)]
    b_preds = [f"%pcb{idx}" for idx in range(2)]  # col0 < n, col1 < n
    sa_w_regs = [f"%saw{idx}" for idx in range(a_nloads)]
    sb_w_regs = [f"%sbw{idx}" for idx in range(b_nloads)]

    # Precompute initial global pointers, predicates, and SMEM write offsets ONCE before K-loop!
    setup_lines = [
        f" and.b32 %ak, %ltid, {a_mask};",
        f" shr.b32 %ar_base, %ltid, {a_shift};",
        f" mul.lo.u32 %ak_off, %ak, {a_stride};",
        f" mul.wide.u32 %step_a, %a_sk, {bk * 4};",
        f" mul.wide.u32 %step_b, %b_sk, {bk * 4};",
    ]
    for idx in range(a_nloads):
        r_off = idx * a_r_step
        setup_lines.extend([
            f" add.u32 %lr, %ar_base, {r_off};",
            f" add.u32 %gr, %row_base, %lr;",
            f" setp.lt.u32 %pra{idx}, %gr, %m;",
            f" mul.lo.u32 %goff, %gr, %a_sr; mad.lo.u32 %goff, %ak, %a_sk, %goff;",
            f" mul.wide.u32 %off64, %goff, 4; add.u64 %gpa{idx}, %pa_base, %off64;",
            f" add.u32 %soff, %ak_off, %lr; shl.b32 %soff, %soff, 2; add.u32 %saw{idx}, %sa_base, %soff;",
        ])

    setup_lines.extend([
        " and.b32 %bc0, %ltid, 31;",
        " shr.b32 %bk0, %ltid, 5;",
        " add.u32 %gc, %col_base, %bc0; setp.lt.u32 %pcb0, %gc, %n;",
        " add.u32 %gc, %gc, 32;         setp.lt.u32 %pcb1, %gc, %n;",
    ])
    b_idx = 0
    for ks in k_steps:
        for c_i, cs in enumerate(c_steps):
            setup_lines.extend([
                f" add.u32 %lk, %bk0, {ks};",
                f" add.u32 %lc, %bc0, {cs};",
                f" add.u32 %gc, %col_base, %lc;",
                f" mul.lo.u32 %goff, %lk, %b_sk; mad.lo.u32 %goff, %gc, %b_sc, %goff;",
                f" mul.wide.u32 %off64, %goff, 4; add.u64 %gpb{b_idx}, %pb_base, %off64;",
                f" mad.lo.u32 %soff, %lk, {b_stride}, %lc; shl.b32 %soff, %soff, 2; add.u32 %sbw{b_idx}, %sb_base, %soff;",
            ])
            b_idx += 1

    # Check if this CTA is strictly interior in M & N (no row/col guards needed!)
    setup_lines.extend([
        " add.u32 %tmp, %row_base, 64; setp.le.u32 %p_im, %tmp, %m;",
        " add.u32 %tmp, %col_base, 64; setp.le.u32 %p_in_c, %tmp, %n;",
        " and.pred %p_interior, %p_im, %p_in_c;",
    ])

    def emit_guarded_ldg(tag: str, k_reg: str):
        lines = [f" add.u32 %gk, {k_reg}, %ak; setp.lt.u32 %pk, %gk, %k;"]
        for idx in range(a_nloads):
            lines.extend([
                f" and.pred %pin, %pra{idx}, %pk;",
                f" mov.f32 %pfa{idx}, 0f00000000;",
                f" @%pin ld.global.f32 %pfa{idx}, [%gpa{idx}];",
            ])
        b_i = 0
        for ks in k_steps:
            lines.append(f" add.u32 %gk, {k_reg}, %bk0; add.u32 %gk, %gk, {ks}; setp.lt.u32 %pk, %gk, %k;")
            for c_i in range(len(c_steps)):
                lines.extend([
                    f" and.pred %pin, %pcb{c_i}, %pk;",
                    f" mov.f32 %pfb{b_i}, 0f00000000;",
                    f" @%pin ld.global.f32 %pfb{b_i}, [%gpb{b_i}];",
                ])
                b_i += 1
        return "\n".join(lines)

    def emit_fast_ldg():
        lines = []
        for idx in range(a_nloads):
            lines.append(f" ld.global.f32 %pfa{idx}, [%gpa{idx}];")
        for b_i in range(b_nloads):
            lines.append(f" ld.global.f32 %pfb{b_i}, [%gpb{b_i}];")
        return "\n".join(lines)

    def emit_advance_ptrs():
        lines = [f" add.u64 %gpa{idx}, %gpa{idx}, %step_a;" for idx in range(a_nloads)]
        lines += [f" add.u64 %gpb{b_i}, %gpb{b_i}, %step_b;" for b_i in range(b_nloads)]
        return "\n".join(lines)

    def emit_sts():
        lines = [f" st.shared.f32 [%saw{idx}], %pfa{idx};" for idx in range(a_nloads)]
        lines += [f" st.shared.f32 [%sbw{b_i}], %pfb{b_i};" for b_i in range(b_nloads)]
        return "\n".join(lines)

    # Unrolled inner FMA block (2x4 or 4x4 or 8x4 outer products per t in 0..bk-1)
    def emit_fmas():
        lines = []
        for t in range(bk):
            for i in range(tm):
                off = (t * a_stride + i * threads_y) * 4
                lines.append(f" ld.shared.f32 %ar{i}, [%sa_ty + {off}];")
            for j in range(tn):
                off = (t * b_stride + j * 16) * 4
                lines.append(f" ld.shared.f32 %br{j}, [%sb_tx + {off}];")
            for i in range(tm):
                for j in range(tn):
                    lines.append(f" fma.rn.f32 %c{i}{j}, %ar{i}, %br{j}, %c{i}{j};")
        return "\n".join(lines)

    # Stores
    store_lines = []
    for i in range(tm):
        for j in range(tn):
            lbl = f"SKIPS_{i}_{j}"
            store_lines.extend([
                f" add.u32 %gr, %row_base, %ty; add.u32 %gr, %gr, {i * threads_y};",
                f" add.u32 %gc, %col_base, %tx; add.u32 %gc, %gc, {j * 16};",
                f" setp.lt.u32 %pr, %gr, %m; setp.lt.u32 %pc_p, %gc, %n;",
                f" and.pred %pin, %pr, %pc_p;",
                f" @!%pin bra {lbl};",
                f" mad.lo.u32 %goff, %gr, %c_sr, %gc;",
                f" mul.wide.u32 %off64, %goff, 4; add.u64 %gptr, %pc_base, %off64;",
                f" st.global.f32 [%gptr], %c{i}{j};",
                f"{lbl}:",
            ])

    acc_init = "\n".join(f" mov.f32 {r}, 0f00000000;" for r in acc_regs)
    return f""".version 8.0
.target sm_75
.address_size 64
.visible .entry {entry}(
{UNIFORM_PARAMS}
)
.reqntid 16, {threads_y}, 1
{{
 .shared .align 4 .f32 sA[{sa_len}];
 .shared .align 4 .f32 sB[{sb_len}];
 .reg .u32 %tx, %ty, %ltid, %cx, %cy, %cz, %gy, %gy_magic, %btmp, %batch, %m, %k, %n;
 .reg .u32 %a_sb, %a_sr, %a_sk, %b_sb, %b_sk, %b_sc, %c_sb, %c_sr;
 .reg .u32 %row_base, %col_base, %k0, %k_next, %k_fast_end, %tmp, %goff, %soff;
 .reg .u32 %ak, %ar_base, %ak_off, %lr, %gr, %gk, %bc0, %bk0, %lk, %lc, %gc;
 .reg .u32 %sa_base, %sb_base, %sa_ty, %sb_tx, {', '.join(sa_w_regs)}, {', '.join(sb_w_regs)};
 .reg .u64 %pa_base, %pb_base, %pc_base, %gptr, %off64, %step_a, %step_b, {', '.join(a_ptrs)}, {', '.join(b_ptrs)};
 .reg .f32 {', '.join(acc_regs)}, {', '.join(a_regs)}, {', '.join(b_regs)}, {', '.join(pa_regs)}, {', '.join(pb_regs)};
 .reg .pred %p0, %pr, %pk, %pc_p, %pin, %p_im, %p_in_c, %p_interior, {', '.join(a_preds)}, {', '.join(b_preds)};

 ld.param.u32 %batch, [p_batch];
 ld.param.u32 %m, [p_m];
 ld.param.u32 %k, [p_k];
 ld.param.u32 %n, [p_n];
 setp.eq.u32 %p0, %batch, 0; @%p0 bra EXIT;
 setp.eq.u32 %p0, %m, 0; @%p0 bra EXIT;
 setp.eq.u32 %p0, %k, 0; @%p0 bra EXIT;
 setp.eq.u32 %p0, %n, 0; @%p0 bra EXIT;

{BATCH_DECODE_SNIPPET}
 mov.u32 %tx, %tid.x; mov.u32 %ty, %tid.y;
 mad.lo.u32 %ltid, %ty, 16, %tx;
 mov.u32 %cx, %ctaid.x;
 mul.lo.u32 %row_base, %cy, 64;
 mul.lo.u32 %col_base, %cx, 64;

 ld.param.u64 %pa_base, [p_a]; ld.param.u64 %pb_base, [p_b]; ld.param.u64 %pc_base, [p_c];
 ld.param.u32 %a_sb, [p_a_sb]; ld.param.u32 %a_sr, [p_a_sr]; ld.param.u32 %a_sk, [p_a_sk];
 ld.param.u32 %b_sb, [p_b_sb]; ld.param.u32 %b_sk, [p_b_sk]; ld.param.u32 %b_sc, [p_b_sc];
 ld.param.u32 %c_sb, [p_c_sb]; ld.param.u32 %c_sr, [p_c_sr];

 mul.lo.u32 %tmp, %cz, %a_sb; mul.wide.u32 %off64, %tmp, 4; add.u64 %pa_base, %pa_base, %off64;
 mul.lo.u32 %tmp, %cz, %b_sb; mul.wide.u32 %off64, %tmp, 4; add.u64 %pb_base, %pb_base, %off64;
 mul.lo.u32 %tmp, %cz, %c_sb; mul.wide.u32 %off64, %tmp, 4; add.u64 %pc_base, %pc_base, %off64;

 mov.u32 %sa_base, sA;
 mov.u32 %sb_base, sB;
 shl.b32 %tmp, %ty, 2; add.u32 %sa_ty, %sa_base, %tmp;
 shl.b32 %tmp, %tx, 2; add.u32 %sb_tx, %sb_base, %tmp;

{chr(10).join(setup_lines)}
{acc_init}

 // Prologue: load tile 0 into SMEM
 mov.u32 %k0, 0;
{emit_guarded_ldg('PRO', '%k0')}
{emit_sts()}
 bar.sync 0;

 // Interior fast-path check: full K tiles with k_next + BK <= K and full 64x64 CTA!
 mov.u32 %k_next, {bk};
 setp.ge.u32 %p0, %k_next, %k;
 @%p0 bra EPILOGUE;

 @!%p_interior bra KLOOP_GUARDED;
 setp.lt.u32 %p0, %k, {2 * bk};
 @%p0 bra KLOOP_GUARDED;
 sub.u32 %k_fast_end, %k, {bk};

KLOOP_FAST:
 // Advance pointers & issue NON-BLOCKING unguarded LDGs into prefetch regs!
{emit_advance_ptrs()}
{emit_fast_ldg()}
 // Compute ALL FMAs from current SMEM tile while LDGs are in flight!
{emit_fmas()}
 bar.sync 0;
{emit_sts()}
 bar.sync 0;
 add.u32 %k_next, %k_next, {bk};
 setp.le.u32 %p0, %k_next, %k_fast_end;
 @%p0 bra KLOOP_FAST;

 setp.ge.u32 %p0, %k_next, %k;
 @%p0 bra EPILOGUE;

KLOOP_GUARDED:
{emit_advance_ptrs()}
{emit_guarded_ldg('MAIN', '%k_next')}
{emit_fmas()}
 bar.sync 0;
{emit_sts()}
 bar.sync 0;
 add.u32 %k_next, %k_next, {bk};
 setp.lt.u32 %p0, %k_next, %k;
 @%p0 bra KLOOP_GUARDED;

EPILOGUE:
{emit_fmas()}

{chr(10).join(store_lines)}
EXIT:
 ret;
}}
"""


CANDIDATES = [
    (0,  "k0_scalar_16x16_k1",   "gemm",      16, 16,  1, 16, 16, 0,    gen_scalar_strided("rattle_gemm_k0_scalar_k1", 16, 16, 1)),
    (1,  "k1_scalar_16x16_k4",   "gemm",      16, 16,  4, 16, 16, 0,    gen_scalar_strided("rattle_gemm_k1_scalar_k4", 16, 16, 4)),
    (2,  "k2_tiny_8x8_k4",       "gemm",       8,  8,  4,  8,  8, 0,    gen_scalar_strided("rattle_gemm_k2_tiny_8x8_k4", 8, 8, 4)),
    (3,  "k3_fused_bwd_8x8_k4",  "fused_bwd",  8,  8,  4,  8,  8, 0,    gen_fused_bwd_scalar("rattle_gemm_k3_fused_bwd_8x8", 8, 8)),
    (4,  "k4_smem_16x16x16",     "gemm",      16, 16, 16, 16, 16, 2176, gen_smem_16x16x16("rattle_gemm_k4_smem_16x16x16")),
    (5,  "k5_smem_32x32x16_2x2", "gemm",      32, 32, 16, 16, 16, 4288, gen_smem_reg_tiled("rattle_gemm_k5_smem_32x32x16", 32, 32, 16, 34, 33)),
    (6,  "k6_smem_64x64x8_4x4",  "gemm",      64, 64,  8, 16, 16, 4256, gen_smem_reg_tiled("rattle_gemm_k6_smem_64x64x8",  64, 64,  8, 68, 65)),
    (7,  "k7_smem_64x64x16_4x4", "gemm",      64, 64, 16, 16, 16, 8384, gen_smem_reg_tiled("rattle_gemm_k7_smem_64x64x16", 64, 64, 16, 66, 65)),
    (8,  "k8_fused_bwd_smem16",  "fused_bwd", 16, 16, 16, 16, 16, 2176, gen_fused_bwd_smem16("rattle_gemm_k8_fused_bwd_smem16")),
    (9,  "k9_pipe_64x64x8_4x4",  "gemm",      64, 64,  8, 16, 16, 4256, gen_smem_pipelined_64x64("rattle_gemm_k9_pipe_64x64x8_4x4",   8, 16, 68, 65)),
    (10, "k10_pipe_64x64x8_8x4", "gemm",      64, 64,  8, 16,  8, 4256, gen_smem_pipelined_64x64("rattle_gemm_k10_pipe_64x64x8_8x4",  8,  8, 68, 65)),
    (11, "k11_pipe_64x64x16_8x4","gemm",      64, 64, 16, 16,  8, 8384, gen_smem_pipelined_64x64("rattle_gemm_k11_pipe_64x64x16_8x4",16,  8, 66, 65)),
]


def parse_ptxas_stats(log: str):
    regs = smem = spills = 0
    m = re.search(r"Used\s+(\d+)\s+registers", log)
    if m: regs = int(m.group(1))
    m = re.search(r"(\d+)\s+bytes\s+smem", log)
    if m: smem = int(m.group(1))
    ms = re.search(r"(\d+)\s+bytes\s+spill\s+stores,\s*(\d+)\s+bytes\s+spill\s+loads", log)
    if ms: spills = int(ms.group(1)) + int(ms.group(2))
    return regs, smem, spills


def assemble_one(kid, name, kind, bm, bn, bk, bx, by, expected_smem, ptx_src):
    entry = re.search(r"\.visible\s+\.entry\s+([A-Za-z0-9_]+)\s*\(", ptx_src).group(1)
    p_ptx = WORK / f"{name}.ptx"
    p_cub = WORK / f"{name}.cubin"
    p_ptx.write_text(ptx_src)
    r = subprocess.run(
        ["/usr/local/cuda/bin/ptxas", "-arch=sm_75", "-O3", "-v", str(p_ptx), "-o", str(p_cub)],
        capture_output=True, text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"ptxas failed on {name}:\n{r.stderr}")
    ptxas_log = (r.stdout + r.stderr).strip()
    regs, smem, spills = parse_ptxas_stats(ptxas_log)
    assert spills == 0, f"Register spill in {name}: {ptxas_log}"
    dis = subprocess.check_output(["/usr/local/cuda/bin/nvdisasm", "-hex", str(p_cub)], text=True)
    (WORK / f"{name}.sass").write_text(dis)
    (WORK / f"{name}.ptxas.log").write_text(ptxas_log + "\n")
    cub = p_cub.read_bytes()
    e_shoff = int.from_bytes(cub[40:48], "little")
    e_shent = int.from_bytes(cub[58:60], "little")
    e_shnum = int.from_bytes(cub[60:62], "little")
    e_str = int.from_bytes(cub[62:64], "little")
    sh = cub[e_shoff + e_str * e_shent : e_shoff + (e_str + 1) * e_shent]
    shstr = cub[int.from_bytes(sh[24:32], "little") : int.from_bytes(sh[24:32], "little") + int.from_bytes(sh[32:40], "little")]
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
        "bm": bm, "bn": bn, "bk": bk, "block_x": bx, "block_y": by, "threads": bx * by,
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
            f"[OK] id={info['id']} {info['name']:22s} regs={info['regs']:2d} smem={info['smem_bytes']:4d}B "
            f"spills={info['spills']} slots={info['n_slots']:3d} ({info['text_bytes']:5d}B) "
            f"bars={info['bar_sync_slots']} cubin={info['cubin_sha256'][:12]}",
            flush=True,
        )
    out = {
        "schema": "rattle-selfopt-gemm-specs-v2-2dgrid",
        "ptxas_sha256": ptxas_sha,
        "nvdisasm_sha256": nvdis_sha,
        "total_slots": total_slots,
        "max_text_bytes": max(k["text_bytes"] for k in kernels),
        "kernels": kernels,
    }
    (WORK / "extracted_gemm_specs.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"TOTAL_KERNELS={len(kernels)} TOTAL_SLOTS={total_slots} MAX_TEXT_BYTES={out['max_text_bytes']}")


if __name__ == "__main__":
    main()
