#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Assemble, disassemble, and test sm_75 Batched Masked/Causal Online FP32 Softmax Forward
and Fused Masked FP32 Softmax Backward VJP on physical NVIDIA GeForce GTX 1650,
and emit zero-text ELF metadata scaffolds + exact SASS slot tables for Pure-Rattle emission.
"""
import ctypes as C
import hashlib
import json
import math
import re
import subprocess
from pathlib import Path

import numpy as np
import torch

WORK = Path("/tmp/gpu_fp32_softmax_20261226")
WORK.mkdir(parents=True, exist_ok=True)

# Exact float32 bit pattern of log2(e) = 1.4426950408889634 -> 0x3fb8aa3b (1.4426950216293335)
# Exact -inf -> 0xff800000
PTX_ONLINE_FWD = r"""
.version 8.0
.target sm_75
.address_size 64

.visible .entry rattle_online_softmax_fwd(
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u32 p_B,
    .param .u32 p_N,
    .param .u32 p_causal
) {
    .shared .align 4 .f32 smem_m[8];
    .shared .align 4 .f32 smem_d[8];

    .reg .u32 %rtid, %bid, %B, %N, %causal, %effN, %qpos, %c, %warp, %lane;
    .reg .u32 %row_off, %idx, %s_off, %s_base, %s_ptr, %fullmask;
    .reg .u64 %x_base, %o_base, %byte_off, %addr;
    .reg .f32 %mt, %dt, %x, %x0, %mnew, %diff, %y, %sc, %wcur;
    .reg .f32 %mo, %do, %mp, %s1, %s2, %mrow, %invd, %prob, %log2e, %ninf;
    .reg .pred %p_oob, %p_vis, %p_mvis, %p_ovis, %p_c, %p_l0, %p_w0, %p_w8, %p_has0, %p_posd, %p_nz;

    mov.u32 %bid, %ctaid.x;
    ld.param.u32 %B, [p_B];
    setp.ge.u32 %p_oob, %bid, %B;
    @%p_oob bra EXIT;

    mov.u32 %rtid, %tid.x;
    ld.param.u32 %N, [p_N];
    ld.param.u32 %causal, [p_causal];
    ld.param.u64 %x_base, [p_x];
    ld.param.u64 %o_base, [p_out];

    mov.u32 %effN, %N;
    setp.ne.u32 %p_c, %causal, 0;
    @!%p_c bra CAUSAL_DONE;
    rem.u32 %qpos, %bid, %causal;
    add.u32 %qpos, %qpos, 1;
    min.u32 %effN, %N, %qpos;
CAUSAL_DONE:

    mul.lo.u32 %row_off, %bid, %N;
    mov.f32 %ninf, 0fFF800000;
    mov.f32 %log2e, 0f3FB8AA3B;
    mov.f32 %mt, 0fFF800000;
    mov.f32 %dt, 0f00000000;
    mov.f32 %x0, 0fFF800000;

    mov.u32 %c, %rtid;
    setp.lt.u32 %p_has0, %rtid, %effN;
    @!%p_has0 bra LOOP1_END;

    add.u32 %idx, %row_off, %c;
    mul.wide.u32 %byte_off, %idx, 4;
    add.u64 %addr, %x_base, %byte_off;
    ld.global.f32 %x0, [%addr];

    setp.ne.f32 %p_vis, %x0, %ninf;
    @!%p_vis bra STEP1_NEXT;
    mov.f32 %mt, %x0;
    mov.f32 %dt, 0f3F800000;

STEP1_NEXT:
    add.u32 %c, %c, 256;
LOOP1:
    setp.ge.u32 %p_oob, %c, %effN;
    @%p_oob bra LOOP1_END;

    add.u32 %idx, %row_off, %c;
    mul.wide.u32 %byte_off, %idx, 4;
    add.u64 %addr, %x_base, %byte_off;
    ld.global.f32 %x, [%addr];

    setp.ne.f32 %p_vis, %x, %ninf;
    @!%p_vis bra LOOP1_CONT;

    max.f32 %mnew, %mt, %x;
    setp.ne.f32 %p_mvis, %mt, %ninf;
    mov.f32 %sc, 0f00000000;
    @!%p_mvis bra L1_WCUR;
    sub.rn.f32 %diff, %mt, %mnew;
    mul.rn.f32 %y, %diff, %log2e;
    ex2.approx.ftz.f32 %sc, %y;
L1_WCUR:
    sub.rn.f32 %diff, %x, %mnew;
    mul.rn.f32 %y, %diff, %log2e;
    ex2.approx.ftz.f32 %wcur, %y;
    fma.rn.f32 %dt, %dt, %sc, %wcur;
    mov.f32 %mt, %mnew;

LOOP1_CONT:
    add.u32 %c, %c, 256;
    bra LOOP1;
LOOP1_END:

    mov.u32 %fullmask, 0xffffffff;

    shfl.sync.bfly.b32 %mo, %mt, 16, 31, %fullmask;
    shfl.sync.bfly.b32 %do, %dt, 16, 31, %fullmask;
    max.f32 %mp, %mt, %mo;
    setp.ne.f32 %p_mvis, %mt, %ninf;
    mov.f32 %s1, 0f00000000;
    @%p_mvis sub.rn.f32 %diff, %mt, %mp;
    @%p_mvis mul.rn.f32 %y, %diff, %log2e;
    @%p_mvis ex2.approx.ftz.f32 %s1, %y;
    setp.ne.f32 %p_ovis, %mo, %ninf;
    mov.f32 %s2, 0f00000000;
    @%p_ovis sub.rn.f32 %diff, %mo, %mp;
    @%p_ovis mul.rn.f32 %y, %diff, %log2e;
    @%p_ovis ex2.approx.ftz.f32 %s2, %y;
    mul.rn.f32 %wcur, %do, %s2;
    fma.rn.f32 %dt, %dt, %s1, %wcur;
    mov.f32 %mt, %mp;

    shfl.sync.bfly.b32 %mo, %mt, 8, 31, %fullmask;
    shfl.sync.bfly.b32 %do, %dt, 8, 31, %fullmask;
    max.f32 %mp, %mt, %mo;
    setp.ne.f32 %p_mvis, %mt, %ninf;
    mov.f32 %s1, 0f00000000;
    @%p_mvis sub.rn.f32 %diff, %mt, %mp;
    @%p_mvis mul.rn.f32 %y, %diff, %log2e;
    @%p_mvis ex2.approx.ftz.f32 %s1, %y;
    setp.ne.f32 %p_ovis, %mo, %ninf;
    mov.f32 %s2, 0f00000000;
    @%p_ovis sub.rn.f32 %diff, %mo, %mp;
    @%p_ovis mul.rn.f32 %y, %diff, %log2e;
    @%p_ovis ex2.approx.ftz.f32 %s2, %y;
    mul.rn.f32 %wcur, %do, %s2;
    fma.rn.f32 %dt, %dt, %s1, %wcur;
    mov.f32 %mt, %mp;

    shfl.sync.bfly.b32 %mo, %mt, 4, 31, %fullmask;
    shfl.sync.bfly.b32 %do, %dt, 4, 31, %fullmask;
    max.f32 %mp, %mt, %mo;
    setp.ne.f32 %p_mvis, %mt, %ninf;
    mov.f32 %s1, 0f00000000;
    @%p_mvis sub.rn.f32 %diff, %mt, %mp;
    @%p_mvis mul.rn.f32 %y, %diff, %log2e;
    @%p_mvis ex2.approx.ftz.f32 %s1, %y;
    setp.ne.f32 %p_ovis, %mo, %ninf;
    mov.f32 %s2, 0f00000000;
    @%p_ovis sub.rn.f32 %diff, %mo, %mp;
    @%p_ovis mul.rn.f32 %y, %diff, %log2e;
    @%p_ovis ex2.approx.ftz.f32 %s2, %y;
    mul.rn.f32 %wcur, %do, %s2;
    fma.rn.f32 %dt, %dt, %s1, %wcur;
    mov.f32 %mt, %mp;

    shfl.sync.bfly.b32 %mo, %mt, 2, 31, %fullmask;
    shfl.sync.bfly.b32 %do, %dt, 2, 31, %fullmask;
    max.f32 %mp, %mt, %mo;
    setp.ne.f32 %p_mvis, %mt, %ninf;
    mov.f32 %s1, 0f00000000;
    @%p_mvis sub.rn.f32 %diff, %mt, %mp;
    @%p_mvis mul.rn.f32 %y, %diff, %log2e;
    @%p_mvis ex2.approx.ftz.f32 %s1, %y;
    setp.ne.f32 %p_ovis, %mo, %ninf;
    mov.f32 %s2, 0f00000000;
    @%p_ovis sub.rn.f32 %diff, %mo, %mp;
    @%p_ovis mul.rn.f32 %y, %diff, %log2e;
    @%p_ovis ex2.approx.ftz.f32 %s2, %y;
    mul.rn.f32 %wcur, %do, %s2;
    fma.rn.f32 %dt, %dt, %s1, %wcur;
    mov.f32 %mt, %mp;

    shfl.sync.bfly.b32 %mo, %mt, 1, 31, %fullmask;
    shfl.sync.bfly.b32 %do, %dt, 1, 31, %fullmask;
    max.f32 %mp, %mt, %mo;
    setp.ne.f32 %p_mvis, %mt, %ninf;
    mov.f32 %s1, 0f00000000;
    @%p_mvis sub.rn.f32 %diff, %mt, %mp;
    @%p_mvis mul.rn.f32 %y, %diff, %log2e;
    @%p_mvis ex2.approx.ftz.f32 %s1, %y;
    setp.ne.f32 %p_ovis, %mo, %ninf;
    mov.f32 %s2, 0f00000000;
    @%p_ovis sub.rn.f32 %diff, %mo, %mp;
    @%p_ovis mul.rn.f32 %y, %diff, %log2e;
    @%p_ovis ex2.approx.ftz.f32 %s2, %y;
    mul.rn.f32 %wcur, %do, %s2;
    fma.rn.f32 %dt, %dt, %s1, %wcur;
    mov.f32 %mt, %mp;

    shr.u32 %warp, %rtid, 5;
    and.b32 %lane, %rtid, 31;
    setp.eq.u32 %p_l0, %lane, 0;
    @!%p_l0 bra SKIP_WSTORE;
    shl.b32 %s_off, %warp, 2;
    mov.u32 %s_base, smem_m; add.u32 %s_ptr, %s_base, %s_off; st.shared.f32 [%s_ptr], %mt;
    mov.u32 %s_base, smem_d; add.u32 %s_ptr, %s_base, %s_off; st.shared.f32 [%s_ptr], %dt;
SKIP_WSTORE:
    bar.sync 0;

    setp.eq.u32 %p_w0, %warp, 0;
    @!%p_w0 bra SKIP_W0;
    setp.lt.u32 %p_w8, %lane, 8;
    mov.f32 %mt, 0fFF800000;
    mov.f32 %dt, 0f00000000;
    @!%p_w8 bra W0_LOADED;
    shl.b32 %s_off, %lane, 2;
    mov.u32 %s_base, smem_m; add.u32 %s_ptr, %s_base, %s_off; ld.shared.f32 %mt, [%s_ptr];
    mov.u32 %s_base, smem_d; add.u32 %s_ptr, %s_base, %s_off; ld.shared.f32 %dt, [%s_ptr];
W0_LOADED:
    shfl.sync.bfly.b32 %mo, %mt, 4, 31, %fullmask;
    shfl.sync.bfly.b32 %do, %dt, 4, 31, %fullmask;
    max.f32 %mp, %mt, %mo;
    setp.ne.f32 %p_mvis, %mt, %ninf;
    mov.f32 %s1, 0f00000000;
    @%p_mvis sub.rn.f32 %diff, %mt, %mp;
    @%p_mvis mul.rn.f32 %y, %diff, %log2e;
    @%p_mvis ex2.approx.ftz.f32 %s1, %y;
    setp.ne.f32 %p_ovis, %mo, %ninf;
    mov.f32 %s2, 0f00000000;
    @%p_ovis sub.rn.f32 %diff, %mo, %mp;
    @%p_ovis mul.rn.f32 %y, %diff, %log2e;
    @%p_ovis ex2.approx.ftz.f32 %s2, %y;
    mul.rn.f32 %wcur, %do, %s2;
    fma.rn.f32 %dt, %dt, %s1, %wcur;
    mov.f32 %mt, %mp;

    shfl.sync.bfly.b32 %mo, %mt, 2, 31, %fullmask;
    shfl.sync.bfly.b32 %do, %dt, 2, 31, %fullmask;
    max.f32 %mp, %mt, %mo;
    setp.ne.f32 %p_mvis, %mt, %ninf;
    mov.f32 %s1, 0f00000000;
    @%p_mvis sub.rn.f32 %diff, %mt, %mp;
    @%p_mvis mul.rn.f32 %y, %diff, %log2e;
    @%p_mvis ex2.approx.ftz.f32 %s1, %y;
    setp.ne.f32 %p_ovis, %mo, %ninf;
    mov.f32 %s2, 0f00000000;
    @%p_ovis sub.rn.f32 %diff, %mo, %mp;
    @%p_ovis mul.rn.f32 %y, %diff, %log2e;
    @%p_ovis ex2.approx.ftz.f32 %s2, %y;
    mul.rn.f32 %wcur, %do, %s2;
    fma.rn.f32 %dt, %dt, %s1, %wcur;
    mov.f32 %mt, %mp;

    shfl.sync.bfly.b32 %mo, %mt, 1, 31, %fullmask;
    shfl.sync.bfly.b32 %do, %dt, 1, 31, %fullmask;
    max.f32 %mp, %mt, %mo;
    setp.ne.f32 %p_mvis, %mt, %ninf;
    mov.f32 %s1, 0f00000000;
    @%p_mvis sub.rn.f32 %diff, %mt, %mp;
    @%p_mvis mul.rn.f32 %y, %diff, %log2e;
    @%p_mvis ex2.approx.ftz.f32 %s1, %y;
    setp.ne.f32 %p_ovis, %mo, %ninf;
    mov.f32 %s2, 0f00000000;
    @%p_ovis sub.rn.f32 %diff, %mo, %mp;
    @%p_ovis mul.rn.f32 %y, %diff, %log2e;
    @%p_ovis ex2.approx.ftz.f32 %s2, %y;
    mul.rn.f32 %wcur, %do, %s2;
    fma.rn.f32 %dt, %dt, %s1, %wcur;
    mov.f32 %mt, %mp;

    @!%p_l0 bra SKIP_W0;
    setp.gt.f32 %p_posd, %dt, 0f00000000;
    mov.f32 %invd, 0f00000000;
    @%p_posd rcp.rn.f32 %invd, %dt;
    st.shared.f32 [smem_m], %mt;
    st.shared.f32 [smem_d], %invd;
SKIP_W0:
    bar.sync 0;

    ld.shared.f32 %mrow, [smem_m];
    ld.shared.f32 %invd, [smem_d];
    setp.gt.f32 %p_nz, %invd, 0f00000000;

    mov.u32 %c, %rtid;
    setp.ge.u32 %p_oob, %c, %N;
    @%p_oob bra EXIT;

    mov.f32 %prob, 0f00000000;
    @!%p_has0 bra W0_STORE;
    @!%p_nz bra W0_STORE;
    setp.ne.f32 %p_vis, %x0, %ninf;
    @!%p_vis bra W0_STORE;
    sub.rn.f32 %diff, %x0, %mrow;
    mul.rn.f32 %y, %diff, %log2e;
    ex2.approx.ftz.f32 %wcur, %y;
    mul.rn.f32 %prob, %wcur, %invd;
W0_STORE:
    add.u32 %idx, %row_off, %c;
    mul.wide.u32 %byte_off, %idx, 4;
    add.u64 %addr, %o_base, %byte_off;
    st.global.f32 [%addr], %prob;

    add.u32 %c, %c, 256;
LOOP2:
    setp.ge.u32 %p_oob, %c, %N;
    @%p_oob bra EXIT;

    add.u32 %idx, %row_off, %c;
    mul.wide.u32 %byte_off, %idx, 4;
    mov.f32 %prob, 0f00000000;
    setp.lt.u32 %p_vis, %c, %effN;
    @!%p_vis bra L2_STORE;
    @!%p_nz bra L2_STORE;
    add.u64 %addr, %x_base, %byte_off;
    ld.global.f32 %x, [%addr];
    setp.ne.f32 %p_mvis, %x, %ninf;
    @!%p_mvis bra L2_STORE;
    sub.rn.f32 %diff, %x, %mrow;
    mul.rn.f32 %y, %diff, %log2e;
    ex2.approx.ftz.f32 %wcur, %y;
    mul.rn.f32 %prob, %wcur, %invd;
L2_STORE:
    add.u64 %addr, %o_base, %byte_off;
    st.global.f32 [%addr], %prob;
    add.u32 %c, %c, 256;
    bra LOOP2;

EXIT:
    ret;
}
"""

PTX_SOFTMAX_BWD = r"""
.version 8.0
.target sm_75
.address_size 64

.visible .entry rattle_softmax_bwd_vjp(
    .param .u64 p_P,
    .param .u64 p_G,
    .param .u64 p_dX,
    .param .u32 p_B,
    .param .u32 p_N
) {
    .shared .align 4 .f32 smem_dot[8];

    .reg .u32 %rtid, %bid, %B, %N, %c, %warp, %lane, %row_off, %idx, %s_off, %s_base, %s_ptr, %fullmask;
    .reg .u64 %p_base, %g_base, %dx_base, %byte_off, %addr;
    .reg .f32 %dot, %o, %p0, %g0, %pv, %gv, %drow, %diff, %dxv;
    .reg .pred %p_oob, %p_has0, %p_nz, %p_l0, %p_w0, %p_w8;

    mov.u32 %bid, %ctaid.x;
    ld.param.u32 %B, [p_B];
    setp.ge.u32 %p_oob, %bid, %B;
    @%p_oob bra EXIT;

    mov.u32 %rtid, %tid.x;
    ld.param.u32 %N, [p_N];
    ld.param.u64 %p_base, [p_P];
    ld.param.u64 %g_base, [p_G];
    ld.param.u64 %dx_base, [p_dX];

    mul.lo.u32 %row_off, %bid, %N;
    mov.f32 %dot, 0f00000000;
    mov.f32 %p0, 0f00000000;
    mov.f32 %g0, 0f00000000;

    mov.u32 %c, %rtid;
    setp.lt.u32 %p_has0, %rtid, %N;
    @!%p_has0 bra L1_END;

    add.u32 %idx, %row_off, %c;
    mul.wide.u32 %byte_off, %idx, 4;
    add.u64 %addr, %p_base, %byte_off; ld.global.f32 %p0, [%addr];
    add.u64 %addr, %g_base, %byte_off; ld.global.f32 %g0, [%addr];
    setp.ne.f32 %p_nz, %p0, 0f00000000;
    @%p_nz fma.rn.f32 %dot, %p0, %g0, %dot;

    add.u32 %c, %c, 256;
L1:
    setp.ge.u32 %p_oob, %c, %N;
    @%p_oob bra L1_END;
    add.u32 %idx, %row_off, %c;
    mul.wide.u32 %byte_off, %idx, 4;
    add.u64 %addr, %p_base, %byte_off; ld.global.f32 %pv, [%addr];
    add.u64 %addr, %g_base, %byte_off; ld.global.f32 %gv, [%addr];
    setp.ne.f32 %p_nz, %pv, 0f00000000;
    @%p_nz fma.rn.f32 %dot, %pv, %gv, %dot;
    add.u32 %c, %c, 256;
    bra L1;
L1_END:

    mov.u32 %fullmask, 0xffffffff;
    shfl.sync.bfly.b32 %o, %dot, 16, 31, %fullmask; add.rn.f32 %dot, %dot, %o;
    shfl.sync.bfly.b32 %o, %dot, 8, 31, %fullmask;  add.rn.f32 %dot, %dot, %o;
    shfl.sync.bfly.b32 %o, %dot, 4, 31, %fullmask;  add.rn.f32 %dot, %dot, %o;
    shfl.sync.bfly.b32 %o, %dot, 2, 31, %fullmask;  add.rn.f32 %dot, %dot, %o;
    shfl.sync.bfly.b32 %o, %dot, 1, 31, %fullmask;  add.rn.f32 %dot, %dot, %o;

    shr.u32 %warp, %rtid, 5;
    and.b32 %lane, %rtid, 31;
    setp.eq.u32 %p_l0, %lane, 0;
    @!%p_l0 bra SKIP_WSTORE;
    shl.b32 %s_off, %warp, 2;
    mov.u32 %s_base, smem_dot; add.u32 %s_ptr, %s_base, %s_off; st.shared.f32 [%s_ptr], %dot;
SKIP_WSTORE:
    bar.sync 0;

    setp.eq.u32 %p_w0, %warp, 0;
    @!%p_w0 bra SKIP_W0;
    setp.lt.u32 %p_w8, %lane, 8;
    mov.f32 %dot, 0f00000000;
    @!%p_w8 bra W0_SUM;
    shl.b32 %s_off, %lane, 2;
    mov.u32 %s_base, smem_dot; add.u32 %s_ptr, %s_base, %s_off; ld.shared.f32 %dot, [%s_ptr];
W0_SUM:
    shfl.sync.bfly.b32 %o, %dot, 4, 31, %fullmask; add.rn.f32 %dot, %dot, %o;
    shfl.sync.bfly.b32 %o, %dot, 2, 31, %fullmask; add.rn.f32 %dot, %dot, %o;
    shfl.sync.bfly.b32 %o, %dot, 1, 31, %fullmask; add.rn.f32 %dot, %dot, %o;
    @%p_l0 st.shared.f32 [smem_dot], %dot;
SKIP_W0:
    bar.sync 0;

    ld.shared.f32 %drow, [smem_dot];

    @!%p_has0 bra EXIT;
    mov.f32 %dxv, 0f00000000;
    setp.ne.f32 %p_nz, %p0, 0f00000000;
    @!%p_nz bra W0_ST;
    sub.rn.f32 %diff, %g0, %drow;
    mul.rn.f32 %dxv, %p0, %diff;
W0_ST:
    add.u32 %idx, %row_off, %rtid;
    mul.wide.u32 %byte_off, %idx, 4;
    add.u64 %addr, %dx_base, %byte_off;
    st.global.f32 [%addr], %dxv;

    add.u32 %c, %rtid, 256;
L2:
    setp.ge.u32 %p_oob, %c, %N;
    @%p_oob bra EXIT;
    add.u32 %idx, %row_off, %c;
    mul.wide.u32 %byte_off, %idx, 4;
    add.u64 %addr, %p_base, %byte_off; ld.global.f32 %pv, [%addr];
    mov.f32 %dxv, 0f00000000;
    setp.ne.f32 %p_nz, %pv, 0f00000000;
    @!%p_nz bra L2_ST;
    add.u64 %addr, %g_base, %byte_off; ld.global.f32 %gv, [%addr];
    sub.rn.f32 %diff, %gv, %drow;
    mul.rn.f32 %dxv, %pv, %diff;
L2_ST:
    add.u64 %addr, %dx_base, %byte_off;
    st.global.f32 [%addr], %dxv;
    add.u32 %c, %c, 256;
    bra L2;

EXIT:
    ret;
}
"""

def assemble_and_extract(name, ptx_src, entry):
    p_ptx = WORK / f"{name}.ptx"
    p_cubin = WORK / f"{name}.cubin"
    p_ptx.write_text(ptx_src)
    r = subprocess.run(
        ["/usr/local/cuda/bin/ptxas", "-arch=sm_75", "-O3", "-v", str(p_ptx), "-o", str(p_cubin)],
        capture_output=True, text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"ptxas failed for {name}:\n{r.stdout}\n{r.stderr}")
    dis = subprocess.check_output(["/usr/local/cuda/bin/nvdisasm", "-hex", str(p_cubin)], text=True)
    cub = p_cubin.read_bytes()
    # Extract exact .text bytes by parsing ELF64 section header table!
    e_shoff = int.from_bytes(cub[40:48], "little")
    e_shentsize = int.from_bytes(cub[58:60], "little")
    e_shnum = int.from_bytes(cub[60:62], "little")
    e_shstrndx = int.from_bytes(cub[62:64], "little")
    shstr_hdr = cub[e_shoff + e_shstrndx * e_shentsize : e_shoff + (e_shstrndx + 1) * e_shentsize]
    shstr_off = int.from_bytes(shstr_hdr[24:32], "little")
    shstr_sz = int.from_bytes(shstr_hdr[32:40], "little")
    shstr = cub[shstr_off : shstr_off + shstr_sz]
    text_sec = None
    for i in range(e_shnum):
        hdr = cub[e_shoff + i * e_shentsize : e_shoff + (i + 1) * e_shentsize]
        sh_name = int.from_bytes(hdr[0:4], "little")
        end = shstr.index(0, sh_name)
        sname = shstr[sh_name:end].decode()
        sh_off = int.from_bytes(hdr[24:32], "little")
        sh_sz = int.from_bytes(hdr[32:40], "little")
        if sname == f".text.{entry}":
            text_sec = (sname, sh_off, sh_sz)
            break
    assert text_sec is not None, f"Could not find .text.{entry}"
    _, toff, tsz = text_sec
    text_bytes = cub[toff : toff + tsz]
    # Build zero-text metadata scaffold (ZERO executable bytes!)
    sc = bytearray(cub)
    sc[toff : toff + tsz] = bytes(tsz)
    assert sc[toff : toff + tsz] == bytes(tsz)
    # Parse 128-bit slots (lo64, hi64)
    slots = []
    for k in range(0, tsz, 16):
        lo = int.from_bytes(text_bytes[k : k + 8], "little")
        hi = int.from_bytes(text_bytes[k + 8 : k + 16], "little")
        slots.append([lo, hi])
    # Collect BAR.SYNC slot indices from nvdisasm
    bar_slots = []
    for line in dis.splitlines():
        m = re.match(r"\s*/\*([0-9a-fA-F]+)\*/\s+(.*)", line)
        if m and "BAR.SYNC" in m.group(2):
            bar_slots.append(int(m.group(1), 16) // 16)
    return {
        "name": name,
        "entry": entry,
        "ptxas_info": (r.stdout + r.stderr).strip(),
        "cubin_bytes": len(cub),
        "cubin_sha256": hashlib.sha256(cub).hexdigest(),
        "text_offset": toff,
        "text_bytes": tsz,
        "n_slots": len(slots),
        "text_sha256": hashlib.sha256(text_bytes).hexdigest(),
        "scaffold_sha256": hashlib.sha256(sc).hexdigest(),
        "scaffold_hex": sc.hex(),
        "slots": slots,
        "bar_sync_slots": bar_slots,
        "has_shfl_bfly": "SHFL.BFLY" in dis,
        "has_mufu_ex2": "MUFU.EX2" in dis,
        "has_bar_sync": "BAR.SYNC" in dis,
        "disasm_lines": len(dis.splitlines()),
    }

fwd_info = assemble_and_extract("online_softmax_fwd", PTX_ONLINE_FWD, "rattle_online_softmax_fwd")
bwd_info = assemble_and_extract("softmax_bwd_vjp", PTX_SOFTMAX_BWD, "rattle_softmax_bwd_vjp")

# Smoke-test BOTH cubins immediately on physical GTX 1650!
torch.cuda.init()
_ = torch.zeros(1, device="cuda")
cu = C.CDLL("libcuda.so.1")
def load_fn(path, entry):
    mod = C.c_void_p()
    assert cu.cuModuleLoadData(C.byref(mod), Path(path).read_bytes()) == 0
    fn = C.c_void_p()
    assert cu.cuModuleGetFunction(C.byref(fn), mod, entry.encode()) == 0
    return mod, fn

def launch(fn, grid, block, params):
    arr = (C.c_void_p * len(params))(*[C.cast(C.byref(p), C.c_void_p) for p in params])
    assert cu.cuLaunchKernel(fn, grid[0], 1, 1, block[0], 1, 1, 0, C.c_void_p(0), arr, C.c_void_p(0)) == 0
    assert cu.cuCtxSynchronize() == 0

_, fn_fwd = load_fn(WORK / "online_softmax_fwd.cubin", "rattle_online_softmax_fwd")
_, fn_bwd = load_fn(WORK / "softmax_bwd_vjp.cubin", "rattle_softmax_bwd_vjp")

rng = np.random.default_rng(7)
smoke = {}
for N in [31, 32, 256, 513, 1024, 4096]:
    B = 16
    x = rng.normal(0.0, 5.0, (B, N)).astype(np.float32)
    g = rng.normal(0.0, 3.0, (B, N)).astype(np.float32)
    # Make row 0 all -inf (all-masked test!) and row 1 causal-like -inf half masked
    x[0, :] = -np.inf
    x[1, N // 2 :] = -np.inf
    tx = torch.from_numpy(x).cuda()
    tp = torch.empty_like(tx)
    tg = torch.from_numpy(g).cuda()
    tdx = torch.empty_like(tx)
    launch(fn_fwd, (B,), (256,), [C.c_uint64(tx.data_ptr()), C.c_uint64(tp.data_ptr()), C.c_uint32(B), C.c_uint32(N), C.c_uint32(0)])
    launch(fn_bwd, (B,), (256,), [C.c_uint64(tp.data_ptr()), C.c_uint64(tg.data_ptr()), C.c_uint64(tdx.data_ptr()), C.c_uint32(B), C.c_uint32(N)])
    p_got = tp.cpu().numpy()
    dx_got = tdx.cpu().numpy()
    # Exact FP64 reference
    p_ref = np.zeros((B, N), dtype=np.float64)
    dx_ref = np.zeros((B, N), dtype=np.float64)
    for b in range(B):
        vis = ~np.isneginf(x[b])
        if np.any(vis):
            xv = x[b, vis].astype(np.float64)
            e = np.exp(xv - np.max(xv))
            pv = e / np.sum(e)
            p_ref[b, vis] = pv
            gv = g[b, vis].astype(np.float64)
            dx_ref[b, vis] = pv * (gv - np.sum(pv * gv))
    smoke[str(N)] = {
        "max_abs_p": float(np.max(np.abs(p_got.astype(np.float64) - p_ref))),
        "max_abs_dx": float(np.max(np.abs(dx_got.astype(np.float64) - dx_ref))),
        "all_masked_zero": bool(np.all(p_got[0] == 0.0) and np.all(dx_got[0] == 0.0)),
    }

(WORK / "extracted_sass_specs.json").write_text(json.dumps({"fwd": fwd_info, "bwd": bwd_info, "smoke": smoke}, indent=2))
summary = {
    "fwd": {k: v for k, v in fwd_info.items() if k not in ("scaffold_hex", "slots")},
    "bwd": {k: v for k, v in bwd_info.items() if k not in ("scaffold_hex", "slots")},
    "smoke": smoke,
}
print(json.dumps(summary, indent=2))
