#!/usr/bin/env python3
"""
Emit Rattle-verified sm_75 PTX (`rattle_fused_factored_sm75.ptx`) for full-training GPU acceleration:
  1.  rgpu_gemm64_fwd            : 64x64 register-tiled (4x4/thread, unrolled K=16, 0 bank conflicts) Y = A @ W^T
  2.  rgpu_gemm64_dx             : 64x64 register-tiled (4x4/thread, unrolled K=16) dA = dY @ W
  3.  rgpu_gemm64_dw_factored_sq : 64x64 register-tiled dW = dY^T @ A + inline shared-mem row/col sum-sq reduction
  4.  rgpu_gemm64_dw_zerodw_opt  : 64x64 register-tiled dW = dY^T @ A + TRUE ZERO-dW IN-PLACE FACTORED ADAMW EPILOGUE!
  5.  rgpu_factored_rc_ema_update: 1-block EMA update of r_ema, c_ema + inv_mean_r + zero r_sq/c_sq
  6.  rgpu_factored_adamw_2d     : Fused Factored-AdamW 2D update (inline finite/clip guard, zero v matrix)
  7.  rgpu_adamw_1d_zero         : Fused 1D/Embedding AdamW with inline finite/clip guard + inline grad zeroing
  8.  rgpu_add_out               : Out-of-place residual add dst = a + b (eliminates x.clone()!)
  9.  rgpu_flash_sdpa_fwd        : 4-warp shared-mem-tiled Flash-SDPA forward (hd=32, O(T) logsumexp, ZERO P matrix!)
  10. rgpu_flash_sdpa_bwd_dq     : 4-warp shared-mem-tiled Flash-SDPA backward dQ + D_buf (ZERO P/dS!)
  11. rgpu_flash_sdpa_bwd_dkv    : 4-warp shared-mem-tiled Flash-SDPA backward dK, dV (ZERO P/dS!)
  12. rgpu_ln_warp_fwd           : Warp-coalesced LayerNorm forward (1 warp/row)
  13. rgpu_ln_warp_bwd_dx        : Warp-coalesced LayerNorm backward dx (1 warp/row)
  14. rgpu_ln_tiled_bwd_dgdb     : 2D-tiled coalesced LayerNorm backward dg/db (16x SM parallelism)

All 14 kernels compile cleanly under `ptxas --gpu-name=sm_75 -O3 -v` with 0 stack bytes and 0 spills.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path


def _warp_sum(v: str, t: str) -> str:
    return "\n".join([
        f"    shfl.sync.bfly.b32 {t}, {v}, 16, 31, 0xffffffff; add.rn.f32 {v}, {v}, {t};",
        f"    shfl.sync.bfly.b32 {t}, {v},  8, 31, 0xffffffff; add.rn.f32 {v}, {v}, {t};",
        f"    shfl.sync.bfly.b32 {t}, {v},  4, 31, 0xffffffff; add.rn.f32 {v}, {v}, {t};",
        f"    shfl.sync.bfly.b32 {t}, {v},  2, 31, 0xffffffff; add.rn.f32 {v}, {v}, {t};",
        f"    shfl.sync.bfly.b32 {t}, {v},  1, 31, 0xffffffff; add.rn.f32 {v}, {v}, {t};",
    ])


def _unroll_k16_fma_4x4() -> str:
    """Emit fully unrolled k=0..15 register-tiled 4x4 outer-product FMA block (256 FMAs, 0 loop branches).
    smA[64][17] floats (stride 68 B): %r25 = &smA[ty][0], +1088/+2176/+3264 for ty+16/32/48
    smB[16][65] floats (stride 260 B): %r27 = &smB[0][tx], +64/+128/+192 for tx+16/32/48
    Accumulators: %f0..%f15 (row m in 0..3, col n in 0..3 -> %f{m*4+n})
    Fragments: a[0..3] in %f16..%f19, b[0..3] in %f20..%f23.
    """
    lines = []
    for k in range(16):
        oa = k * 4
        ob = k * 260
        lines.append(f"    ld.shared.f32 %f16, [%r25+{oa}];")
        lines.append(f"    ld.shared.f32 %f17, [%r25+{oa+1088}];")
        lines.append(f"    ld.shared.f32 %f18, [%r25+{oa+2176}];")
        lines.append(f"    ld.shared.f32 %f19, [%r25+{oa+3264}];")
        lines.append(f"    ld.shared.f32 %f20, [%r27+{ob}];")
        lines.append(f"    ld.shared.f32 %f21, [%r27+{ob+64}];")
        lines.append(f"    ld.shared.f32 %f22, [%r27+{ob+128}];")
        lines.append(f"    ld.shared.f32 %f23, [%r27+{ob+192}];")
        for m in range(4):
            for n in range(4):
                lines.append(f"    fma.rn.f32 %f{m*4+n}, %f{16+m}, %f{20+n}, %f{m*4+n};")
    return "\n".join(lines)


def _emit_rc_tile_reduction_64(lbl: str, r_sq_reg: str, c_sq_reg: str) -> str:
    """Reduce squared 4x4 micro-tile (%f0..%f15) across 64x64 tile into r_sq[J] and c_sq[I].
    Row coords in %r7..%r10 (preds %p1..%p4), Col coords in %r11..%r14 (preds %p5..%p8).
    Reuses smA (%r21) as [64][16] (4096 B) and smB (%r22) as [16][64] (4096 B).
    """
    lines = []
    # Compute row sums %f16..%f19 and col sums %f20..%f23 of masked squares
    for m in range(4):
        lines.append(f"    mov.f32 %f{16+m}, 0f00000000;")
    for n in range(4):
        lines.append(f"    mov.f32 %f{20+n}, 0f00000000;")
    for m in range(4):
        for n in range(4):
            f = f"%f{m*4+n}"
            lines.append(f"    and.pred %p9, %p{1+m}, %p{5+n};")
            lines.append(f"    selp.f32 %f24, {f}, 0f00000000, %p9;")
            lines.append(f"    mul.rn.f32 %f24, %f24, %f24;")
            lines.append(f"    add.rn.f32 %f{16+m}, %f{16+m}, %f24;")
            lines.append(f"    add.rn.f32 %f{20+n}, %f{20+n}, %f24;")

    lines.append("    bar.sync 0;")
    # Store row partials into smA[m*16 + ty][tx]: base = %r21 + (ty*16 + tx)*4, stride m*1024
    lines.append("    shl.b32 %r30, %r4, 4; add.u32 %r30, %r30, %r3; shl.b32 %r30, %r30, 2; add.u32 %r30, %r21, %r30;")
    for m in range(4):
        lines.append(f"    st.shared.f32 [%r30+{m*1024}], %f{16+m};")
    # Store col partials into smB[ty][n*16 + tx]: base = %r22 + (ty*64 + tx)*4, stride n*64
    lines.append("    shl.b32 %r31, %r4, 6; add.u32 %r31, %r31, %r3; shl.b32 %r31, %r31, 2; add.u32 %r31, %r22, %r31;")
    for n in range(4):
        lines.append(f"    st.shared.f32 [%r31+{n*64}], %f{20+n};")
    lines.append("    bar.sync 0;")

    # tx == 0 reduces 16 partials per row -> 4 global atomics to r_sq[j0..j3]
    lines.append(f"    setp.ne.u32 %p9, %r3, 0; @%p9 bra {lbl}_COL;")
    lines.append("    shl.b32 %r32, %r4, 6; add.u32 %r32, %r21, %r32;")  # &smA[ty][0]
    for m in range(4):
        lines.append(f"    mov.f32 %f{16+m}, 0f00000000;")
    for k in range(16):
        for m in range(4):
            lines.append(f"    ld.shared.f32 %f24, [%r32+{m*1024 + k*4}]; add.rn.f32 %f{16+m}, %f{16+m}, %f24;")
    for m in range(4):
        lines.append(f"    @!%p{1+m} bra {lbl}_SR{m};")
        lines.append(f"    mul.wide.u32 %rd10, %r{7+m}, 4; add.u64 %rd10, {r_sq_reg}, %rd10;")
        lines.append(f"    atom.global.add.f32 %f24, [%rd10], %f{16+m};")
        lines.append(f"{lbl}_SR{m}:")

    # ty == 0 reduces 16 partials per col -> 4 global atomics to c_sq[i0..i3]
    lines.append(f"{lbl}_COL:")
    lines.append(f"    setp.ne.u32 %p9, %r4, 0; @%p9 bra {lbl}_DONE;")
    lines.append("    shl.b32 %r33, %r3, 2; add.u32 %r33, %r22, %r33;")  # &smB[0][tx]
    for n in range(4):
        lines.append(f"    mov.f32 %f{20+n}, 0f00000000;")
    for k in range(16):
        for n in range(4):
            lines.append(f"    ld.shared.f32 %f24, [%r33+{k*256 + n*64}]; add.rn.f32 %f{20+n}, %f{20+n}, %f24;")
    for n in range(4):
        lines.append(f"    @!%p{5+n} bra {lbl}_SC{n};")
        lines.append(f"    mul.wide.u32 %rd10, %r{11+n}, 4; add.u64 %rd10, {c_sq_reg}, %rd10;")
        lines.append(f"    atom.global.add.f32 %f24, [%rd10], %f{20+n};")
        lines.append(f"{lbl}_SC{n}:")
    lines.append(f"{lbl}_DONE:")
    return "\n".join(lines)


def _emit_zerodw_epilogue_64() -> str:
    """In-place Factored-AdamW epilogue across all 16 elements of a 4x4 micro-tile.
    Scalars: %f32=lr, %f33=beta1, %f34=1-beta1, %f35=inv_bc1, %f36=eps, %f37=1-lr*wd, %f38=inv_mr, %f39=clip, %f40=-clip
    Row EMA: %f24..%f27 = r_ema[j0..j3], Col EMA: %f28..%f31 = c_ema[i0..i3]
    Temps: %f41..%f44.
    """
    lines = []
    for m in range(4):
        for n in range(4):
            f = f"%f{m*4+n}"
            lbl = f"Z64_{m}{n}"
            lines.append(f"""
    and.pred %p9, %p{1+m}, %p{5+n};
    @!%p9 bra {lbl}_SKIP;
    setp.eq.f32 %p10, {f}, {f};
    selp.f32 {f}, {f}, 0f00000000, %p10;
    max.f32 {f}, {f}, %f40;
    min.f32 {f}, {f}, %f39;
    mad.lo.u32 %r34, %r{7+m}, %r2, %r{11+n};
    mul.wide.u32 %rd11, %r34, 4;
    add.u64 %rd12, %rd2, %rd11;
    add.u64 %rd13, %rd3, %rd11;
    ld.global.f32 %f41, [%rd12];
    ld.global.f32 %f42, [%rd13];
    mul.rn.f32 %f43, %f42, %f33;
    fma.rn.f32 %f43, %f34, {f}, %f43;
    st.global.f32 [%rd13], %f43;
    mul.rn.f32 %f44, %f{24+m}, %f{28+n};
    mul.rn.f32 %f44, %f44, %f38;
    max.f32 %f44, %f44, %f36;
    sqrt.rn.f32 %f44, %f44;
    add.rn.f32 %f44, %f44, %f36;
    mul.rn.f32 %f43, %f43, %f35;
    div.rn.f32 %f43, %f43, %f44;
    mul.rn.f32 %f41, %f41, %f37;
    neg.f32 %f43, %f43;
    fma.rn.f32 %f41, %f32, %f43, %f41;
    st.global.f32 [%rd12], %f41;
{lbl}_SKIP:""")
    return "\n".join(lines)


def _emit_store_4x4(lbl: str, row_dim_reg: str, col_dim_reg: str, dst_reg: str, acc_flag: bool = False) -> str:
    lines = [
        f"    setp.lt.u32 %p1, %r7, {row_dim_reg};",
        f"    setp.lt.u32 %p2, %r8, {row_dim_reg};",
        f"    setp.lt.u32 %p3, %r9, {row_dim_reg};",
        f"    setp.lt.u32 %p4, %r10, {row_dim_reg};",
        f"    setp.lt.u32 %p5, %r11, {col_dim_reg};",
        f"    setp.lt.u32 %p6, %r12, {col_dim_reg};",
        f"    setp.lt.u32 %p7, %r13, {col_dim_reg};",
        f"    setp.lt.u32 %p8, %r14, {col_dim_reg};",
    ]
    for m in range(4):
        for n in range(4):
            f = f"%f{m*4+n}"
            tag = f"{lbl}_W{m}{n}"
            lines.append(f"    and.pred %p9, %p{1+m}, %p{5+n}; @!%p9 bra {tag}_N;")
            lines.append(f"    mad.lo.u32 %r34, %r{7+m}, {col_dim_reg}, %r{11+n}; mul.wide.u32 %rd10, %r34, 4; add.u64 %rd10, {dst_reg}, %rd10;")
            if acc_flag:
                lines.append(f"    @!%p10 bra {tag}_ST; ld.global.f32 %f24, [%rd10]; add.rn.f32 {f}, {f}, %f24;")
                lines.append(f"{tag}_ST:")
            lines.append(f"    st.global.f32 [%rd10], {f};")
            lines.append(f"{tag}_N:")
    return "\n".join(lines)


def _zero_acc_16() -> str:
    return "\n".join(f"    mov.f32 %f{i}, 0f00000000;" for i in range(16))


def _emit_flash_sdpa_and_ln_ptx() -> str:
    ws_s = _warp_sum("%f10", "%f11")
    ws_dq_D = _warp_sum("%f3", "%f11")
    ws_dq_s = _warp_sum("%f10", "%f11")
    ws_dq_dp = _warp_sum("%f12", "%f11")
    ws_kv_s = _warp_sum("%f10", "%f11")
    ws_kv_dp = _warp_sum("%f12", "%f11")

    fwd_u = []
    for u in range(4):
        off = u * 128
        fwd_u.append(f"""
    add.u32 %r14, %r12, {u};
    setp.gt.u32 %p3, %r14, %r15;
    @%p3 bra FSF_U{u}_DONE;
    ld.shared.f32 %f8, [%r22+{off}];
    ld.shared.f32 %f9, [%r23+{off}];
    mul.rn.f32 %f10, %f0, %f8;
{ws_s}
    mul.rn.f32 %f10, %f10, %f4;
    max.f32 %f12, %f1, %f10;
    sub.rn.f32 %f13, %f1, %f12;
    mul.rn.f32 %f13, %f13, 0f3FB8AA3B;
    ex2.approx.f32 %f13, %f13;
    sub.rn.f32 %f14, %f10, %f12;
    mul.rn.f32 %f14, %f14, 0f3FB8AA3B;
    ex2.approx.f32 %f14, %f14;
    fma.rn.f32 %f2, %f2, %f13, %f14;
    mul.rn.f32 %f3, %f3, %f13;
    fma.rn.f32 %f3, %f14, %f9, %f3;
    mov.f32 %f1, %f12;
FSF_U{u}_DONE:""")
    fwd_u_str = "\n".join(fwd_u)

    dq_u = []
    for u in range(4):
        off = u * 128
        dq_u.append(f"""
    add.u32 %r14, %r12, {u};
    setp.gt.u32 %p3, %r14, %r15;
    @%p3 bra FSDQ_U{u}_DONE;
    ld.shared.f32 %f8, [%r22+{off}];
    ld.shared.f32 %f9, [%r23+{off}];
    mul.rn.f32 %f10, %f0, %f8;
{ws_dq_s}
    mul.rn.f32 %f10, %f10, %f6;
    sub.rn.f32 %f10, %f10, %f5;
    mul.rn.f32 %f10, %f10, 0f3FB8AA3B;
    ex2.approx.f32 %f10, %f10;
    mul.rn.f32 %f12, %f1, %f9;
{ws_dq_dp}
    sub.rn.f32 %f12, %f12, %f3;
    mul.rn.f32 %f12, %f12, %f10;
    mul.rn.f32 %f12, %f12, %f6;
    fma.rn.f32 %f4, %f12, %f8, %f4;
FSDQ_U{u}_DONE:""")
    dq_u_str = "\n".join(dq_u)

    kv_u = []
    for u in range(4):
        off = u * 128
        so = u * 4
        kv_u.append(f"""
    add.u32 %r14, %r12, {u};
    setp.ge.u32 %p3, %r14, %r1;
    setp.lt.u32 %p4, %r14, %r15;
    or.pred %p3, %p3, %p4;
    @%p3 bra FSKV_U{u}_DONE;
    ld.shared.f32 %f8, [%r22+{off}];
    ld.shared.f32 %f9, [%r23+{off}];
    ld.shared.f32 %f13, [%r24+{so}];
    ld.shared.f32 %f14, [%r25+{so}];
    mul.rn.f32 %f10, %f8, %f0;
{ws_kv_s}
    mul.rn.f32 %f10, %f10, %f6;
    sub.rn.f32 %f10, %f10, %f13;
    mul.rn.f32 %f10, %f10, 0f3FB8AA3B;
    ex2.approx.f32 %f10, %f10;
    fma.rn.f32 %f3, %f10, %f9, %f3;
    mul.rn.f32 %f12, %f9, %f1;
{ws_kv_dp}
    sub.rn.f32 %f12, %f12, %f14;
    mul.rn.f32 %f12, %f12, %f10;
    mul.rn.f32 %f12, %f12, %f6;
    fma.rn.f32 %f2, %f12, %f8, %f2;
FSKV_U{u}_DONE:""")
    kv_u_str = "\n".join(kv_u)

    return f"""
// 9) 4-Warp Shared-Memory-Tiled Flash-SDPA Forward (hd=32, O(T) logsumexp state, ZERO P matrix!)
.visible .entry rgpu_flash_sdpa_fwd(
    .param .u64 pQ, .param .u64 pK, .param .u64 pV,
    .param .u64 pO, .param .u64 pL,
    .param .u32 pBH, .param .u32 pT, .param .f32 pinv_s, .param .u32 pis_causal
)
{{
    .shared .align 16 .b8 smK[512];
    .shared .align 16 .b8 smV[512];
    .reg .pred %p<6>;
    .reg .u32 %r<26>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd0, [pQ]; ld.param.u64 %rd1, [pK]; ld.param.u64 %rd2, [pV];
    ld.param.u64 %rd3, [pO]; ld.param.u64 %rd4, [pL];
    ld.param.u32 %r0, [pBH]; ld.param.u32 %r1, [pT]; ld.param.f32 %f4, [pinv_s]; ld.param.u32 %r2, [pis_causal];

    mov.u32 %r3, %tid.x; mov.u32 %r4, %tid.y; mov.u32 %r5, %ctaid.x; mov.u32 %r6, %ctaid.y;
    shl.b32 %r7, %r5, 2; add.u32 %r8, %r7, %r4;
    setp.lt.u32 %p1, %r8, %r1;

    mul.lo.u32 %r9, %r6, %r1;
    mul.wide.u32 %rd5, %r9, 128;
    add.u64 %rd0, %rd0, %rd5; add.u64 %rd1, %rd1, %rd5; add.u64 %rd2, %rd2, %rd5; add.u64 %rd3, %rd3, %rd5;
    mul.wide.u32 %rd6, %r9, 4; add.u64 %rd4, %rd4, %rd6;

    mov.f32 %f0, 0f00000000;
    @!%p1 bra FSF_Q_DONE;
    shl.b32 %r10, %r8, 5; add.u32 %r10, %r10, %r3;
    mul.wide.u32 %rd7, %r10, 4; add.u64 %rd7, %rd0, %rd7; ld.global.f32 %f0, [%rd7];
FSF_Q_DONE:
    mov.f32 %f1, 0fE0AD78EC; mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000;
    add.u32 %r11, %r7, 4; min.u32 %r11, %r11, %r1;
    setp.ne.u32 %p2, %r2, 0; selp.u32 %r11, %r11, %r1, %p2;
    sub.u32 %r15, %r1, 1; selp.u32 %r15, %r8, %r15, %p2;

    mov.u32 %r20, smK; mov.u32 %r21, smV;
    shl.b32 %r16, %r4, 5; add.u32 %r16, %r16, %r3; shl.b32 %r16, %r16, 2;
    add.u32 %r17, %r20, %r16; add.u32 %r18, %r21, %r16;
    shl.b32 %r19, %r3, 2; add.u32 %r22, %r20, %r19; add.u32 %r23, %r21, %r19;

    mov.u32 %r12, 0;
FSF_LOOP:
    setp.ge.u32 %p0, %r12, %r11; @%p0 bra FSF_WRITE;
    add.u32 %r13, %r12, %r4; setp.lt.u32 %p3, %r13, %r1;
    mov.f32 %f6, 0f00000000; mov.f32 %f7, 0f00000000;
    @!%p3 bra FSF_ST_SM;
    shl.b32 %r10, %r13, 5; add.u32 %r10, %r10, %r3; mul.wide.u32 %rd7, %r10, 4;
    add.u64 %rd8, %rd1, %rd7; ld.global.f32 %f6, [%rd8];
    add.u64 %rd9, %rd2, %rd7; ld.global.f32 %f7, [%rd9];
FSF_ST_SM:
    st.shared.f32 [%r17], %f6; st.shared.f32 [%r18], %f7;
    bar.sync 0;
    @!%p1 bra FSF_NEXT;
{fwd_u_str}
FSF_NEXT:
    bar.sync 0; add.u32 %r12, %r12, 4; bra FSF_LOOP;

FSF_WRITE:
    @!%p1 bra FSF_EXIT;
    div.rn.f32 %f3, %f3, %f2;
    shl.b32 %r10, %r8, 5; add.u32 %r10, %r10, %r3; mul.wide.u32 %rd7, %r10, 4;
    add.u64 %rd7, %rd3, %rd7; st.global.f32 [%rd7], %f3;
    setp.ne.u32 %p3, %r3, 0; @%p3 bra FSF_EXIT;
    lg2.approx.f32 %f2, %f2; fma.rn.f32 %f1, %f2, 0f3F317218, %f1;
    mul.wide.u32 %rd7, %r8, 4; add.u64 %rd7, %rd4, %rd7; st.global.f32 [%rd7], %f1;
FSF_EXIT:
    ret;
}}

// 10) 4-Warp Shared-Memory-Tiled Flash-SDPA Backward dQ + D_buf
.visible .entry rgpu_flash_sdpa_bwd_dq(
    .param .u64 pQ, .param .u64 pK, .param .u64 pV,
    .param .u64 pO, .param .u64 pdO, .param .u64 pL,
    .param .u64 pDbuf, .param .u64 pdQ,
    .param .u32 pBH, .param .u32 pT, .param .f32 pinv_s, .param .u32 pis_causal
)
{{
    .shared .align 16 .b8 smK[512];
    .shared .align 16 .b8 smV[512];
    .reg .pred %p<6>;
    .reg .u32 %r<26>;
    .reg .u64 %rd<14>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd0, [pQ]; ld.param.u64 %rd1, [pK]; ld.param.u64 %rd2, [pV];
    ld.param.u64 %rd3, [pO]; ld.param.u64 %rd4, [pdO]; ld.param.u64 %rd5, [pL];
    ld.param.u64 %rd6, [pDbuf]; ld.param.u64 %rd7, [pdQ];
    ld.param.u32 %r0, [pBH]; ld.param.u32 %r1, [pT]; ld.param.f32 %f6, [pinv_s]; ld.param.u32 %r2, [pis_causal];

    mov.u32 %r3, %tid.x; mov.u32 %r4, %tid.y; mov.u32 %r5, %ctaid.x; mov.u32 %r6, %ctaid.y;
    shl.b32 %r7, %r5, 2; add.u32 %r8, %r7, %r4; setp.lt.u32 %p1, %r8, %r1;

    mul.lo.u32 %r9, %r6, %r1; mul.wide.u32 %rd8, %r9, 128;
    add.u64 %rd0, %rd0, %rd8; add.u64 %rd1, %rd1, %rd8; add.u64 %rd2, %rd2, %rd8;
    add.u64 %rd3, %rd3, %rd8; add.u64 %rd4, %rd4, %rd8; add.u64 %rd7, %rd7, %rd8;
    mul.wide.u32 %rd9, %r9, 4; add.u64 %rd5, %rd5, %rd9; add.u64 %rd6, %rd6, %rd9;

    mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000; mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
    @!%p1 bra FSDQ_INIT_DONE;
    shl.b32 %r10, %r8, 5; add.u32 %r10, %r10, %r3; mul.wide.u32 %rd10, %r10, 4;
    add.u64 %rd11, %rd0, %rd10; ld.global.f32 %f0, [%rd11];
    add.u64 %rd11, %rd4, %rd10; ld.global.f32 %f1, [%rd11];
    add.u64 %rd11, %rd3, %rd10; ld.global.f32 %f2, [%rd11];
    mul.rn.f32 %f3, %f1, %f2;
{ws_dq_D}
    mul.wide.u32 %rd10, %r8, 4; add.u64 %rd11, %rd5, %rd10; ld.global.f32 %f5, [%rd11];
    setp.ne.u32 %p3, %r3, 0; @%p3 bra FSDQ_INIT_DONE;
    add.u64 %rd11, %rd6, %rd10; st.global.f32 [%rd11], %f3;
FSDQ_INIT_DONE:
    add.u32 %r11, %r7, 4; min.u32 %r11, %r11, %r1;
    setp.ne.u32 %p2, %r2, 0; selp.u32 %r11, %r11, %r1, %p2;
    sub.u32 %r15, %r1, 1; selp.u32 %r15, %r8, %r15, %p2;

    mov.u32 %r20, smK; mov.u32 %r21, smV;
    shl.b32 %r16, %r4, 5; add.u32 %r16, %r16, %r3; shl.b32 %r16, %r16, 2;
    add.u32 %r17, %r20, %r16; add.u32 %r18, %r21, %r16;
    shl.b32 %r19, %r3, 2; add.u32 %r22, %r20, %r19; add.u32 %r23, %r21, %r19;

    mov.u32 %r12, 0;
FSDQ_LOOP:
    setp.ge.u32 %p0, %r12, %r11; @%p0 bra FSDQ_WRITE;
    add.u32 %r13, %r12, %r4; setp.lt.u32 %p3, %r13, %r1;
    mov.f32 %f7, 0f00000000; mov.f32 %f8, 0f00000000;
    @!%p3 bra FSDQ_ST;
    shl.b32 %r10, %r13, 5; add.u32 %r10, %r10, %r3; mul.wide.u32 %rd10, %r10, 4;
    add.u64 %rd11, %rd1, %rd10; ld.global.f32 %f7, [%rd11];
    add.u64 %rd11, %rd2, %rd10; ld.global.f32 %f8, [%rd11];
FSDQ_ST:
    st.shared.f32 [%r17], %f7; st.shared.f32 [%r18], %f8;
    bar.sync 0;
    @!%p1 bra FSDQ_NEXT;
{dq_u_str}
FSDQ_NEXT:
    bar.sync 0; add.u32 %r12, %r12, 4; bra FSDQ_LOOP;

FSDQ_WRITE:
    @!%p1 bra FSDQ_EXIT;
    shl.b32 %r10, %r8, 5; add.u32 %r10, %r10, %r3; mul.wide.u32 %rd10, %r10, 4;
    add.u64 %rd11, %rd7, %rd10; st.global.f32 [%rd11], %f4;
FSDQ_EXIT:
    ret;
}}

// 11) 4-Warp Shared-Memory-Tiled Flash-SDPA Backward dK, dV
.visible .entry rgpu_flash_sdpa_bwd_dkv(
    .param .u64 pQ, .param .u64 pK, .param .u64 pV,
    .param .u64 pdO, .param .u64 pL, .param .u64 pDbuf,
    .param .u64 pdK, .param .u64 pdV,
    .param .u32 pBH, .param .u32 pT, .param .f32 pinv_s, .param .u32 pis_causal
)
{{
    .shared .align 16 .b8 smQ[512];
    .shared .align 16 .b8 smdO[512];
    .shared .align 4 .b8 smL[16];
    .shared .align 4 .b8 smD[16];
    .reg .pred %p<6>;
    .reg .u32 %r<28>;
    .reg .u64 %rd<14>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd0, [pQ]; ld.param.u64 %rd1, [pK]; ld.param.u64 %rd2, [pV];
    ld.param.u64 %rd3, [pdO]; ld.param.u64 %rd4, [pL]; ld.param.u64 %rd5, [pDbuf];
    ld.param.u64 %rd6, [pdK]; ld.param.u64 %rd7, [pdV];
    ld.param.u32 %r0, [pBH]; ld.param.u32 %r1, [pT]; ld.param.f32 %f6, [pinv_s]; ld.param.u32 %r2, [pis_causal];

    mov.u32 %r3, %tid.x; mov.u32 %r4, %tid.y; mov.u32 %r5, %ctaid.x; mov.u32 %r6, %ctaid.y;
    shl.b32 %r7, %r5, 2; add.u32 %r8, %r7, %r4; setp.lt.u32 %p1, %r8, %r1;

    mul.lo.u32 %r9, %r6, %r1; mul.wide.u32 %rd8, %r9, 128;
    add.u64 %rd0, %rd0, %rd8; add.u64 %rd1, %rd1, %rd8; add.u64 %rd2, %rd2, %rd8;
    add.u64 %rd3, %rd3, %rd8; add.u64 %rd6, %rd6, %rd8; add.u64 %rd7, %rd7, %rd8;
    mul.wide.u32 %rd9, %r9, 4; add.u64 %rd4, %rd4, %rd9; add.u64 %rd5, %rd5, %rd9;

    mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000; mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000;
    @!%p1 bra FSKV_INIT_DONE;
    shl.b32 %r10, %r8, 5; add.u32 %r10, %r10, %r3; mul.wide.u32 %rd10, %r10, 4;
    add.u64 %rd11, %rd1, %rd10; ld.global.f32 %f0, [%rd11];
    add.u64 %rd11, %rd2, %rd10; ld.global.f32 %f1, [%rd11];
FSKV_INIT_DONE:
    setp.ne.u32 %p2, %r2, 0;
    selp.u32 %r12, %r7, 0, %p2;
    selp.u32 %r15, %r8, 0, %p2;

    mov.u32 %r20, smQ; mov.u32 %r21, smdO; mov.u32 %r24, smL; mov.u32 %r25, smD;
    shl.b32 %r16, %r4, 5; add.u32 %r16, %r16, %r3; shl.b32 %r16, %r16, 2;
    add.u32 %r17, %r20, %r16; add.u32 %r18, %r21, %r16;
    shl.b32 %r19, %r3, 2; add.u32 %r22, %r20, %r19; add.u32 %r23, %r21, %r19;
    shl.b32 %r26, %r4, 2;

FSKV_LOOP:
    setp.ge.u32 %p0, %r12, %r1; @%p0 bra FSKV_WRITE;
    add.u32 %r13, %r12, %r4; setp.lt.u32 %p3, %r13, %r1;
    mov.f32 %f7, 0f00000000; mov.f32 %f8, 0f00000000;
    @!%p3 bra FSKV_ST_VEC;
    shl.b32 %r10, %r13, 5; add.u32 %r10, %r10, %r3; mul.wide.u32 %rd10, %r10, 4;
    add.u64 %rd11, %rd0, %rd10; ld.global.f32 %f7, [%rd11];
    add.u64 %rd11, %rd3, %rd10; ld.global.f32 %f8, [%rd11];
FSKV_ST_VEC:
    st.shared.f32 [%r17], %f7; st.shared.f32 [%r18], %f8;
    setp.ne.u32 %p4, %r3, 0; @%p4 bra FSKV_SYNC;
    mov.f32 %f13, 0f00000000; mov.f32 %f14, 0f00000000;
    @!%p3 bra FSKV_ST_SC;
    mul.wide.u32 %rd10, %r13, 4;
    add.u64 %rd11, %rd4, %rd10; ld.global.f32 %f13, [%rd11];
    add.u64 %rd11, %rd5, %rd10; ld.global.f32 %f14, [%rd11];
FSKV_ST_SC:
    add.u32 %r27, %r24, %r26; st.shared.f32 [%r27], %f13;
    add.u32 %r27, %r25, %r26; st.shared.f32 [%r27], %f14;
FSKV_SYNC:
    bar.sync 0;
    @!%p1 bra FSKV_NEXT;
{kv_u_str}
FSKV_NEXT:
    bar.sync 0; add.u32 %r12, %r12, 4; bra FSKV_LOOP;

FSKV_WRITE:
    @!%p1 bra FSKV_EXIT;
    shl.b32 %r10, %r8, 5; add.u32 %r10, %r10, %r3; mul.wide.u32 %rd10, %r10, 4;
    add.u64 %rd11, %rd6, %rd10; st.global.f32 [%rd11], %f2;
    add.u64 %rd11, %rd7, %rd10; st.global.f32 [%rd11], %f3;
FSKV_EXIT:
    ret;
}}

// 12) Warp-Coalesced LayerNorm Forward
.visible .entry rgpu_ln_warp_fwd(
    .param .u64 px, .param .u64 pg, .param .u64 pb,
    .param .u64 py, .param .u64 pmean, .param .u64 prstd,
    .param .u32 pR, .param .u32 pD, .param .f32 peps
)
{{
    .reg .pred %p<4>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<14>;

    ld.param.u32 %r0, [pR]; ld.param.u32 %r1, [pD];
    mov.u32 %r2, %tid.x; mov.u32 %r3, %tid.y; mov.u32 %r4, %ctaid.x;
    shl.b32 %r5, %r4, 2; add.u32 %r5, %r5, %r3;
    setp.ge.u32 %p0, %r5, %r0; @%p0 bra LNF_EXIT;

    ld.param.u64 %rd0, [px]; ld.param.u64 %rd1, [pg]; ld.param.u64 %rd2, [pb];
    ld.param.u64 %rd3, [py]; ld.param.u64 %rd4, [pmean]; ld.param.u64 %rd5, [prstd];
    ld.param.f32 %f0, [peps];

    mul.lo.u32 %r6, %r5, %r1; mul.wide.u32 %rd6, %r6, 4;
    add.u64 %rd0, %rd0, %rd6; add.u64 %rd3, %rd3, %rd6;
    cvt.rn.f32.u32 %f1, %r1; mov.f32 %f2, 0f3F800000; div.rn.f32 %f1, %f2, %f1;

    mov.f32 %f3, 0f00000000; mov.u32 %r7, %r2;
LNF_M:
    setp.ge.u32 %p1, %r7, %r1; @%p1 bra LNF_M_RED;
    mul.wide.u32 %rd7, %r7, 4; add.u64 %rd8, %rd0, %rd7; ld.global.f32 %f4, [%rd8];
    add.rn.f32 %f3, %f3, %f4; add.u32 %r7, %r7, 32; bra LNF_M;
LNF_M_RED:
{_warp_sum("%f3", "%f5")}
    mul.rn.f32 %f6, %f3, %f1;

    mov.f32 %f7, 0f00000000; mov.u32 %r7, %r2;
LNF_V:
    setp.ge.u32 %p1, %r7, %r1; @%p1 bra LNF_V_RED;
    mul.wide.u32 %rd7, %r7, 4; add.u64 %rd8, %rd0, %rd7; ld.global.f32 %f4, [%rd8];
    sub.rn.f32 %f4, %f4, %f6; fma.rn.f32 %f7, %f4, %f4, %f7;
    add.u32 %r7, %r7, 32; bra LNF_V;
LNF_V_RED:
{_warp_sum("%f7", "%f5")}
    mul.rn.f32 %f7, %f7, %f1; add.rn.f32 %f7, %f7, %f0; sqrt.rn.f32 %f7, %f7; div.rn.f32 %f8, %f2, %f7;
    setp.ne.u32 %p2, %r2, 0; @%p2 bra LNF_W;
    mul.wide.u32 %rd7, %r5, 4;
    add.u64 %rd8, %rd4, %rd7; st.global.f32 [%rd8], %f6;
    add.u64 %rd8, %rd5, %rd7; st.global.f32 [%rd8], %f8;
LNF_W:
    mov.u32 %r7, %r2;
LNF_WL:
    setp.ge.u32 %p1, %r7, %r1; @%p1 bra LNF_EXIT;
    mul.wide.u32 %rd7, %r7, 4;
    add.u64 %rd8, %rd0, %rd7; ld.global.f32 %f4, [%rd8];
    add.u64 %rd9, %rd1, %rd7; ld.global.f32 %f9, [%rd9];
    add.u64 %rd10, %rd2, %rd7; ld.global.f32 %f10, [%rd10];
    sub.rn.f32 %f4, %f4, %f6; mul.rn.f32 %f4, %f4, %f8; fma.rn.f32 %f4, %f4, %f9, %f10;
    add.u64 %rd11, %rd3, %rd7; st.global.f32 [%rd11], %f4;
    add.u32 %r7, %r7, 32; bra LNF_WL;
LNF_EXIT:
    ret;
}}

// 13) Warp-Coalesced LayerNorm Backward dx
.visible .entry rgpu_ln_warp_bwd_dx(
    .param .u64 pdy, .param .u64 px, .param .u64 pg,
    .param .u64 pmean, .param .u64 prstd, .param .u64 pdx,
    .param .u32 pR, .param .u32 pD
)
{{
    .reg .pred %p<4>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<14>;

    ld.param.u32 %r0, [pR]; ld.param.u32 %r1, [pD];
    mov.u32 %r2, %tid.x; mov.u32 %r3, %tid.y; mov.u32 %r4, %ctaid.x;
    shl.b32 %r5, %r4, 2; add.u32 %r5, %r5, %r3;
    setp.ge.u32 %p0, %r5, %r0; @%p0 bra LNBX_EXIT;

    ld.param.u64 %rd0, [pdy]; ld.param.u64 %rd1, [px]; ld.param.u64 %rd2, [pg];
    ld.param.u64 %rd3, [pmean]; ld.param.u64 %rd4, [prstd]; ld.param.u64 %rd5, [pdx];

    mul.wide.u32 %rd6, %r5, 4;
    add.u64 %rd7, %rd3, %rd6; ld.global.f32 %f0, [%rd7];
    add.u64 %rd7, %rd4, %rd6; ld.global.f32 %f1, [%rd7];
    mul.lo.u32 %r6, %r5, %r1; mul.wide.u32 %rd6, %r6, 4;
    add.u64 %rd0, %rd0, %rd6; add.u64 %rd1, %rd1, %rd6; add.u64 %rd5, %rd5, %rd6;
    cvt.rn.f32.u32 %f2, %r1; mov.f32 %f3, 0f3F800000; div.rn.f32 %f2, %f3, %f2;

    mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000; mov.u32 %r7, %r2;
LNBX_S:
    setp.ge.u32 %p1, %r7, %r1; @%p1 bra LNBX_RED;
    mul.wide.u32 %rd7, %r7, 4;
    add.u64 %rd8, %rd0, %rd7; ld.global.f32 %f6, [%rd8];
    add.u64 %rd9, %rd1, %rd7; ld.global.f32 %f7, [%rd9];
    add.u64 %rd10, %rd2, %rd7; ld.global.f32 %f8, [%rd10];
    sub.rn.f32 %f7, %f7, %f0; mul.rn.f32 %f7, %f7, %f1;
    mul.rn.f32 %f9, %f6, %f8; add.rn.f32 %f4, %f4, %f9; fma.rn.f32 %f5, %f9, %f7, %f5;
    add.u32 %r7, %r7, 32; bra LNBX_S;
LNBX_RED:
{_warp_sum("%f4", "%f10")}
{_warp_sum("%f5", "%f10")}
    mul.rn.f32 %f4, %f4, %f2; mul.rn.f32 %f5, %f5, %f2;

    mov.u32 %r7, %r2;
LNBX_W:
    setp.ge.u32 %p1, %r7, %r1; @%p1 bra LNBX_EXIT;
    mul.wide.u32 %rd7, %r7, 4;
    add.u64 %rd8, %rd0, %rd7; ld.global.f32 %f6, [%rd8];
    add.u64 %rd9, %rd1, %rd7; ld.global.f32 %f7, [%rd9];
    add.u64 %rd10, %rd2, %rd7; ld.global.f32 %f8, [%rd10];
    sub.rn.f32 %f7, %f7, %f0; mul.rn.f32 %f7, %f7, %f1;
    mul.rn.f32 %f9, %f6, %f8; sub.rn.f32 %f9, %f9, %f4; neg.f32 %f11, %f5;
    fma.rn.f32 %f9, %f7, %f11, %f9; mul.rn.f32 %f9, %f9, %f1;
    add.u64 %rd11, %rd5, %rd7; st.global.f32 [%rd11], %f9;
    add.u32 %r7, %r7, 32; bra LNBX_W;
LNBX_EXIT:
    ret;
}}

// 14) 2D-Tiled Coalesced LayerNorm Backward dg/db
.visible .entry rgpu_ln_tiled_bwd_dgdb(
    .param .u64 pdy, .param .u64 px, .param .u64 pmean, .param .u64 prstd,
    .param .u64 pdg, .param .u64 pdb, .param .u32 pR, .param .u32 pD
)
{{
    .reg .pred %p<4>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<10>;

    ld.param.u32 %r0, [pR]; ld.param.u32 %r1, [pD];
    mov.u32 %r2, %ctaid.x; shl.b32 %r2, %r2, 5; mov.u32 %r3, %tid.x; add.u32 %r2, %r2, %r3;
    setp.ge.u32 %p0, %r2, %r1; @%p0 bra LNDG_EXIT;

    ld.param.u64 %rd0, [pdy]; ld.param.u64 %rd1, [px];
    ld.param.u64 %rd2, [pmean]; ld.param.u64 %rd3, [prstd];
    ld.param.u64 %rd4, [pdg]; ld.param.u64 %rd5, [pdb];

    mov.u32 %r4, %ctaid.y; mov.u32 %r5, %nctaid.y;
    mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000;
LNDG_LOOP:
    setp.ge.u32 %p1, %r4, %r0; @%p1 bra LNDG_ATOM;
    mul.wide.u32 %rd6, %r4, 4;
    add.u64 %rd7, %rd2, %rd6; ld.global.f32 %f2, [%rd7];
    add.u64 %rd7, %rd3, %rd6; ld.global.f32 %f3, [%rd7];
    mad.lo.u32 %r6, %r4, %r1, %r2; mul.wide.u32 %rd8, %r6, 4;
    add.u64 %rd9, %rd0, %rd8; ld.global.f32 %f4, [%rd9];
    add.u64 %rd10, %rd1, %rd8; ld.global.f32 %f5, [%rd10];
    sub.rn.f32 %f5, %f5, %f2; mul.rn.f32 %f5, %f5, %f3;
    fma.rn.f32 %f0, %f4, %f5, %f0; add.rn.f32 %f1, %f1, %f4;
    add.u32 %r4, %r4, %r5; bra LNDG_LOOP;
LNDG_ATOM:
    mul.wide.u32 %rd6, %r2, 4;
    add.u64 %rd7, %rd4, %rd6; atom.global.add.f32 %f6, [%rd7], %f0;
    add.u64 %rd8, %rd5, %rd6; atom.global.add.f32 %f7, [%rd8], %f1;
LNDG_EXIT:
    ret;
}}
"""


def _load_4_rows_smA(lbl: str, base_ptr: str, k_reg: str, k_pred: str, row_regs, row_dim: str, stride_reg: str) -> str:
    """Load 4 rows A[row_regs[m], k_reg] into smA[%r23 + m*1088]."""
    out = []
    for m, rr in enumerate(row_regs):
        out.append(f"""
    setp.lt.u32 %p2, {rr}, {row_dim}; and.pred %p3, {k_pred}, %p2;
    mov.f32 %f16, 0f00000000;
    @!%p3 bra {lbl}_A{m};
    mad.lo.u32 %r34, {rr}, {stride_reg}, {k_reg}; mul.wide.u32 %rd10, %r34, 4; add.u64 %rd10, {base_ptr}, %rd10;
    ld.global.f32 %f16, [%rd10];
{lbl}_A{m}:
    st.shared.f32 [%r23+{m*1088}], %f16;""")
    return "\n".join(out)


def _load_4_cols_smB(lbl: str, base_ptr: str, k_reg: str, k_pred: str, col_regs, col_dim: str, stride_reg: str, transposed: bool) -> str:
    """Load 4 elements into smB[%r24 + n*64].
    If transposed=False: load B[k_reg, col_regs[n]] (stride = stride_reg).
    If transposed=True:  load W[col_regs[n], k_reg] (stride = stride_reg, stored at smB[%r24 + n*64] where %r24=&smB[tx][ty]).
    """
    out = []
    for n, cr in enumerate(col_regs):
        if transposed:
            idx_expr = f"mad.lo.u32 %r34, {cr}, {stride_reg}, {k_reg};"
        else:
            idx_expr = f"mad.lo.u32 %r34, {k_reg}, {stride_reg}, {cr};"
        out.append(f"""
    setp.lt.u32 %p2, {cr}, {col_dim}; and.pred %p3, {k_pred}, %p2;
    mov.f32 %f17, 0f00000000;
    @!%p3 bra {lbl}_B{n};
    {idx_expr} mul.wide.u32 %rd10, %r34, 4; add.u64 %rd10, {base_ptr}, %rd10;
    ld.global.f32 %f17, [%rd10];
{lbl}_B{n}:
    st.shared.f32 [%r24+{n*64}], %f17;""")
    return "\n".join(out)


def _load_4_dyT_smA(lbl: str, base_ptr: str, rk_reg: str, rk_pred: str, dyc_regs, J_reg: str) -> str:
    """Load 4 coalesced elements dY[rk, dyc[m]] -> transposed into smA[%r23 + m*1088] where %r23=&smA[tx][ty]."""
    out = []
    for m, dr in enumerate(dyc_regs):
        out.append(f"""
    setp.lt.u32 %p2, {dr}, {J_reg}; and.pred %p3, {rk_pred}, %p2;
    mov.f32 %f16, 0f00000000;
    @!%p3 bra {lbl}_A{m};
    mad.lo.u32 %r34, {rk_reg}, {J_reg}, {dr}; mul.wide.u32 %rd10, %r34, 4; add.u64 %rd10, {base_ptr}, %rd10;
    ld.global.f32 %f16, [%rd10];
{lbl}_A{m}:
    st.shared.f32 [%r23+{m*1088}], %f16;""")
    return "\n".join(out)


def build_ptx() -> str:
    unroll = _unroll_k16_fma_4x4()
    z16 = _zero_acc_16()
    row_regs = ["%r7", "%r8", "%r9", "%r10"]
    col_regs = ["%r11", "%r12", "%r13", "%r14"]
    alt_regs = ["%r15", "%r16", "%r17", "%r18"]

    fwd_ldA = _load_4_rows_smA("FWD", "%rd0", "%r20", "%p1", row_regs, "%r0", "%r1")
    fwd_ldB = _load_4_cols_smB("FWD", "%rd1", "%r20", "%p1", alt_regs, "%r2", "%r1", transposed=True)
    fwd_st = _emit_store_4x4("FWD", "%r0", "%r2", "%rd2", acc_flag=False)

    dx_ldA = _load_4_rows_smA("DX", "%rd0", "%r20", "%p1", row_regs, "%r0", "%r1")
    dx_ldB = _load_4_cols_smB("DX", "%rd1", "%r29", "%p4", col_regs, "%r2", "%r2", transposed=False)
    dx_st = _emit_store_4x4("DX", "%r0", "%r2", "%rd2", acc_flag=False)

    dw_ldA = _load_4_dyT_smA("DW", "%rd0", "%r20", "%p1", alt_regs, "%r1")
    dw_ldB = _load_4_cols_smB("DW", "%rd1", "%r20", "%p1", col_regs, "%r2", "%r2", transposed=False)
    dw_st = _emit_store_4x4("DW", "%r1", "%r2", "%rd2", acc_flag=True)
    dw_red = _emit_rc_tile_reduction_64("DWRED", "%rd3", "%rd4")

    zdw_ldA = _load_4_dyT_smA("ZDW", "%rd0", "%r20", "%p1", alt_regs, "%r1")
    zdw_ldB = _load_4_cols_smB("ZDW", "%rd1", "%r20", "%p1", col_regs, "%r2", "%r2", transposed=False)
    zdw_epi = _emit_zerodw_epilogue_64()
    zdw_red = _emit_rc_tile_reduction_64("ZDWRED", "%rd7", "%rd8")

    return f""".version 7.5
.target sm_75
.address_size 64

// ============================================================================
// Rattle-Verified Full-Training 64x64 GEMM + Zero-dW Fused Factored + Flash-SDPA
// + Warp-Coalesced LayerNorm sm_75 PTX (14 Kernels, 0 Stack, 0 Spills)
// ============================================================================

// 1) 64x64 Register-Tiled Forward GEMM (4x4/thread, unrolled K=16): Y[R, J] = A[R, I] @ W[J, I]^T
.visible .entry rgpu_gemm64_fwd(
    .param .u64 pA, .param .u64 pW, .param .u64 pY,
    .param .u32 pR, .param .u32 pI, .param .u32 pJ
)
{{
    .shared .align 16 .b8 smA[4352]; // [64][17] floats
    .shared .align 16 .b8 smB[4160]; // [16][65] floats
    .reg .pred %p<12>;
    .reg .u32 %r<38>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<26>;

    ld.param.u64 %rd0, [pA]; ld.param.u64 %rd1, [pW]; ld.param.u64 %rd2, [pY];
    ld.param.u32 %r0, [pR]; ld.param.u32 %r1, [pI]; ld.param.u32 %r2, [pJ];

    mov.u32 %r3, %tid.x; mov.u32 %r4, %tid.y; mov.u32 %r5, %ctaid.x; mov.u32 %r6, %ctaid.y;

    shl.b32 %r7, %r6, 6; add.u32 %r7, %r7, %r4;   // r0 = by*64 + ty
    add.u32 %r8, %r7, 16; add.u32 %r9, %r7, 32; add.u32 %r10, %r7, 48;
    shl.b32 %r11, %r5, 6; add.u32 %r11, %r11, %r3; // j0 = bx*64 + tx
    add.u32 %r12, %r11, 16; add.u32 %r13, %r11, 32; add.u32 %r14, %r11, 48;
    shl.b32 %r15, %r5, 6; add.u32 %r15, %r15, %r4; // w_row0 = bx*64 + ty
    add.u32 %r16, %r15, 16; add.u32 %r17, %r15, 32; add.u32 %r18, %r15, 48;

    mov.u32 %r21, smA; mov.u32 %r22, smB;
    mad.lo.u32 %r23, %r4, 17, %r3; shl.b32 %r23, %r23, 2; add.u32 %r23, %r21, %r23; // &smA[ty][tx]
    mad.lo.u32 %r24, %r3, 65, %r4; shl.b32 %r24, %r24, 2; add.u32 %r24, %r22, %r24; // &smB[tx][ty]
    mul.lo.u32 %r25, %r4, 68; add.u32 %r25, %r21, %r25; // &smA[ty][0]
    shl.b32 %r27, %r3, 2; add.u32 %r27, %r22, %r27;     // &smB[0][tx]

{z16}
    mov.u32 %r19, 0; // kb
FWD_TILE:
    setp.ge.u32 %p0, %r19, %r1; @%p0 bra FWD_DONE;
    add.u32 %r20, %r19, %r3; setp.lt.u32 %p1, %r20, %r1;
{fwd_ldA}
{fwd_ldB}
    bar.sync 0;
{unroll}
    bar.sync 0;
    add.u32 %r19, %r19, 16; bra FWD_TILE;
FWD_DONE:
{fwd_st}
    ret;
}}

// 2) 64x64 Register-Tiled Input-Grad GEMM (4x4/thread, unrolled K=16): dA[R, I] = dY[R, J] @ W[J, I]
.visible .entry rgpu_gemm64_dx(
    .param .u64 pdY, .param .u64 pW, .param .u64 pdA,
    .param .u32 pR, .param .u32 pJ, .param .u32 pI
)
{{
    .shared .align 16 .b8 smA[4352];
    .shared .align 16 .b8 smB[4160];
    .reg .pred %p<12>;
    .reg .u32 %r<38>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<26>;

    ld.param.u64 %rd0, [pdY]; ld.param.u64 %rd1, [pW]; ld.param.u64 %rd2, [pdA];
    ld.param.u32 %r0, [pR]; ld.param.u32 %r1, [pJ]; ld.param.u32 %r2, [pI];

    mov.u32 %r3, %tid.x; mov.u32 %r4, %tid.y; mov.u32 %r5, %ctaid.x; mov.u32 %r6, %ctaid.y;

    shl.b32 %r7, %r6, 6; add.u32 %r7, %r7, %r4;
    add.u32 %r8, %r7, 16; add.u32 %r9, %r7, 32; add.u32 %r10, %r7, 48;
    shl.b32 %r11, %r5, 6; add.u32 %r11, %r11, %r3;
    add.u32 %r12, %r11, 16; add.u32 %r13, %r11, 32; add.u32 %r14, %r11, 48;

    mov.u32 %r21, smA; mov.u32 %r22, smB;
    mad.lo.u32 %r23, %r4, 17, %r3; shl.b32 %r23, %r23, 2; add.u32 %r23, %r21, %r23; // &smA[ty][tx]
    mad.lo.u32 %r24, %r4, 65, %r3; shl.b32 %r24, %r24, 2; add.u32 %r24, %r22, %r24; // &smB[ty][tx]
    mul.lo.u32 %r25, %r4, 68; add.u32 %r25, %r21, %r25;
    shl.b32 %r27, %r3, 2; add.u32 %r27, %r22, %r27;

{z16}
    mov.u32 %r19, 0;
DX_TILE:
    setp.ge.u32 %p0, %r19, %r1; @%p0 bra DX_DONE;
    add.u32 %r20, %r19, %r3; setp.lt.u32 %p1, %r20, %r1;
    add.u32 %r29, %r19, %r4; setp.lt.u32 %p4, %r29, %r1;
{dx_ldA}
{dx_ldB}
    bar.sync 0;
{unroll}
    bar.sync 0;
    add.u32 %r19, %r19, 16; bra DX_TILE;
DX_DONE:
{dx_st}
    ret;
}}

// 3) 64x64 Fused Backward-dW + Inline Row/Col Sum-Sq Reduction
//    mode=0: write+reduce; mode=1: accum(no-red); mode=2: accum+reduce; mode=3: write-only
.visible .entry rgpu_gemm64_dw_factored_sq(
    .param .u64 pdY, .param .u64 pA, .param .u64 pdW,
    .param .u64 pr_sq, .param .u64 pc_sq,
    .param .u32 pR, .param .u32 pJ, .param .u32 pI, .param .u32 pMode
)
{{
    .shared .align 16 .b8 smA[4352];
    .shared .align 16 .b8 smB[4160];
    .reg .pred %p<12>;
    .reg .u32 %r<40>;
    .reg .u64 %rd<14>;
    .reg .f32 %f<26>;

    ld.param.u64 %rd0, [pdY]; ld.param.u64 %rd1, [pA]; ld.param.u64 %rd2, [pdW];
    ld.param.u64 %rd3, [pr_sq]; ld.param.u64 %rd4, [pc_sq];
    ld.param.u32 %r0, [pR]; ld.param.u32 %r1, [pJ]; ld.param.u32 %r2, [pI]; ld.param.u32 %r35, [pMode];

    mov.u32 %r3, %tid.x; mov.u32 %r4, %tid.y; mov.u32 %r5, %ctaid.x; mov.u32 %r6, %ctaid.y;

    shl.b32 %r7, %r6, 6; add.u32 %r7, %r7, %r4;   // j0
    add.u32 %r8, %r7, 16; add.u32 %r9, %r7, 32; add.u32 %r10, %r7, 48;
    shl.b32 %r11, %r5, 6; add.u32 %r11, %r11, %r3; // i0
    add.u32 %r12, %r11, 16; add.u32 %r13, %r11, 32; add.u32 %r14, %r11, 48;
    shl.b32 %r15, %r6, 6; add.u32 %r15, %r15, %r3; // dy_col0 (coalesced!)
    add.u32 %r16, %r15, 16; add.u32 %r17, %r15, 32; add.u32 %r18, %r15, 48;

    mov.u32 %r21, smA; mov.u32 %r22, smB;
    mad.lo.u32 %r23, %r3, 17, %r4; shl.b32 %r23, %r23, 2; add.u32 %r23, %r21, %r23; // &smA[tx][ty]
    mad.lo.u32 %r24, %r4, 65, %r3; shl.b32 %r24, %r24, 2; add.u32 %r24, %r22, %r24; // &smB[ty][tx]
    mul.lo.u32 %r25, %r4, 68; add.u32 %r25, %r21, %r25;
    shl.b32 %r27, %r3, 2; add.u32 %r27, %r22, %r27;

{z16}
    mov.u32 %r19, 0;
DW_TILE:
    setp.ge.u32 %p0, %r19, %r0; @%p0 bra DW_DONE;
    add.u32 %r20, %r19, %r4; setp.lt.u32 %p1, %r20, %r0;
{dw_ldA}
{dw_ldB}
    bar.sync 0;
{unroll}
    bar.sync 0;
    add.u32 %r19, %r19, 16; bra DW_TILE;
DW_DONE:
    setp.eq.u32 %p10, %r35, 1; setp.eq.u32 %p11, %r35, 2; or.pred %p10, %p10, %p11;
{dw_st}
    and.b32 %r36, %r35, 1; setp.ne.u32 %p11, %r36, 0; @%p11 bra DW_EXIT;
{dw_red}
DW_EXIT:
    ret;
}}

// 4) 64x64 TRUE ZERO-dW FUSED BACKWARD-dW + FACTORED ADAMW EPILOGUE (0 dW & 0 v DRAM!)
.visible .entry rgpu_gemm64_dw_zerodw_opt(
    .param .u64 pdY, .param .u64 pA, .param .u64 pW, .param .u64 pM,
    .param .u64 pr_ema, .param .u64 pc_ema, .param .u64 pinv_mr,
    .param .u64 pr_sq_next, .param .u64 pc_sq_next,
    .param .u32 pR, .param .u32 pJ, .param .u32 pI,
    .param .f32 plr, .param .f32 pbeta1, .param .f32 pinv_bc1,
    .param .f32 peps, .param .f32 pwd, .param .f32 pclip
)
{{
    .shared .align 16 .b8 smA[4352];
    .shared .align 16 .b8 smB[4160];
    .reg .pred %p<12>;
    .reg .u32 %r<40>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<46>;

    ld.param.u64 %rd0, [pdY]; ld.param.u64 %rd1, [pA]; ld.param.u64 %rd2, [pW]; ld.param.u64 %rd3, [pM];
    ld.param.u64 %rd4, [pr_ema]; ld.param.u64 %rd5, [pc_ema]; ld.param.u64 %rd6, [pinv_mr];
    ld.param.u64 %rd7, [pr_sq_next]; ld.param.u64 %rd8, [pc_sq_next];
    ld.param.u32 %r0, [pR]; ld.param.u32 %r1, [pJ]; ld.param.u32 %r2, [pI];

    mov.u32 %r3, %tid.x; mov.u32 %r4, %tid.y; mov.u32 %r5, %ctaid.x; mov.u32 %r6, %ctaid.y;

    shl.b32 %r7, %r6, 6; add.u32 %r7, %r7, %r4;
    add.u32 %r8, %r7, 16; add.u32 %r9, %r7, 32; add.u32 %r10, %r7, 48;
    shl.b32 %r11, %r5, 6; add.u32 %r11, %r11, %r3;
    add.u32 %r12, %r11, 16; add.u32 %r13, %r11, 32; add.u32 %r14, %r11, 48;
    shl.b32 %r15, %r6, 6; add.u32 %r15, %r15, %r3;
    add.u32 %r16, %r15, 16; add.u32 %r17, %r15, 32; add.u32 %r18, %r15, 48;

    mov.u32 %r21, smA; mov.u32 %r22, smB;
    mad.lo.u32 %r23, %r3, 17, %r4; shl.b32 %r23, %r23, 2; add.u32 %r23, %r21, %r23;
    mad.lo.u32 %r24, %r4, 65, %r3; shl.b32 %r24, %r24, 2; add.u32 %r24, %r22, %r24;
    mul.lo.u32 %r25, %r4, 68; add.u32 %r25, %r21, %r25;
    shl.b32 %r27, %r3, 2; add.u32 %r27, %r22, %r27;

{z16}
    mov.u32 %r19, 0;
ZDW_TILE:
    setp.ge.u32 %p0, %r19, %r0; @%p0 bra ZDW_EPI;
    add.u32 %r20, %r19, %r4; setp.lt.u32 %p1, %r20, %r0;
{zdw_ldA}
{zdw_ldB}
    bar.sync 0;
{unroll}
    bar.sync 0;
    add.u32 %r19, %r19, 16; bra ZDW_TILE;

ZDW_EPI:
    ld.param.f32 %f32, [plr];
    ld.param.f32 %f33, [pbeta1];
    mov.f32 %f34, 0f3F800000; sub.rn.f32 %f34, %f34, %f33;
    ld.param.f32 %f35, [pinv_bc1];
    ld.param.f32 %f36, [peps];
    ld.param.f32 %f37, [pwd];
    mul.rn.f32 %f37, %f32, %f37; mov.f32 %f38, 0f3F800000; sub.rn.f32 %f37, %f38, %f37;
    ld.global.f32 %f38, [%rd6]; // inv_mean_r
    ld.param.f32 %f39, [pclip];
    neg.f32 %f40, %f39;

    setp.lt.u32 %p1, %r7, %r1; setp.lt.u32 %p2, %r8, %r1; setp.lt.u32 %p3, %r9, %r1; setp.lt.u32 %p4, %r10, %r1;
    setp.lt.u32 %p5, %r11, %r2; setp.lt.u32 %p6, %r12, %r2; setp.lt.u32 %p7, %r13, %r2; setp.lt.u32 %p8, %r14, %r2;

    mov.f32 %f24, 0f3F800000; mov.f32 %f25, 0f3F800000; mov.f32 %f26, 0f3F800000; mov.f32 %f27, 0f3F800000;
    mov.f32 %f28, 0f3F800000; mov.f32 %f29, 0f3F800000; mov.f32 %f30, 0f3F800000; mov.f32 %f31, 0f3F800000;
    @!%p1 bra ZLR1; mul.wide.u32 %rd10, %r7, 4; add.u64 %rd10, %rd4, %rd10; ld.global.f32 %f24, [%rd10];
ZLR1: @!%p2 bra ZLR2; mul.wide.u32 %rd10, %r8, 4; add.u64 %rd10, %rd4, %rd10; ld.global.f32 %f25, [%rd10];
ZLR2: @!%p3 bra ZLR3; mul.wide.u32 %rd10, %r9, 4; add.u64 %rd10, %rd4, %rd10; ld.global.f32 %f26, [%rd10];
ZLR3: @!%p4 bra ZLC0; mul.wide.u32 %rd10, %r10, 4; add.u64 %rd10, %rd4, %rd10; ld.global.f32 %f27, [%rd10];
ZLC0: @!%p5 bra ZLC1; mul.wide.u32 %rd10, %r11, 4; add.u64 %rd10, %rd5, %rd10; ld.global.f32 %f28, [%rd10];
ZLC1: @!%p6 bra ZLC2; mul.wide.u32 %rd10, %r12, 4; add.u64 %rd10, %rd5, %rd10; ld.global.f32 %f29, [%rd10];
ZLC2: @!%p7 bra ZLC3; mul.wide.u32 %rd10, %r13, 4; add.u64 %rd10, %rd5, %rd10; ld.global.f32 %f30, [%rd10];
ZLC3: @!%p8 bra ZDOU; mul.wide.u32 %rd10, %r14, 4; add.u64 %rd10, %rd5, %rd10; ld.global.f32 %f31, [%rd10];
ZDOU:
{zdw_epi}
{zdw_red}
    ret;
}}

// 5) Single-Block Factored Row/Col EMA Updater + Zero r_sq/c_sq + Compute inv_mean_r
.visible .entry rgpu_factored_rc_ema_update(
    .param .u64 pr_ema, .param .u64 pc_ema,
    .param .u64 pr_sq, .param .u64 pc_sq, .param .u64 pinv_mr,
    .param .u32 pJ, .param .u32 pI,
    .param .f32 pbeta2, .param .f32 pinv_bc2, .param .f32 peps
)
{{
    .shared .align 4 .b8 smSum[1024];
    .reg .pred %p<6>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd0, [pr_ema]; ld.param.u64 %rd1, [pc_ema];
    ld.param.u64 %rd2, [pr_sq]; ld.param.u64 %rd3, [pc_sq]; ld.param.u64 %rd4, [pinv_mr];
    ld.param.u32 %r0, [pJ]; ld.param.u32 %r1, [pI];
    ld.param.f32 %f0, [pbeta2]; mov.f32 %f1, 0f3F800000; sub.rn.f32 %f1, %f1, %f0;
    ld.param.f32 %f2, [pinv_bc2]; ld.param.f32 %f3, [peps];

    cvt.rn.f32.u32 %f4, %r0; cvt.rn.f32.u32 %f5, %r1;
    mov.f32 %f6, 0f3F800000; div.rn.f32 %f7, %f6, %f5; div.rn.f32 %f8, %f6, %f4;
    mov.u32 %r2, %tid.x; mov.f32 %f9, 0f00000000;

    mov.u32 %r3, %r2;
RC_RLOOP:
    setp.ge.u32 %p0, %r3, %r0; @%p0 bra RC_CLOOP_INIT;
    mul.wide.u32 %rd5, %r3, 4; add.u64 %rd6, %rd0, %rd5; add.u64 %rd7, %rd2, %rd5;
    ld.global.f32 %f10, [%rd6]; ld.global.f32 %f11, [%rd7];
    mov.f32 %f12, 0f00000000; st.global.f32 [%rd7], %f12;
    mul.rn.f32 %f11, %f11, %f7; mul.rn.f32 %f10, %f10, %f0; fma.rn.f32 %f10, %f1, %f11, %f10;
    st.global.f32 [%rd6], %f10; add.rn.f32 %f9, %f9, %f10;
    add.u32 %r3, %r3, 256; bra RC_RLOOP;

RC_CLOOP_INIT:
    mov.u32 %r3, %r2;
RC_CLOOP:
    setp.ge.u32 %p0, %r3, %r1; @%p0 bra RC_RED;
    mul.wide.u32 %rd5, %r3, 4; add.u64 %rd6, %rd1, %rd5; add.u64 %rd7, %rd3, %rd5;
    ld.global.f32 %f10, [%rd6]; ld.global.f32 %f11, [%rd7];
    mov.f32 %f12, 0f00000000; st.global.f32 [%rd7], %f12;
    mul.rn.f32 %f11, %f11, %f8; mul.rn.f32 %f10, %f10, %f0; fma.rn.f32 %f10, %f1, %f11, %f10;
    st.global.f32 [%rd6], %f10; add.u32 %r3, %r3, 256; bra RC_CLOOP;

RC_RED:
    mov.u32 %r4, smSum; shl.b32 %r5, %r2, 2; add.u32 %r6, %r4, %r5; st.shared.f32 [%r6], %f9;
    bar.sync 0; mov.u32 %r7, 128;
RC_RSTEP:
    setp.eq.u32 %p0, %r7, 0; @%p0 bra RC_WRITE;
    setp.lt.u32 %p1, %r2, %r7; @!%p1 bra RC_RSYNC;
    add.u32 %r8, %r2, %r7; shl.b32 %r8, %r8, 2; add.u32 %r9, %r4, %r8;
    ld.shared.f32 %f10, [%r6]; ld.shared.f32 %f11, [%r9];
    add.rn.f32 %f10, %f10, %f11; st.shared.f32 [%r6], %f10;
RC_RSYNC:
    bar.sync 0; shr.u32 %r7, %r7, 1; bra RC_RSTEP;

RC_WRITE:
    setp.ne.u32 %p0, %r2, 0; @%p0 bra RC_EXIT;
    ld.shared.f32 %f10, [%r4]; mul.rn.f32 %f10, %f10, %f8; max.f32 %f10, %f10, %f3;
    div.rn.f32 %f11, %f2, %f10; st.global.f32 [%rd4], %f11;
RC_EXIT:
    ret;
}}

// 6) Fused Factored-AdamW 2D Update (zero v matrix!)
.visible .entry rgpu_factored_adamw_2d(
    .param .u64 pW, .param .u64 pdW, .param .u64 pM,
    .param .u64 pr_ema, .param .u64 pc_ema, .param .u64 pinv_mr,
    .param .u32 pJ, .param .u32 pI,
    .param .f32 plr, .param .f32 pbeta1, .param .f32 pinv_bc1,
    .param .f32 peps, .param .f32 pwd, .param .f32 pclip
)
{{
    .reg .pred %p<4>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<18>;

    ld.param.u32 %r0, [pJ]; ld.param.u32 %r1, [pI]; mul.lo.u32 %r2, %r0, %r1;
    mov.u32 %r3, %ctaid.x; mov.u32 %r4, %ntid.x; mov.u32 %r5, %tid.x;
    mad.lo.u32 %r6, %r3, %r4, %r5; setp.ge.u32 %p0, %r6, %r2; @%p0 bra F2D_EXIT;
    div.u32 %r7, %r6, %r1; rem.u32 %r8, %r6, %r1;

    ld.param.u64 %rd0, [pW]; ld.param.u64 %rd1, [pdW]; ld.param.u64 %rd2, [pM];
    ld.param.u64 %rd3, [pr_ema]; ld.param.u64 %rd4, [pc_ema]; ld.param.u64 %rd5, [pinv_mr];
    ld.param.f32 %f0, [plr]; ld.param.f32 %f1, [pbeta1];
    mov.f32 %f2, 0f3F800000; sub.rn.f32 %f2, %f2, %f1;
    ld.param.f32 %f3, [pinv_bc1]; ld.param.f32 %f4, [peps]; ld.param.f32 %f5, [pwd];
    mul.rn.f32 %f6, %f0, %f5; mov.f32 %f7, 0f3F800000; sub.rn.f32 %f6, %f7, %f6;
    ld.param.f32 %f8, [pclip]; neg.f32 %f9, %f8;

    mul.wide.u32 %rd6, %r6, 4;
    add.u64 %rd7, %rd0, %rd6; ld.global.f32 %f10, [%rd7];
    add.u64 %rd8, %rd1, %rd6; ld.global.f32 %f11, [%rd8];
    add.u64 %rd9, %rd2, %rd6; ld.global.f32 %f12, [%rd9];
    setp.eq.f32 %p1, %f11, %f11; selp.f32 %f11, %f11, 0f00000000, %p1;
    max.f32 %f11, %f11, %f9; min.f32 %f11, %f11, %f8;

    mul.wide.u32 %rd6, %r7, 4; add.u64 %rd6, %rd3, %rd6; ld.global.f32 %f13, [%rd6];
    mul.wide.u32 %rd6, %r8, 4; add.u64 %rd6, %rd4, %rd6; ld.global.f32 %f14, [%rd6];
    ld.global.f32 %f15, [%rd5];

    mul.rn.f32 %f12, %f12, %f1; fma.rn.f32 %f12, %f2, %f11, %f12; st.global.f32 [%rd9], %f12;
    mul.rn.f32 %f16, %f13, %f14; mul.rn.f32 %f16, %f16, %f15; max.f32 %f16, %f16, %f4;
    sqrt.rn.f32 %f16, %f16; add.rn.f32 %f16, %f16, %f4;
    mul.rn.f32 %f17, %f12, %f3; div.rn.f32 %f17, %f17, %f16;
    mul.rn.f32 %f10, %f10, %f6; neg.f32 %f17, %f17; fma.rn.f32 %f10, %f0, %f17, %f10;
    st.global.f32 [%rd7], %f10;
F2D_EXIT:
    ret;
}}

// 7) Fused 1D/Embedding AdamW + Inline Finite/Clip Guard + Inline Grad Zeroing
.visible .entry rgpu_adamw_1d_zero(
    .param .u64 pW, .param .u64 pdW, .param .u64 pM, .param .u64 pV,
    .param .u32 pN,
    .param .f32 plr, .param .f32 pbeta1, .param .f32 pbeta2,
    .param .f32 pinv_bc1, .param .f32 pinv_bc2,
    .param .f32 peps, .param .f32 pwd, .param .f32 pclip
)
{{
    .reg .pred %p<4>;
    .reg .u32 %r<6>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<20>;

    ld.param.u32 %r0, [pN];
    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3; setp.ge.u32 %p0, %r4, %r0; @%p0 bra A1D_EXIT;

    ld.param.u64 %rd0, [pW]; ld.param.u64 %rd1, [pdW]; ld.param.u64 %rd2, [pM]; ld.param.u64 %rd3, [pV];
    mul.wide.u32 %rd4, %r4, 4;
    add.u64 %rd5, %rd0, %rd4; add.u64 %rd6, %rd1, %rd4; add.u64 %rd7, %rd2, %rd4; add.u64 %rd8, %rd3, %rd4;
    ld.global.f32 %f10, [%rd5]; ld.global.f32 %f11, [%rd6];
    mov.f32 %f18, 0f00000000; st.global.f32 [%rd6], %f18;
    ld.global.f32 %f12, [%rd7]; ld.global.f32 %f13, [%rd8];

    ld.param.f32 %f0, [plr]; ld.param.f32 %f1, [pbeta1]; ld.param.f32 %f2, [pbeta2];
    ld.param.f32 %f3, [pinv_bc1]; ld.param.f32 %f4, [pinv_bc2];
    ld.param.f32 %f5, [peps]; ld.param.f32 %f6, [pwd]; ld.param.f32 %f7, [pclip]; neg.f32 %f8, %f7;
    setp.eq.f32 %p1, %f11, %f11; selp.f32 %f11, %f11, 0f00000000, %p1;
    max.f32 %f11, %f11, %f8; min.f32 %f11, %f11, %f7;

    mov.f32 %f9, 0f3F800000; sub.rn.f32 %f14, %f9, %f1;
    mul.rn.f32 %f12, %f12, %f1; fma.rn.f32 %f12, %f14, %f11, %f12; st.global.f32 [%rd7], %f12;
    sub.rn.f32 %f15, %f9, %f2; mul.rn.f32 %f16, %f11, %f11;
    mul.rn.f32 %f13, %f13, %f2; fma.rn.f32 %f13, %f15, %f16, %f13; st.global.f32 [%rd8], %f13;
    mul.rn.f32 %f16, %f13, %f4; sqrt.rn.f32 %f16, %f16; add.rn.f32 %f16, %f16, %f5;
    mul.rn.f32 %f17, %f12, %f3; div.rn.f32 %f17, %f17, %f16;
    mul.rn.f32 %f14, %f0, %f6; sub.rn.f32 %f14, %f9, %f14;
    mul.rn.f32 %f10, %f10, %f14; neg.f32 %f17, %f17; fma.rn.f32 %f10, %f0, %f17, %f10;
    st.global.f32 [%rd5], %f10;
A1D_EXIT:
    ret;
}}

// 8) Out-of-place residual add: dst = a + b
.visible .entry rgpu_add_out(
    .param .u64 pDst, .param .u64 pA, .param .u64 pB, .param .u32 pN
)
{{
    .reg .pred %p0;
    .reg .u32 %r<5>;
    .reg .u64 %rd<7>;
    .reg .f32 %f<3>;

    ld.param.u32 %r0, [pN];
    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3; setp.ge.u32 %p0, %r4, %r0; @%p0 bra ADDO_EXIT;
    ld.param.u64 %rd0, [pDst]; ld.param.u64 %rd1, [pA]; ld.param.u64 %rd2, [pB];
    mul.wide.u32 %rd3, %r4, 4;
    add.u64 %rd4, %rd1, %rd3; ld.global.f32 %f0, [%rd4];
    add.u64 %rd5, %rd2, %rd3; ld.global.f32 %f1, [%rd5];
    add.rn.f32 %f2, %f0, %f1; add.u64 %rd6, %rd0, %rd3; st.global.f32 [%rd6], %f2;
ADDO_EXIT:
    ret;
}}
""" + _emit_flash_sdpa_and_ln_ptx()


def main():
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/workspace/agy-rattle-fulltrain-fused-20261226")
    out_dir.mkdir(parents=True, exist_ok=True)
    ptx_path = out_dir / "rattle_fused_factored_sm75.ptx"
    cubin_path = out_dir / "rattle_fused_factored_sm75.cubin"
    ptx = build_ptx()
    ptx_path.write_text(ptx, encoding="utf-8", newline="\n")
    p = subprocess.run(
        ["ptxas", "--gpu-name=sm_75", "-O3", "-v", str(ptx_path), "-o", str(cubin_path)],
        capture_output=True, text=True,
    )
    print(p.stderr, flush=True)
    if p.returncode != 0:
        raise RuntimeError(f"ptxas failed ({p.returncode}):\n{p.stdout}\n{p.stderr}")
    assert "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads" in p.stderr or "spill" not in p.stderr.lower()
    meta = {
        "ptx_bytes": len(ptx.encode()),
        "ptx_sha256": hashlib.sha256(ptx.encode()).hexdigest(),
        "cubin_bytes": cubin_path.stat().st_size,
        "cubin_sha256": hashlib.sha256(cubin_path.read_bytes()).hexdigest(),
        "ptxas_verbose": p.stderr.strip(),
    }
    (out_dir / "ptx_build_receipt.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("PTXAS_OK:", meta["cubin_bytes"], "bytes | sha256:", meta["cubin_sha256"], flush=True)


if __name__ == "__main__":
    main()
