#!/usr/bin/env python3
"""PTX 8.5 SM87 emitters for Rattle v3 fused FactoredAdamW, 1D AdamW, and g2 stats."""


def unpack2(w: str, lo: str, hi: str, t0: str, t1: str) -> str:
    return (
        f"    shl.b32 {t0}, {w}, 16;\n"
        f"    mov.b32 {lo}, {t0};\n"
        f"    and.b32 {t1}, {w}, 0xffff0000;\n"
        f"    mov.b32 {hi}, {t1};\n"
    )


def warp_reduce(op: str, acc: str, tmp: str) -> str:
    out = []
    for delta in (16, 8, 4, 2, 1):
        out.append(f"    shfl.sync.bfly.b32 {tmp}, {acc}, {delta}, 0x1f, 0xffffffff;")
        out.append(f"    {op} {acc}, {acc}, {tmp};")
    return "\n".join(out)


def emit_g2_row_mean(name: str) -> str:
    lines = [
        f"// Rattle v3 `gpu fn {name}` (128-bit BF16x8 row g^2 EMA)",
        f".visible .entry {name}(",
        "    .param .u64 p_vr, .param .u64 p_grad, .param .f32 p_b2,",
        "    .param .f32 p_scale, .param .u32 p_rows, .param .u32 p_cols",
        ") {",
        "    .shared .align 4 .f32 smem_rm[8];",
        "    .reg .pred %p0, %p1;",
        "    .reg .u32 %r_tid, %row, %rows, %cols, %c, %lane, %warp, %sm_off;",
        "    .reg .u64 %vr_p, %g_p, %row_off, %off, %addr;",
        "    .reg .b32 %gw<4>, %t0, %t1;",
        "    .reg .f32 %b2, %scale, %acc, %tmp, %f0, %f1, %old_vr;",
        "    ld.param.u64 %vr_p, [p_vr]; ld.param.u64 %g_p, [p_grad];",
        "    ld.param.f32 %b2, [p_b2]; ld.param.f32 %scale, [p_scale];",
        "    ld.param.u32 %rows, [p_rows]; ld.param.u32 %cols, [p_cols];",
        "    mov.u32 %row, %ctaid.x; setp.ge.u32 %p0, %row, %rows; @%p0 bra DONE_RM;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mul.wide.u32 %row_off, %row, %cols; shl.b64 %row_off, %row_off, 1; add.u64 %g_p, %g_p, %row_off;",
        "    mov.f32 %acc, 0f00000000; shl.b32 %c, %r_tid, 3;",
        "LOOP_RM:",
        "    setp.ge.u32 %p0, %c, %cols; @%p0 bra RED_RM;",
        "    mul.wide.u32 %off, %c, 2; add.u64 %addr, %g_p, %off;",
        "    ld.global.v4.u32 {%gw0, %gw1, %gw2, %gw3}, [%addr];",
    ]
    for i in range(4):
        lines.append(unpack2(f"%gw{i}", "%f0", "%f1", "%t0", "%t1").rstrip())
        lines.append("    fma.rn.f32 %acc, %f0, %f0, %acc;")
        lines.append("    fma.rn.f32 %acc, %f1, %f1, %acc;")
    lines.extend([
        "    add.u32 %c, %c, 2048; bra LOOP_RM;",
        "RED_RM:",
        warp_reduce("add.rn.f32", "%acc", "%tmp"),
        "    and.b32 %lane, %r_tid, 31; shr.u32 %warp, %r_tid, 5;",
        "    setp.ne.u32 %p1, %lane, 0; @%p1 bra SYNC_RM;",
        "    shl.b32 %sm_off, %warp, 2; mov.u32 %lane, smem_rm; add.u32 %sm_off, %lane, %sm_off; st.shared.f32 [%sm_off], %acc;",
        "SYNC_RM:",
        "    bar.sync 0; setp.ne.u32 %p1, %r_tid, 0; @%p1 bra DONE_RM;",
        "    mov.f32 %acc, 0f00000000;",
    ])
    for w in range(8):
        lines.append(f"    ld.shared.f32 %tmp, [smem_rm + {w*4}]; add.rn.f32 %acc, %acc, %tmp;")
    lines.extend([
        "    mul.wide.u32 %off, %row, 4; add.u64 %addr, %vr_p, %off;",
        "    ld.global.f32 %old_vr, [%addr];",
        "    mul.rn.f32 %acc, %acc, %scale; fma.rn.f32 %acc, %b2, %old_vr, %acc;",
        "    st.global.f32 [%addr], %acc;",
        "DONE_RM:", "    ret;", "}",
    ])
    return "\n".join(lines) + "\n"


def emit_g2_col_mean(name: str) -> str:
    lines = [
        f"// Rattle v3 `gpu fn {name}` (128B coalesced BF16x8 col g^2 EMA, zero atomics)",
        f".visible .entry {name}(",
        "    .param .u64 p_vc, .param .u64 p_grad, .param .f32 p_b2,",
        "    .param .f32 p_scale, .param .u32 p_rows, .param .u32 p_cols",
        ") {",
        "    .shared .align 4 .f32 smem_cm[256];",
        "    .reg .pred %p0, %p1;",
        "    .reg .u32 %r_tid, %tx, %ty, %r_cta, %rows, %cols, %col_base, %r, %sm_idx, %sm_off, %ri;",
        "    .reg .u64 %vc_p, %g_p, %row_idx, %off, %addr;",
        "    .reg .b32 %gw<4>, %t0, %t1;",
        "    .reg .f32 %b2, %scale, %s<8>, %f0, %f1, %acc, %tmp, %old_vc;",
        "    ld.param.u64 %vc_p, [p_vc]; ld.param.u64 %g_p, [p_grad];",
        "    ld.param.f32 %b2, [p_b2]; ld.param.f32 %scale, [p_scale];",
        "    ld.param.u32 %rows, [p_rows]; ld.param.u32 %cols, [p_cols];",
        "    mov.u32 %r_tid, %tid.x; mov.u32 %r_cta, %ctaid.x;",
        "    and.b32 %tx, %r_tid, 7; shr.u32 %ty, %r_tid, 3;",
        "    shl.b32 %col_base, %r_cta, 6; mad.lo.u32 %col_base, %tx, 8, %col_base;",
        "    setp.ge.u32 %p0, %col_base, %cols; @%p0 bra DONE_CM;",
    ]
    for i in range(8):
        lines.append(f"    mov.f32 %s{i}, 0f00000000;")
    lines.extend([
        "    mov.u32 %r, %ty;",
        "LOOP_CM:",
        "    setp.ge.u32 %p0, %r, %rows; @%p0 bra RED_CM;",
        "    mul.wide.u32 %row_idx, %r, %cols; cvt.u64.u32 %off, %col_base;",
        "    add.u64 %off, %row_idx, %off; shl.b64 %off, %off, 1; add.u64 %addr, %g_p, %off;",
        "    ld.global.v4.u32 {%gw0, %gw1, %gw2, %gw3}, [%addr];",
    ])
    for i in range(4):
        lines.append(unpack2(f"%gw{i}", "%f0", "%f1", "%t0", "%t1").rstrip())
        lines.append(f"    fma.rn.f32 %s{2*i}, %f0, %f0, %s{2*i};")
        lines.append(f"    fma.rn.f32 %s{2*i+1}, %f1, %f1, %s{2*i+1};")
    lines.extend([
        "    add.u32 %r, %r, 32; bra LOOP_CM;",
        "RED_CM:",
        "    shl.b32 %sm_idx, %ty, 3; add.u32 %sm_idx, %sm_idx, %tx; shl.b32 %sm_off, %sm_idx, 2; mov.u32 %sm_idx, smem_cm; add.u32 %sm_off, %sm_idx, %sm_off;",
    ])
    for k in range(8):
        lines.extend([
            f"    st.shared.f32 [%sm_off], %s{k}; bar.sync 0;",
            f"    setp.ne.u32 %p1, %ty, 0; @%p1 bra NEXT_CM_{k};",
            "    mov.f32 %acc, 0f00000000; mov.u32 %ri, 0;",
            f"SUM_CM_{k}:",
            "    shl.b32 %sm_idx, %ri, 3; add.u32 %sm_idx, %sm_idx, %tx; shl.b32 %sm_idx, %sm_idx, 2; mov.u32 %r_cta, smem_cm; add.u32 %sm_idx, %r_cta, %sm_idx;",
            "    ld.shared.f32 %tmp, [%sm_idx]; add.rn.f32 %acc, %acc, %tmp;",
            f"    add.u32 %ri, %ri, 1; setp.lt.u32 %p1, %ri, 32; @%p1 bra SUM_CM_{k};",
            f"    add.u32 %sm_idx, %col_base, {k}; mul.wide.u32 %off, %sm_idx, 4; add.u64 %addr, %vc_p, %off;",
            "    ld.global.f32 %old_vc, [%addr]; mul.rn.f32 %acc, %acc, %scale; fma.rn.f32 %acc, %b2, %old_vc, %acc;",
            "    st.global.f32 [%addr], %acc;",
            f"NEXT_CM_{k}:", "    bar.sync 0;",
        ])
    lines.extend(["DONE_CM:", "    ret;", "}"])
    return "\n".join(lines) + "\n"


def emit_factored_adamw(name: str) -> str:
    lines = [
        f"// Rattle v3 `gpu fn {name}` (128-bit v4.f32 + BF16x4 single-pass FactoredAdamW)",
        f".visible .entry {name}(",
        "    .param .u64 p_master, .param .u64 p_m, .param .u64 p_param, .param .u64 p_grad,",
        "    .param .u64 p_vr, .param .u64 p_vc,",
        "    .param .f32 p_b1, .param .f32 p_omb1, .param .f32 p_wd, .param .f32 p_step, .param .f32 p_eps,",
        "    .param .u32 p_cols, .param .u32 p_n",
        ") {",
        "    .reg .pred %p0;",
        "    .reg .u32 %r_tid, %r_cta, %r_ntid, %vec, %base, %n, %cols, %row, %col;",
        "    .reg .u64 %w_p, %m_p, %par_p, %g_p, %vr_p, %vc_p, %off4, %off2, %roff, %coff, %addr;",
        "    .reg .b32 %gw<2>, %pw<2>, %t0, %t1;",
        "    .reg .f32 %b1, %omb1, %wd, %step, %eps, %vr_v, %vc<4>, %w<4>, %m<4>, %g<4>, %tv, %tu;",
        "    ld.param.u64 %w_p, [p_master]; ld.param.u64 %m_p, [p_m];",
        "    ld.param.u64 %par_p, [p_param]; ld.param.u64 %g_p, [p_grad];",
        "    ld.param.u64 %vr_p, [p_vr]; ld.param.u64 %vc_p, [p_vc];",
        "    ld.param.f32 %b1, [p_b1]; ld.param.f32 %omb1, [p_omb1];",
        "    ld.param.f32 %wd, [p_wd]; ld.param.f32 %step, [p_step]; ld.param.f32 %eps, [p_eps];",
        "    ld.param.u32 %cols, [p_cols]; ld.param.u32 %n, [p_n];",
        "    mov.u32 %r_tid, %tid.x; mov.u32 %r_cta, %ctaid.x; mov.u32 %r_ntid, %ntid.x;",
        "    mad.lo.u32 %vec, %r_cta, %r_ntid, %r_tid; shl.b32 %base, %vec, 2;",
        "    setp.ge.u32 %p0, %base, %n; @%p0 bra DONE_FAW;",
        "    div.u32 %row, %base, %cols; rem.u32 %col, %base, %cols;",
        "    mul.wide.u32 %off4, %base, 4; mul.wide.u32 %off2, %base, 2;",
        "    mul.wide.u32 %roff, %row, 4; mul.wide.u32 %coff, %col, 4;",
        "    add.u64 %addr, %vr_p, %roff; ld.global.f32 %vr_v, [%addr];",
        "    add.u64 %addr, %vc_p, %coff; ld.global.v4.f32 {%vc0, %vc1, %vc2, %vc3}, [%addr];",
        "    add.u64 %addr, %w_p, %off4; ld.global.v4.f32 {%w0, %w1, %w2, %w3}, [%addr];",
        "    add.u64 %addr, %m_p, %off4; ld.global.v4.f32 {%m0, %m1, %m2, %m3}, [%addr];",
        "    add.u64 %addr, %g_p, %off2; ld.global.v2.u32 {%gw0, %gw1}, [%addr];",
        unpack2("%gw0", "%g0", "%g1", "%t0", "%t1").rstrip(),
        unpack2("%gw1", "%g2", "%g3", "%t0", "%t1").rstrip(),
    ]
    for i in range(4):
        lines.extend([
            f"    mul.rn.f32 %tu, %omb1, %g{i}; fma.rn.f32 %m{i}, %b1, %m{i}, %tu;",
            f"    mul.rn.f32 %tv, %vr_v, %vc{i}; sqrt.rn.f32 %tv, %tv; add.rn.f32 %tv, %tv, %eps;",
            f"    mul.rn.f32 %tu, %step, %m{i}; div.rn.f32 %tu, %tu, %tv;",
            f"    mul.rn.f32 %w{i}, %w{i}, %wd; sub.rn.f32 %w{i}, %w{i}, %tu;",
        ])
    lines.extend([
        "    cvt.rn.bf16x2.f32 %pw0, %w1, %w0; cvt.rn.bf16x2.f32 %pw1, %w3, %w2;",
        "    add.u64 %addr, %w_p, %off4; st.global.v4.f32 [%addr], {%w0, %w1, %w2, %w3};",
        "    add.u64 %addr, %m_p, %off4; st.global.v4.f32 [%addr], {%m0, %m1, %m2, %m3};",
        "    add.u64 %addr, %par_p, %off2; st.global.v2.u32 [%addr], {%pw0, %pw1};",
        "DONE_FAW:", "    ret;", "}",
    ])
    return "\n".join(lines) + "\n"


def emit_adamw_1d(name: str, is_bf16: bool) -> str:
    tag = "A1B" if is_bf16 else "A1F"
    lines = [
        f"// Rattle v3 `gpu fn {name}` (128-bit v4.f32 single-pass 1D AdamW)",
        f".visible .entry {name}(",
        "    .param .u64 p_master, .param .u64 p_m, .param .u64 p_v, .param .u64 p_param, .param .u64 p_grad,",
        "    .param .f32 p_b1, .param .f32 p_omb1, .param .f32 p_b2, .param .f32 p_omb2,",
        "    .param .f32 p_inv_bc2, .param .f32 p_wd, .param .f32 p_step, .param .f32 p_eps, .param .u32 p_n",
        ") {",
        "    .reg .pred %p0;",
        "    .reg .u32 %r_tid, %r_cta, %r_ntid, %vec, %base, %n;",
        "    .reg .u64 %w_p, %m_p, %v_p, %par_p, %g_p, %off4, %off2, %addr;",
        "    .reg .b32 %gw<2>, %pw<2>, %t0, %t1;",
        "    .reg .f32 %b1, %omb1, %b2, %omb2, %ibc2, %wd, %step, %eps, %w<4>, %m<4>, %v<4>, %g<4>, %tv, %tu;",
        "    ld.param.u64 %w_p, [p_master]; ld.param.u64 %m_p, [p_m]; ld.param.u64 %v_p, [p_v];",
        "    ld.param.u64 %par_p, [p_param]; ld.param.u64 %g_p, [p_grad];",
        "    ld.param.f32 %b1, [p_b1]; ld.param.f32 %omb1, [p_omb1];",
        "    ld.param.f32 %b2, [p_b2]; ld.param.f32 %omb2, [p_omb2];",
        "    ld.param.f32 %ibc2, [p_inv_bc2]; ld.param.f32 %wd, [p_wd];",
        "    ld.param.f32 %step, [p_step]; ld.param.f32 %eps, [p_eps]; ld.param.u32 %n, [p_n];",
        "    mov.u32 %r_tid, %tid.x; mov.u32 %r_cta, %ctaid.x; mov.u32 %r_ntid, %ntid.x;",
        "    mad.lo.u32 %vec, %r_cta, %r_ntid, %r_tid; shl.b32 %base, %vec, 2;",
        f"    setp.ge.u32 %p0, %base, %n; @%p0 bra DONE_{tag};",
        "    mul.wide.u32 %off4, %base, 4; mul.wide.u32 %off2, %base, 2;",
        "    add.u64 %addr, %w_p, %off4; ld.global.v4.f32 {%w0, %w1, %w2, %w3}, [%addr];",
        "    add.u64 %addr, %m_p, %off4; ld.global.v4.f32 {%m0, %m1, %m2, %m3}, [%addr];",
        "    add.u64 %addr, %v_p, %off4; ld.global.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];",
    ]
    if is_bf16:
        lines.extend([
            "    add.u64 %addr, %g_p, %off2; ld.global.v2.u32 {%gw0, %gw1}, [%addr];",
            unpack2("%gw0", "%g0", "%g1", "%t0", "%t1").rstrip(),
            unpack2("%gw1", "%g2", "%g3", "%t0", "%t1").rstrip(),
        ])
    else:
        lines.append("    add.u64 %addr, %g_p, %off4; ld.global.v4.f32 {%g0, %g1, %g2, %g3}, [%addr];")
    for i in range(4):
        lines.extend([
            f"    mul.rn.f32 %tu, %omb1, %g{i}; fma.rn.f32 %m{i}, %b1, %m{i}, %tu;",
            f"    mul.rn.f32 %tv, %g{i}, %g{i}; mul.rn.f32 %tv, %omb2, %tv; fma.rn.f32 %v{i}, %b2, %v{i}, %tv;",
            f"    mul.rn.f32 %tv, %v{i}, %ibc2; sqrt.rn.f32 %tv, %tv; add.rn.f32 %tv, %tv, %eps;",
            f"    mul.rn.f32 %tu, %step, %m{i}; div.rn.f32 %tu, %tu, %tv;",
            f"    mul.rn.f32 %w{i}, %w{i}, %wd; sub.rn.f32 %w{i}, %w{i}, %tu;",
        ])
    lines.extend([
        "    add.u64 %addr, %w_p, %off4; st.global.v4.f32 [%addr], {%w0, %w1, %w2, %w3};",
        "    add.u64 %addr, %m_p, %off4; st.global.v4.f32 [%addr], {%m0, %m1, %m2, %m3};",
        "    add.u64 %addr, %v_p, %off4; st.global.v4.f32 [%addr], {%v0, %v1, %v2, %v3};",
    ])
    if is_bf16:
        lines.extend([
            "    cvt.rn.bf16x2.f32 %pw0, %w1, %w0; cvt.rn.bf16x2.f32 %pw1, %w3, %w2;",
            "    add.u64 %addr, %par_p, %off2; st.global.v2.u32 [%addr], {%pw0, %pw1};",
        ])
    else:
        lines.append("    add.u64 %addr, %par_p, %off4; st.global.v4.f32 [%addr], {%w0, %w1, %w2, %w3};")
    lines.extend([f"DONE_{tag}:", "    ret;", "}"])
    return "\n".join(lines) + "\n"


def emit_muon_momentum_norm(name: str) -> str:
    lines = [
        f"// Rattle v3.1 `gpu fn {name}` (128-bit v4.f32 + BF16x4 single-pass Muon M=beta*M+alpha*G + ||M||_F^2)",
        f".visible .entry {name}(",
        "    .param .u64 p_m, .param .u64 p_grad, .param .u64 p_norm_sq,",
        "    .param .f32 p_beta, .param .f32 p_alpha, .param .u32 p_n",
        ") {",
        "    .shared .align 4 .f32 smem_sq[8];",
        "    .reg .pred %p0, %p1;",
        "    .reg .u32 %r_tid, %r_cta, %r_ntid, %vec, %base, %n, %lane, %warp, %sm_off;",
        "    .reg .u64 %m_p, %g_p, %ns_p, %off4, %off2, %addr;",
        "    .reg .b32 %gw<2>, %t0, %t1;",
        "    .reg .f32 %beta, %alpha, %m<4>, %g<4>, %sq, %tmp, %bsum, %tu;",
        "    ld.param.u64 %m_p, [p_m]; ld.param.u64 %g_p, [p_grad]; ld.param.u64 %ns_p, [p_norm_sq];",
        "    ld.param.f32 %beta, [p_beta]; ld.param.f32 %alpha, [p_alpha]; ld.param.u32 %n, [p_n];",
        "    mov.u32 %r_tid, %tid.x; mov.u32 %r_cta, %ctaid.x; mov.u32 %r_ntid, %ntid.x;",
        "    mad.lo.u32 %vec, %r_cta, %r_ntid, %r_tid; shl.b32 %base, %vec, 2;",
        "    mov.f32 %sq, 0f00000000;",
        "    setp.ge.u32 %p0, %base, %n; @%p0 bra RED_MMN;",
        "    mul.wide.u32 %off4, %base, 4; mul.wide.u32 %off2, %base, 2;",
        "    add.u64 %addr, %m_p, %off4; ld.global.v4.f32 {%m0, %m1, %m2, %m3}, [%addr];",
        "    add.u64 %addr, %g_p, %off2; ld.global.v2.u32 {%gw0, %gw1}, [%addr];",
        unpack2("%gw0", "%g0", "%g1", "%t0", "%t1").rstrip(),
        unpack2("%gw1", "%g2", "%g3", "%t0", "%t1").rstrip(),
    ]
    for i in range(4):
        lines.extend([
            f"    mul.rn.f32 %tu, %alpha, %g{i}; fma.rn.f32 %m{i}, %beta, %m{i}, %tu;",
            f"    fma.rn.f32 %sq, %m{i}, %m{i}, %sq;",
        ])
    lines.extend([
        "    add.u64 %addr, %m_p, %off4; st.global.v4.f32 [%addr], {%m0, %m1, %m2, %m3};",
        "RED_MMN:",
        warp_reduce("add.rn.f32", "%sq", "%tmp"),
        "    and.b32 %lane, %r_tid, 31; shr.u32 %warp, %r_tid, 5;",
        "    setp.ne.u32 %p1, %lane, 0; @%p1 bra SM_MMN_SYNC;",
        "    shl.b32 %sm_off, %warp, 2; mov.u32 %lane, smem_sq; add.u32 %sm_off, %lane, %sm_off; st.shared.f32 [%sm_off], %sq;",
        "SM_MMN_SYNC:",
        "    bar.sync 0; setp.ne.u32 %p1, %r_tid, 0; @%p1 bra DONE_MMN;",
        "    mov.f32 %bsum, 0f00000000;",
    ])
    for w in range(8):
        lines.append(f"    ld.shared.f32 %tmp, [smem_sq + {w*4}]; add.rn.f32 %bsum, %bsum, %tmp;")
    lines.extend([
        "    atom.global.add.f32 %tmp, [%ns_p], %bsum;",
        "DONE_MMN:", "    ret;", "}",
    ])
    return "\n".join(lines) + "\n"


def emit_muon_update_rms_bf16(name: str) -> str:
    lines = [
        f"// Rattle v3.1 `gpu fn {name}` (128-bit v4.f32 + BF16x4 single-pass Muon RMS-scaled decoupled update)",
        f".visible .entry {name}(",
        "    .param .u64 p_master, .param .u64 p_param, .param .u64 p_ortho,",
        "    .param .f32 p_wd, .param .f32 p_step_rms, .param .u32 p_n",
        ") {",
        "    .reg .pred %p0;",
        "    .reg .u32 %r_tid, %r_cta, %r_ntid, %vec, %base, %n;",
        "    .reg .u64 %w_p, %par_p, %o_p, %off4, %off2, %addr;",
        "    .reg .b32 %ow<2>, %pw<2>, %t0, %t1;",
        "    .reg .f32 %wd, %neg_step, %w<4>, %o<4>;",
        "    ld.param.u64 %w_p, [p_master]; ld.param.u64 %par_p, [p_param]; ld.param.u64 %o_p, [p_ortho];",
        "    ld.param.f32 %wd, [p_wd]; ld.param.f32 %neg_step, [p_step_rms]; ld.param.u32 %n, [p_n];",
        "    neg.f32 %neg_step, %neg_step;",
        "    mov.u32 %r_tid, %tid.x; mov.u32 %r_cta, %ctaid.x; mov.u32 %r_ntid, %ntid.x;",
        "    mad.lo.u32 %vec, %r_cta, %r_ntid, %r_tid; shl.b32 %base, %vec, 2;",
        "    setp.ge.u32 %p0, %base, %n; @%p0 bra DONE_MUR;",
        "    mul.wide.u32 %off4, %base, 4; mul.wide.u32 %off2, %base, 2;",
        "    add.u64 %addr, %w_p, %off4; ld.global.v4.f32 {%w0, %w1, %w2, %w3}, [%addr];",
        "    add.u64 %addr, %o_p, %off2; ld.global.v2.u32 {%ow0, %ow1}, [%addr];",
        unpack2("%ow0", "%o0", "%o1", "%t0", "%t1").rstrip(),
        unpack2("%ow1", "%o2", "%o3", "%t0", "%t1").rstrip(),
    ]
    for i in range(4):
        lines.append(f"    mul.rn.f32 %w{i}, %w{i}, %wd; fma.rn.f32 %w{i}, %neg_step, %o{i}, %w{i};")
    lines.extend([
        "    cvt.rn.bf16x2.f32 %pw0, %w1, %w0; cvt.rn.bf16x2.f32 %pw1, %w3, %w2;",
        "    add.u64 %addr, %w_p, %off4; st.global.v4.f32 [%addr], {%w0, %w1, %w2, %w3};",
        "    add.u64 %addr, %par_p, %off2; st.global.v2.u32 [%addr], {%pw0, %pw1};",
        "DONE_MUR:", "    ret;", "}",
    ])
    return "\n".join(lines) + "\n"


def emit_qk_clip_head_bf16(name: str) -> str:
    lines = [
        f"// Rattle v3.1 `gpu fn {name}` (Zero-sync per-head QK-Clip on FP32 master + BF16 param)",
        f".visible .entry {name}(",
        "    .param .u64 p_master, .param .u64 p_param, .param .u64 p_smax,",
        "    .param .f32 p_tau, .param .u32 p_head_elems, .param .u32 p_n_heads",
        ") {",
        "    .reg .pred %p0, %p_ok;",
        "    .reg .u32 %h, %nh, %he, %r_tid, %r_ntid, %r_ctay, %vec, %local_base, %global_base;",
        "    .reg .u64 %w_p, %par_p, %sm_p, %off4, %off2, %addr;",
        "    .reg .b32 %pw<2>;",
        "    .reg .f32 %tau, %smax, %gamma, %scale, %w<4>;",
        "    ld.param.u64 %w_p, [p_master]; ld.param.u64 %par_p, [p_param]; ld.param.u64 %sm_p, [p_smax];",
        "    ld.param.f32 %tau, [p_tau]; ld.param.u32 %he, [p_head_elems]; ld.param.u32 %nh, [p_n_heads];",
        "    mov.u32 %h, %ctaid.x; setp.ge.u32 %p0, %h, %nh; @%p0 bra DONE_QKC;",
        "    mul.wide.u32 %off4, %h, 4; add.u64 %addr, %sm_p, %off4; ld.global.f32 %smax, [%addr];",
        "    setp.le.f32 %p_ok, %smax, %tau; @%p_ok bra DONE_QKC;",
        "    mov.u32 %r_ctay, %ctaid.y; mov.u32 %r_ntid, %ntid.x; mov.u32 %r_tid, %tid.x; mad.lo.u32 %vec, %r_ctay, %r_ntid, %r_tid; shl.b32 %local_base, %vec, 2;",
        "    setp.ge.u32 %p0, %local_base, %he; @%p0 bra DONE_QKC;",
        "    div.rn.f32 %gamma, %tau, %smax; sqrt.rn.f32 %scale, %gamma;",
        "    mad.lo.u32 %global_base, %h, %he, %local_base;",
        "    mul.wide.u32 %off4, %global_base, 4; mul.wide.u32 %off2, %global_base, 2;",
        "    add.u64 %addr, %w_p, %off4; ld.global.v4.f32 {%w0, %w1, %w2, %w3}, [%addr];",
        "    mul.rn.f32 %w0, %w0, %scale; mul.rn.f32 %w1, %w1, %scale;",
        "    mul.rn.f32 %w2, %w2, %scale; mul.rn.f32 %w3, %w3, %scale;",
        "    cvt.rn.bf16x2.f32 %pw0, %w1, %w0; cvt.rn.bf16x2.f32 %pw1, %w3, %w2;",
        "    add.u64 %addr, %w_p, %off4; st.global.v4.f32 [%addr], {%w0, %w1, %w2, %w3};",
        "    add.u64 %addr, %par_p, %off2; st.global.v2.u32 [%addr], {%pw0, %pw1};",
        "DONE_QKC:", "    ret;", "}",
    ]
    return "\n".join(lines) + "\n"
