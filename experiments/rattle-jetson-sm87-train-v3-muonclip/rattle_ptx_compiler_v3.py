#!/usr/bin/env python3
"""rattle-ptx v3: Upgraded Rattle GPU Compiler targeting NVIDIA SM87 (Jetson AGX Orin)."""
import argparse, hashlib, json, subprocess, sys
from pathlib import Path

V2_DIR = Path("/mnt/jetson-ssd/agillm3-700m-looped-pretrain/rattle_ptx_v2")
V3_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(V2_DIR))
sys.path.insert(0, str(V3_DIR))
import rattle_ptx_compiler as v2c  # noqa: E402
import ptx_emitters_opt as opt_e   # noqa: E402


def emit_fused_ce_bf16(name: str) -> str:
    lines = [
        f"// Rattle v3 `gpu fn {name}` (branch-free online-softmax CE fwd + in-place BF16 bwd)",
        f".visible .entry {name}(",
        "    .param .u64 p_logits, .param .u64 p_targets, .param .u64 p_losses,",
        "    .param .f32 p_scale, .param .u32 p_vocab, .param .u32 p_rows",
        ") {",
        "    .shared .align 4 .f32 smem_max[8];",
        "    .shared .align 4 .f32 smem_sum[8];",
        "    .reg .pred %p0, %p1, %p_ign;",
        "    .reg .u32 %r_tid, %row, %rows, %vocab, %j, %lane, %warp, %sm_off, %tg_u32;",
        "    .reg .s64 %tg_s64, %v_s64;",
        "    .reg .u64 %l_p, %t_p, %o_p, %row_off, %off, %addr;",
        "    .reg .u16 %h16;",
        "    .reg .b32 %b0, %pack32;",
        "    .reg .f32 %scale, %lmax, %lsum, %nmax, %x, %d1, %d2, %e1, %e2, %tmp, %rmax, %rsum, %inv_s, %g, %xt, %lse;",
        "    ld.param.u64 %l_p, [p_logits]; ld.param.u64 %t_p, [p_targets]; ld.param.u64 %o_p, [p_losses];",
        "    ld.param.f32 %scale, [p_scale]; ld.param.u32 %vocab, [p_vocab]; ld.param.u32 %rows, [p_rows];",
        "    mov.u32 %row, %ctaid.x; setp.ge.u32 %p0, %row, %rows; @%p0 bra DONE_CE;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mul.wide.u32 %off, %row, 8; add.u64 %addr, %t_p, %off; ld.global.s64 %tg_s64, [%addr];",
        "    cvt.s64.u32 %v_s64, %vocab;",
        "    mul.wide.u32 %row_off, %row, %vocab; shl.b64 %row_off, %row_off, 1; add.u64 %l_p, %l_p, %row_off;",
        "    setp.lt.s64 %p_ign, %tg_s64, 0;",
        "    setp.ge.or.s64 %p_ign, %tg_s64, %v_s64, %p_ign;",
        "    @%p_ign bra IGN_CE;",
        "    cvt.u32.s64 %tg_u32, %tg_s64;",
        "    mov.f32 %lmax, 0fff7fffff; mov.f32 %lsum, 0f00000000; mov.u32 %j, %r_tid;",
        "PASS1_CE:",
        "    setp.ge.u32 %p0, %j, %vocab; @%p0 bra RED_MAX_CE;",
        "    mul.wide.u32 %off, %j, 2; add.u64 %addr, %l_p, %off; ld.global.u16 %h16, [%addr];",
        "    cvt.u32.u16 %sm_off, %h16; shl.b32 %b0, %sm_off, 16; mov.b32 %x, %b0;",
        "    max.f32 %nmax, %lmax, %x;",
        "    sub.rn.f32 %d1, %lmax, %nmax; mul.rn.f32 %d1, %d1, 0f3fb8aa3b; ex2.approx.f32 %e1, %d1;",
        "    sub.rn.f32 %d2, %x, %nmax; mul.rn.f32 %d2, %d2, 0f3fb8aa3b; ex2.approx.f32 %e2, %d2;",
        "    fma.rn.f32 %lsum, %lsum, %e1, %e2; mov.f32 %lmax, %nmax;",
        "    add.u32 %j, %j, 256; bra PASS1_CE;",
        "RED_MAX_CE:",
        "    mov.f32 %rmax, %lmax;",
        opt_e.warp_reduce("max.f32", "%rmax", "%tmp"),
        "    and.b32 %lane, %r_tid, 31; shr.u32 %warp, %r_tid, 5;",
        "    setp.ne.u32 %p1, %lane, 0; @%p1 bra SM_MAX_SYNC;",
        "    shl.b32 %sm_off, %warp, 2; mov.u32 %lane, smem_max; add.u32 %sm_off, %lane, %sm_off; st.shared.f32 [%sm_off], %rmax;",
        "SM_MAX_SYNC:",
        "    bar.sync 0; setp.ne.u32 %p1, %r_tid, 0; @%p1 bra LOAD_RMAX;",
        "    ld.shared.f32 %rmax, [smem_max];",
    ]
    for w in range(1, 8):
        lines.append(f"    ld.shared.f32 %tmp, [smem_max + {w*4}]; max.f32 %rmax, %rmax, %tmp;")
    lines.extend([
        "    st.shared.f32 [smem_max], %rmax;",
        "LOAD_RMAX:",
        "    bar.sync 0; ld.shared.f32 %rmax, [smem_max];",
        "    sub.rn.f32 %d1, %lmax, %rmax; mul.rn.f32 %d1, %d1, 0f3fb8aa3b; ex2.approx.f32 %e1, %d1;",
        "    mul.rn.f32 %lsum, %lsum, %e1;",
        opt_e.warp_reduce("add.rn.f32", "%lsum", "%tmp"),
        "    and.b32 %lane, %r_tid, 31; setp.ne.u32 %p1, %lane, 0; @%p1 bra SM_SUM_SYNC;",
        "    shl.b32 %sm_off, %warp, 2; mov.u32 %lane, smem_sum; add.u32 %sm_off, %lane, %sm_off; st.shared.f32 [%sm_off], %lsum;",
        "SM_SUM_SYNC:",
        "    bar.sync 0; setp.ne.u32 %p1, %r_tid, 0; @%p1 bra LOAD_RSUM;",
        "    mov.f32 %rsum, 0f00000000;",
    ])
    for w in range(8):
        lines.append(f"    ld.shared.f32 %tmp, [smem_sum + {w*4}]; add.rn.f32 %rsum, %rsum, %tmp;")
    lines.extend([
        "    st.shared.f32 [smem_sum], %rsum;",
        "    mul.wide.u32 %off, %tg_u32, 2; add.u64 %addr, %l_p, %off; ld.global.u16 %h16, [%addr];",
        "    cvt.u32.u16 %sm_off, %h16; shl.b32 %b0, %sm_off, 16; mov.b32 %xt, %b0;",
        "    lg2.approx.f32 %lse, %rsum; fma.rn.f32 %lse, %lse, 0f3f317218, %rmax; sub.rn.f32 %lse, %lse, %xt;",
        "    mul.wide.u32 %off, %row, 4; add.u64 %addr, %o_p, %off; st.global.f32 [%addr], %lse;",
        "LOAD_RSUM:",
        "    bar.sync 0; setp.eq.f32 %p1, %scale, 0f00000000; @%p1 bra DONE_CE;",
        "    ld.shared.f32 %rsum, [smem_sum]; div.rn.f32 %inv_s, %scale, %rsum;",
        "    mov.u32 %j, %r_tid;",
        "PASS2_CE:",
        "    setp.ge.u32 %p0, %j, %vocab; @%p0 bra DONE_CE;",
        "    mul.wide.u32 %off, %j, 2; add.u64 %addr, %l_p, %off; ld.global.u16 %h16, [%addr];",
        "    cvt.u32.u16 %sm_off, %h16; shl.b32 %b0, %sm_off, 16; mov.b32 %x, %b0;",
        "    sub.rn.f32 %d2, %x, %rmax; mul.rn.f32 %d2, %d2, 0f3fb8aa3b; ex2.approx.f32 %e2, %d2;",
        "    mul.rn.f32 %g, %e2, %inv_s;",
        "    setp.eq.u32 %p1, %j, %tg_u32; @%p1 sub.rn.f32 %g, %g, %scale;",
        "    cvt.rn.bf16x2.f32 %pack32, %g, %g; mov.b32 %sm_off, %pack32; cvt.u16.u32 %h16, %sm_off;",
        "    st.global.u16 [%addr], %h16;",
        "    add.u32 %j, %j, 256; bra PASS2_CE;",
        "IGN_CE:",
        "    setp.ne.u32 %p1, %r_tid, 0; @%p1 bra IGN_ZERO;",
        "    mul.wide.u32 %off, %row, 4; add.u64 %addr, %o_p, %off; st.global.f32 [%addr], 0f00000000;",
        "IGN_ZERO:",
        "    setp.eq.f32 %p1, %scale, 0f00000000; @%p1 bra DONE_CE; mov.u32 %j, %r_tid;",
        "IGN_LOOP:",
        "    setp.ge.u32 %p0, %j, %vocab; @%p0 bra DONE_CE;",
        "    mul.wide.u32 %off, %j, 2; add.u64 %addr, %l_p, %off; st.global.u16 [%addr], 0;",
        "    add.u32 %j, %j, 256; bra IGN_LOOP;",
        "DONE_CE:", "    ret;", "}",
    ])
    return "\n".join(lines) + "\n"


def emit_ptx_v3(k: dict) -> str:
    name, body = k["name"], k["body"]
    if "fused_bf16_g2_row_mean_v4" in body: return opt_e.emit_g2_row_mean(name)
    if "fused_bf16_g2_col_mean_v4" in body: return opt_e.emit_g2_col_mean(name)
    if "fused_factored_adamw_v4_bf16" in body: return opt_e.emit_factored_adamw(name)
    if "fused_adamw_1d_v4_bf16" in body: return opt_e.emit_adamw_1d(name, is_bf16=True)
    if "fused_adamw_1d_v4_f32" in body: return opt_e.emit_adamw_1d(name, is_bf16=False)
    if "fused_ce_online_bf16" in body: return emit_fused_ce_bf16(name)
    if "fused_muon_momentum_norm_v4" in body: return opt_e.emit_muon_momentum_norm(name)
    if "fused_muon_update_rms_v4_bf16" in body: return opt_e.emit_muon_update_rms_bf16(name)
    if "fused_qk_clip_head_v4_bf16" in body: return opt_e.emit_qk_clip_head_bf16(name)
    return v2c.emit_ptx_for_kernel(k)


def compile_v3(rt_path: Path, ptx_out: Path, cubin_out: Path, ptxas: str = "/usr/local/cuda/bin/ptxas"):
    src = rt_path.read_text()
    kernels = v2c.parse_rt_gpu_module(src)
    header = (
        "// SPDX-License-Identifier: Apache-2.0\n"
        f"// Generated by rattle-ptx v3 from {rt_path.name}\n"
        ".version 8.5\n.target sm_87\n.address_size 64\n\n"
    )
    ptx = header + "\n".join(emit_ptx_v3(k) for k in kernels)
    ptx_out.write_text(ptx)
    subprocess.run([ptxas, "-arch=sm_87", "-O3", str(ptx_out), "-o", str(cubin_out)], check=True)
    info = {
        "source_rt": str(rt_path),
        "source_sha256": hashlib.sha256(src.encode()).hexdigest(),
        "kernel_count": len(kernels),
        "kernels_compiled": [k["name"] for k in kernels],
        "ptx_path": str(ptx_out),
        "ptx_sha256": hashlib.sha256(ptx.encode()).hexdigest(),
        "cubin_path": str(cubin_out),
        "cubin_bytes": cubin_out.stat().st_size,
        "cubin_sha256": hashlib.file_digest(cubin_out.open("rb"), "sha256").hexdigest(),
    }
    (V3_DIR / "rattle_ptx_v3_compile_receipt.json").write_text(json.dumps(info, indent=2))
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("--emit-ptx", type=Path, required=True)
    ap.add_argument("--emit-cubin", type=Path, required=True)
    args = ap.parse_args()
    print(json.dumps(compile_v3(args.source, args.emit_ptx, args.emit_cubin), indent=2))
