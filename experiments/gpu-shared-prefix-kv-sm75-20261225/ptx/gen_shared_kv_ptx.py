"""Generate Pure-Rattle sm_75 PTX 7.5 kernels for Shared-Prefix Multi-Agent KV Reuse
(blood.cpp architecture ported to Rattle CUDA sm_75).

Emits:
  1. rgpu_shared_prefix_attn_f16_d128_m32  (D=128, 32 query rows/CTA, TK=16, 128-bit v4.u32 K/V loads)
  2. rgpu_shared_prefix_attn_f16_d128_m64  (D=128, 64 query rows/CTA, TK=16, reads K/V ONCE for 16 agents x 4 GQA!)
  3. rgpu_shared_prefix_attn_f16_d64_m32   (D=64,  32 query rows/CTA, TK=32, 128-bit v4.u32 K/V loads)
  4. rgpu_shared_prefix_attn_f16_d64_m64   (D=64,  64 query rows/CTA, TK=32, reads K/V ONCE for 16 agents x 4 GQA!)
  5. rgpu_private_tail_attn_f16_d128       (D=128, 4 warps/CTA, private per-agent tail GQA R<=4, early-exit on len=0)
  6. rgpu_private_tail_attn_f16_d64        (D=64,  4 warps/CTA, private per-agent tail GQA R<=4, early-exit on len=0)
  7. rgpu_attn_splitk_merge                (Exact numerically-stable log-sum-exp merge over prefix chunks + private tail)
  8. rgpu_naive_per_agent_attn_f16_d128    (Matched apples-to-apples control: independent per-agent KV reads, same v4+smem+split-K)
  9. rgpu_naive_per_agent_attn_f16_d64     (Matched apples-to-apples control for D=64)
 10. rgpu_kv_append_f16                    (Bounds-checked FP32 -> FP16 private-tail / prefix KV write)
 11. rgpu_rope_neox_multi_agent            (Per-agent NeoX half-split RoPE supporting heterogeneous positions)
 12. rgpu_rmsnorm_f32                      (Warp-reduced RMSNorm over [B, D_model])
 13. rgpu_swiglu_f32                       (Fused SiLU(gate) * up)
 14. rgpu_add_inplace_f32                  (Residual y += x)
 15. rgpu_gemm_f16w_b16                    (Batched FP16-weight x FP32-act decode GEMM reading W ONCE for B<=16 agents)
 16. rgpu_gemm_q4_0_b16                    (Batched GGML Q4_0-weight x FP32-act decode GEMM reading W ONCE for B<=16 agents)
"""
import hashlib
import pathlib
import struct

NEG_INF_HEX = "0f" + struct.pack(">f", -1.0e30).hex().upper()
LOG2E_HEX = "0f" + struct.pack(">f", 1.4426950408889634).hex().upper()


def _warp_sum_f32(f_acc: str, f_tmp: str, r0: str, r1: str) -> str:
    lines = []
    for off in (16, 8, 4, 2, 1):
        lines.append(f"    mov.b32 {r0}, {f_acc};")
        lines.append(f"    shfl.sync.bfly.b32 {r1}, {r0}, {off}, 0x1f, 0xffffffff;")
        lines.append(f"    mov.b32 {f_tmp}, {r1};")
        lines.append(f"    add.rn.f32 {f_acc}, {f_acc}, {f_tmp};")
    return "\n".join(lines)


def emit_shared_prefix_kernel(D: int, NR: int) -> str:
    """Emit rgpu_shared_prefix_attn_f16_d{D}_m{8*NR}.
    256 threads (8 warps), each warp owns NR query rows (M_CTA = 8 * NR).
    D=128 -> W=4 floats/lane, TK=16 tokens/tile (16*128*2 = 4096 B smK + 4096 B smV).
    D=64  -> W=2 floats/lane, TK=32 tokens/tile (32*64*2  = 4096 B smK + 4096 B smV).
    Each thread loads ONE 128-bit v4.u32 (16 B = 8 halfs) per tile for K and one for V!
    """
    assert D in (64, 128)
    W = D // 32
    TK = 4096 // (D * 2)  # 16 for D=128, 32 for D=64
    M_CTA = 8 * NR
    name = f"rgpu_shared_prefix_attn_f16_d{D}_m{M_CTA}"
    row_shift = 4 if D == 128 else 3  # 16 v4/row for D=128; 8 v4/row for D=64
    col_mask = (1 << row_shift) - 1
    row_bytes = D * 2  # 256 for D=128, 128 for D=64
    lane_smem_stride = W * 2  # 8 bytes for D=128, 4 bytes for D=64

    # Named register pools
    q_regs = [[f"%fq_{r}_{j}" for j in range(W)] for r in range(NR)]
    o_regs = [[f"%fo_{r}_{j}" for j in range(W)] for r in range(NR)]
    m_regs = [f"%fm_{r}" for r in range(NR)]
    z_regs = [f"%fz_{r}" for r in range(NR)]
    v_preds = [f"%pv_{r}" for r in range(NR)]
    a_regs = [f"%ra_{r}" for r in range(NR)]
    h_regs = [f"%rh_{r}" for r in range(NR)]

    decl_f = [r for sub in q_regs for r in sub] + [r for sub in o_regs for r in sub] + m_regs + z_regs
    decl_r = a_regs + h_regs

    lines = [
        f".visible .entry {name}(",
        "    .param .u64 pQ, .param .u64 pKp, .param .u64 pVp,",
        "    .param .u64 pPo, .param .u64 pPm, .param .u64 pPz,",
        "    .param .u32 pB, .param .u32 pHq, .param .u32 pHkv, .param .u32 pR,",
        "    .param .u32 pPlen, .param .u32 pPcap, .param .u32 pChunk,",
        "    .param .f32 pScale",
        ")",
        ".maxntid 128, 1, 1",
        ".minnctapersm 4",
        "{",
        "    .shared .align 16 .b8 smK[4096];",
        "    .shared .align 16 .b8 smV[4096];",
        "    .reg .pred %p<12>;",
        "    .reg .pred " + ", ".join(v_preds) + ";",
        "    .reg .u32 %r<44>;",
        "    .reg .b32 %bm<4>;",
        "    .reg .b32 " + ", ".join(decl_r) + ";",
        "    .reg .u64 %rd<20>;",
        "    .reg .b16 %h<10>;",
        "    .reg .f32 %f<20>;",
        "    .reg .f32 " + ", ".join(decl_f) + ";",
        "",
        "    ld.param.u64 %rd0, [pQ];",
        "    ld.param.u64 %rd1, [pKp];",
        "    ld.param.u64 %rd2, [pVp];",
        "    ld.param.u64 %rd3, [pPo];",
        "    ld.param.u64 %rd4, [pPm];",
        "    ld.param.u64 %rd5, [pPz];",
        "    ld.param.u32 %r0, [pB];",
        "    ld.param.u32 %r1, [pHq];",
        "    ld.param.u32 %r2, [pHkv];",
        "    ld.param.u32 %r3, [pR];",
        "    ld.param.u32 %r4, [pPlen];",
        "    ld.param.u32 %r5, [pPcap];",
        "    ld.param.u32 %r6, [pChunk];",
        "    ld.param.f32 %f0, [pScale];",
        "",
        "    mov.u32 %r7, %tid.x;       // tid 0..255",
        "    shr.u32 %r8, %r7, 5;       // warp_id 0..7",
        "    and.b32 %r9, %r7, 31;      // lane 0..31",
        "    mov.u32 %r10, %ctaid.x;    // part_idx",
        "    mov.u32 %r11, %ctaid.y;    // kv_h",
        "    mov.u32 %r12, %ctaid.z;    // row_tile",
        "",
        "    // Chunk token bounds [t_start, t_end)",
        "    mul.lo.u32 %r13, %r10, %r6;        // t_start",
        "    add.u32 %r14, %r13, %r6;           // t_start + chunk",
        "    min.u32 %r14, %r14, %r4;           // t_end = min(plen, t_start+chunk)",
        "    mul.lo.u32 %r15, %r0, %r3;         // M_total = B * R",
        "    mul.lo.u32 %r16, %r11, %r3;        // kv_h * R = base_q_head",
        f"    mul.lo.u32 %r17, %r12, {M_CTA};    // tile_row_base",
        f"    mul.lo.u32 %r18, %r8, {NR};        // warp_row_off",
        "    add.u32 %r17, %r17, %r18;          // warp_m_base",
        "",
        "    // Load NR query rows into registers & initialize O, m, z",
    ]
    for r in range(NR):
        lines += [
            f"    add.u32 %r19, %r17, {r};",
            f"    setp.lt.u32 {v_preds[r]}, %r19, %r15;",
            f"    mov.f32 {m_regs[r]}, {NEG_INF_HEX};",
            f"    mov.f32 {z_regs[r]}, 0f00000000;",
        ]
        for j in range(W):
            lines.append(f"    mov.f32 {q_regs[r][j]}, 0f00000000;")
            lines.append(f"    mov.f32 {o_regs[r][j]}, 0f00000000;")
        lines += [
            f"    @!{v_preds[r]} bra L_{name}_QSKIP_{r};",
            f"    div.u32 {a_regs[r]}, %r19, %r3;      // agent_a = m / R",
            f"    rem.u32 %r20, %r19, %r3;             // sub_h = m % R",
            f"    add.u32 {h_regs[r]}, %r16, %r20;     // q_head = kv_h*R + sub_h",
            f"    mad.lo.u32 %r21, {a_regs[r]}, %r1, {h_regs[r]}; // q_row = a*Hq + q_head",
            f"    mul.lo.u32 %r22, %r21, {D};",
            f"    mad.lo.u32 %r22, %r9, {W}, %r22;",
            "    mul.wide.u32 %rd6, %r22, 4;",
            "    add.u64 %rd6, %rd0, %rd6;",
        ]
        if W == 4:
            lines += [
                f"    ld.global.v4.f32 {{{q_regs[r][0]}, {q_regs[r][1]}, {q_regs[r][2]}, {q_regs[r][3]}}}, [%rd6];",
            ]
        else:
            lines += [
                f"    ld.global.v2.f32 {{{q_regs[r][0]}, {q_regs[r][1]}}}, [%rd6];",
            ]
        for j in range(W):
            lines.append(f"    mul.rn.f32 {q_regs[r][j]}, {q_regs[r][j]}, %f0;")
        lines.append(f"L_{name}_QSKIP_{r}:")

    # Shared memory base + tile loader thread mapping
    lines += [
        "",
        "    // Base pointers for K_pref[kv_h, 0, 0] and V_pref[kv_h, 0, 0]",
        "    mul.wide.u32 %rd7, %r11, %r5;          // kv_h * P_cap",
        f"    mul.lo.u64 %rd7, %rd7, {row_bytes};    // byte offset",
        "    add.u64 %rd8, %rd1, %rd7;              // K_head_base",
        "    add.u64 %rd9, %rd2, %rd7;              // V_head_base",
        "",
        f"    shr.u32 %r23, %r7, {row_shift};        // load_t = tid >> row_shift",
        f"    and.b32 %r24, %r7, {col_mask};         // load_v4 = tid & col_mask",
        "    shl.b32 %r25, %r24, 4;                 // load_col_bytes = load_v4 * 16",
        "    shl.b32 %r26, %r7, 4;                  // smem_store_off = tid * 16",
        "    mov.u32 %r27, smK;",
        "    mov.u32 %r28, smV;",
        "    add.u32 %r29, %r27, %r26;              // smK_st_ptr",
        "    add.u32 %r30, %r28, %r26;              // smV_st_ptr",
        f"    mul.lo.u32 %r31, %r9, {lane_smem_stride}; // lane byte offset in smem row",
        "",
        "    mov.u32 %r32, %r13;                    // t0 = t_start",
        f"L_{name}_TILE_LOOP:",
        "    setp.ge.u32 %p0, %r32, %r14;",
        f"    @%p0 bra L_{name}_TILE_DONE;",
        "",
        "    // Cooperative 128-bit coalesced load of TK FP16 tokens into smK and smV",
        "    add.u32 %r33, %r32, %r23;              // glob_t = t0 + load_t",
        "    setp.lt.u32 %p1, %r33, %r14;",
        "    mov.u32 %r34, 0; mov.u32 %r35, 0; mov.u32 %r36, 0; mov.u32 %r37, 0;",
        "    mov.u32 %r38, 0; mov.u32 %r39, 0; mov.u32 %r40, 0; mov.u32 %r41, 0;",
        f"    @!%p1 bra L_{name}_ZERO_LD;",
        f"    mul.wide.u32 %rd10, %r33, {row_bytes};",
        "    cvt.u64.u32 %rd11, %r25;",
        "    add.u64 %rd10, %rd10, %rd11;",
        "    add.u64 %rd12, %rd8, %rd10;",
        "    ld.global.v4.u32 {%r34, %r35, %r36, %r37}, [%rd12];",
        "    add.u64 %rd13, %rd9, %rd10;",
        "    ld.global.v4.u32 {%r38, %r39, %r40, %r41}, [%rd13];",
        f"L_{name}_ZERO_LD:",
        "    st.shared.v4.u32 [%r29], {%r34, %r35, %r36, %r37};",
        "    st.shared.v4.u32 [%r30], {%r38, %r39, %r40, %r41};",
        "    bar.sync 0;",
        "",
        "    // Inner token loop over valid tokens in this tile",
        "    sub.u32 %r42, %r14, %r32;",
        f"    min.u32 %r42, %r42, {TK};              // n_tok",
        "    mov.u32 %r43, 0;                       // lt = 0",
        f"L_{name}_TOK_LOOP:",
        "    setp.ge.u32 %p2, %r43, %r42;",
        f"    @%p2 bra L_{name}_TOK_DONE;",
        "",
        f"    mad.lo.u32 %r33, %r43, {row_bytes}, %r31;",
        "    add.u32 %r34, %r27, %r33;              // smK_ld_ptr",
        "    add.u32 %r35, %r28, %r33;              // smV_ld_ptr",
    ]
    if W == 4:
        lines += [
            "    ld.shared.v2.u32 {%r36, %r37}, [%r34];",
            "    mov.b32 {%h0, %h1}, %r36; cvt.f32.f16 %f1, %h0; cvt.f32.f16 %f2, %h1;",
            "    mov.b32 {%h2, %h3}, %r37; cvt.f32.f16 %f3, %h2; cvt.f32.f16 %f4, %h3;",
            "    ld.shared.v2.u32 {%r38, %r39}, [%r35];",
            "    mov.b32 {%h4, %h5}, %r38; cvt.f32.f16 %f5, %h4; cvt.f32.f16 %f6, %h5;",
            "    mov.b32 {%h6, %h7}, %r39; cvt.f32.f16 %f7, %h6; cvt.f32.f16 %f8, %h7;",
        ]
    else:
        lines += [
            "    ld.shared.u32 %r36, [%r34];",
            "    mov.b32 {%h0, %h1}, %r36; cvt.f32.f16 %f1, %h0; cvt.f32.f16 %f2, %h1;",
            "    ld.shared.u32 %r38, [%r35];",
            "    mov.b32 {%h4, %h5}, %r38; cvt.f32.f16 %f5, %h4; cvt.f32.f16 %f6, %h5;",
        ]

    # Reuse K_vec (%f1..%fW) and V_vec (%f5..%f{4+W}) across ALL NR query rows in registers!
    for r in range(NR):
        if W == 4:
            lines += [
                f"    mul.rn.f32 %f9, {q_regs[r][0]}, %f1;",
                f"    fma.rn.f32 %f9, {q_regs[r][1]}, %f2, %f9;",
                f"    fma.rn.f32 %f9, {q_regs[r][2]}, %f3, %f9;",
                f"    fma.rn.f32 %f9, {q_regs[r][3]}, %f4, %f9;",
            ]
        else:
            lines += [
                f"    mul.rn.f32 %f9, {q_regs[r][0]}, %f1;",
                f"    fma.rn.f32 %f9, {q_regs[r][1]}, %f2, %f9;",
            ]
        lines += [
            _warp_sum_f32("%f9", "%f10", "%r36", "%r37"),
            f"    max.f32 %f11, {m_regs[r]}, %f9;          // m_new",
            f"    sub.rn.f32 %f12, {m_regs[r]}, %f11;",
            f"    mul.rn.f32 %f12, %f12, {LOG2E_HEX};",
            "    ex2.approx.f32 %f13, %f12;             // alpha",
            f"    setp.eq.f32 %p3, {z_regs[r]}, 0f00000000;",
            "    selp.f32 %f13, 0f00000000, %f13, %p3;",
            "    sub.rn.f32 %f14, %f9, %f11;",
            f"    mul.rn.f32 %f14, %f14, {LOG2E_HEX};",
            "    ex2.approx.f32 %f15, %f14;             // w",
            f"    fma.rn.f32 {z_regs[r]}, {z_regs[r]}, %f13, %f15;",
            f"    mov.f32 {m_regs[r]}, %f11;",
        ]
        for j in range(W):
            lines += [
                f"    mul.rn.f32 {o_regs[r][j]}, {o_regs[r][j]}, %f13;",
                f"    fma.rn.f32 {o_regs[r][j]}, %f15, %f{5 + j}, {o_regs[r][j]};",
            ]

    lines += [
        "    add.u32 %r43, %r43, 1;",
        f"    bra L_{name}_TOK_LOOP;",
        f"L_{name}_TOK_DONE:",
        "    bar.sync 0;",
        f"    add.u32 %r32, %r32, {TK};",
        f"    bra L_{name}_TILE_LOOP;",
        f"L_{name}_TILE_DONE:",
        "",
        "    // Store partial outputs to part_o[part_idx, a, q_head, d], part_m, part_z",
        "    mul.lo.u32 %r33, %r10, %r0;            // part_idx * B",
        "    mul.lo.u32 %r33, %r33, %r1;            // part_idx * B * Hq",
        "    setp.eq.u32 %p4, %r9, 0;               // lane == 0",
    ]
    for r in range(NR):
        lines += [
            f"    @!{v_preds[r]} bra L_{name}_STSKIP_{r};",
            f"    mad.lo.u32 %r34, {a_regs[r]}, %r1, {h_regs[r]}; // a*Hq + q_head",
            "    add.u32 %r34, %r33, %r34;              // flat_row = part*B*Hq + a*Hq + q_head",
            f"    mul.wide.u32 %rd14, %r34, {D};",
            f"    mad.wide.u32 %rd14, %r9, {W}, %rd14;",
            "    shl.b64 %rd14, %rd14, 2;",
            "    add.u64 %rd14, %rd3, %rd14;",
        ]
        if W == 4:
            lines.append(f"    st.global.v4.f32 [%rd14], {{{o_regs[r][0]}, {o_regs[r][1]}, {o_regs[r][2]}, {o_regs[r][3]}}};")
        else:
            lines.append(f"    st.global.v2.f32 [%rd14], {{{o_regs[r][0]}, {o_regs[r][1]}}};")
        lines += [
            f"    @!%p4 bra L_{name}_STSKIP_{r};",
            "    mul.wide.u32 %rd15, %r34, 4;",
            "    add.u64 %rd16, %rd4, %rd15;",
            f"    st.global.f32 [%rd16], {m_regs[r]};",
            "    add.u64 %rd17, %rd5, %rd15;",
            f"    st.global.f32 [%rd17], {z_regs[r]};",
            f"L_{name}_STSKIP_{r}:",
        ]
    lines += [
        "    ret;",
        "}",
        "",
    ]
    return "\n".join(lines)


def emit_private_tail_kernel(D: int) -> str:
    """Emit rgpu_private_tail_attn_f16_d{D}.
    Grid: (H_kv, B, 1), Block: 128 threads (4 warps).
    Handles R <= 4 GQA query heads per KV head; reads private K_tail/V_tail ONCE across R heads!
    Writes directly to partition `n_prefix_parts` of part_o, part_m, part_z.
    """
    assert D in (64, 128)
    W = D // 32
    name = f"rgpu_private_tail_attn_f16_d{D}"
    row_bytes = D * 2
    sm_o_bytes = 4 * 4 * D * 4  # 4 warps * max 4 heads * D * 4B = 8192 B (D=128) / 4096 B (D=64)

    q_regs = [[f"%fq_{r}_{j}" for j in range(W)] for r in range(4)]
    o_regs = [[f"%fo_{r}_{j}" for j in range(W)] for r in range(4)]
    m_regs = [f"%fm_{r}" for r in range(4)]
    z_regs = [f"%fz_{r}" for r in range(4)]
    decl_f = [r for sub in q_regs for r in sub] + [r for sub in o_regs for r in sub] + m_regs + z_regs

    lines = [
        f".visible .entry {name}(",
        "    .param .u64 pQ, .param .u64 pKt, .param .u64 pVt, .param .u64 pTlens,",
        "    .param .u64 pPo, .param .u64 pPm, .param .u64 pPz,",
        "    .param .u32 pB, .param .u32 pHq, .param .u32 pHkv, .param .u32 pR,",
        "    .param .u32 pTcap, .param .u32 pPartIdx, .param .f32 pScale",
        ")",
        "{",
        f"    .shared .align 16 .b8 smO[{sm_o_bytes}];",
        "    .shared .align 4 .b8 smM[64];",
        "    .shared .align 4 .b8 smZ[64];",
        "    .reg .pred %p<12>;",
        "    .reg .u32 %r<32>;",
        "    .reg .u64 %rd<18>;",
        "    .reg .b16 %h<10>;",
        "    .reg .f32 %f<20>;",
        "    .reg .f32 " + ", ".join(decl_f) + ";",
        "",
        "    ld.param.u64 %rd0, [pQ];",
        "    ld.param.u64 %rd1, [pKt];",
        "    ld.param.u64 %rd2, [pVt];",
        "    ld.param.u64 %rd3, [pTlens];",
        "    ld.param.u64 %rd4, [pPo];",
        "    ld.param.u64 %rd5, [pPm];",
        "    ld.param.u64 %rd6, [pPz];",
        "    ld.param.u32 %r0, [pB];",
        "    ld.param.u32 %r1, [pHq];",
        "    ld.param.u32 %r2, [pHkv];",
        "    ld.param.u32 %r3, [pR];",
        "    ld.param.u32 %r4, [pTcap];",
        "    ld.param.u32 %r5, [pPartIdx];",
        "    ld.param.f32 %f0, [pScale];",
        "",
        "    mov.u32 %r6, %tid.x;       // 0..127",
        "    shr.u32 %r7, %r6, 5;       // warp_id 0..3",
        "    and.b32 %r8, %r6, 31;      // lane 0..31",
        "    mov.u32 %r9, %ctaid.x;     // kv_h",
        "    mov.u32 %r10, %ctaid.y;    // agent_a",
        "",
        "    // Load tlen = tail_lens[agent_a]",
        "    mul.wide.u32 %rd7, %r10, 4;",
        "    add.u64 %rd7, %rd3, %rd7;",
        "    ld.global.u32 %r11, [%rd7]; // tlen",
        "    min.u32 %r11, %r11, %r4;    // clamp to tail_cap",
        "",
        "    mul.lo.u32 %r12, %r9, %r3;  // base_q_head = kv_h * R",
        "    mul.lo.u32 %r13, %r5, %r0;",
        "    add.u32 %r13, %r13, %r10;",
        "    mul.lo.u32 %r13, %r13, %r1;",
        "    add.u32 %r13, %r13, %r12;   // part_row_base = ((part*B + a)*Hq + kv_h*R)",
        "",
        "    // Early exit when tlen == 0",
        "    setp.eq.u32 %p0, %r11, 0;",
        f"    @!%p0 bra L_{name}_NONEMPTY;",
        "    setp.eq.u32 %p1, %r6, 0;",
        f"    @!%p1 bra L_{name}_RET0;",
        "    mov.u32 %r14, 0;",
        f"L_{name}_ZLOOP:",
        "    setp.ge.u32 %p2, %r14, %r3;",
        f"    @%p2 bra L_{name}_RET0;",
        "    add.u32 %r15, %r13, %r14;",
        "    mul.wide.u32 %rd8, %r15, 4;",
        "    add.u64 %rd9, %rd5, %rd8;",
        f"    mov.f32 %f1, {NEG_INF_HEX};",
        "    st.global.f32 [%rd9], %f1;",
        "    add.u64 %rd9, %rd6, %rd8;",
        "    mov.f32 %f2, 0f00000000;",
        "    st.global.f32 [%rd9], %f2;",
        "    add.u32 %r14, %r14, 1;",
        f"    bra L_{name}_ZLOOP;",
        f"L_{name}_RET0:",
        "    ret;",
        "",
        f"L_{name}_NONEMPTY:",
        "    // Load up to 4 GQA query heads for (agent_a, kv_h)",
        "    mad.lo.u32 %r14, %r10, %r1, %r12; // a*Hq + kv_h*R",
    ]
    for r in range(4):
        lines += [
            f"    setp.lt.u32 %p{4+r}, {r}, %r3;",
            f"    mov.f32 {m_regs[r]}, {NEG_INF_HEX};",
            f"    mov.f32 {z_regs[r]}, 0f00000000;",
        ]
        for j in range(W):
            lines.append(f"    mov.f32 {q_regs[r][j]}, 0f00000000;")
            lines.append(f"    mov.f32 {o_regs[r][j]}, 0f00000000;")
        lines += [
            f"    @!%p{4+r} bra L_{name}_QSKIP_{r};",
            f"    add.u32 %r15, %r14, {r};",
            f"    mul.lo.u32 %r16, %r15, {D};",
            f"    mad.lo.u32 %r16, %r8, {W}, %r16;",
            "    mul.wide.u32 %rd8, %r16, 4;",
            "    add.u64 %rd8, %rd0, %rd8;",
        ]
        if W == 4:
            lines.append(f"    ld.global.v4.f32 {{{q_regs[r][0]}, {q_regs[r][1]}, {q_regs[r][2]}, {q_regs[r][3]}}}, [%rd8];")
        else:
            lines.append(f"    ld.global.v2.f32 {{{q_regs[r][0]}, {q_regs[r][1]}}}, [%rd8];")
        for j in range(W):
            lines.append(f"    mul.rn.f32 {q_regs[r][j]}, {q_regs[r][j]}, %f0;")
        lines.append(f"L_{name}_QSKIP_{r}:")

    lines += [
        "",
        "    // Base pointer for agent_a, kv_h in K_tail[B, H_kv, T_cap, D]",
        "    mad.lo.u32 %r17, %r10, %r2, %r9;    // a * H_kv + kv_h",
        "    mul.wide.u32 %rd9, %r17, %r4;       // (a * H_kv + kv_h) * T_cap",
        f"    mul.lo.u64 %rd9, %rd9, {row_bytes};",
        "    add.u64 %rd10, %rd1, %rd9;          // Kt_base",
        "    add.u64 %rd11, %rd2, %rd9;          // Vt_base",
        f"    mul.wide.u32 %rd12, %r8, {W*2};     // lane byte offset in FP16 row",
        "    add.u64 %rd10, %rd10, %rd12;",
        "    add.u64 %rd11, %rd11, %rd12;",
        "",
        "    mov.u32 %r18, %r7;                  // t = warp_id",
        f"L_{name}_TLOOP:",
        "    setp.ge.u32 %p1, %r18, %r11;",
        f"    @%p1 bra L_{name}_TDONE;",
        f"    mul.wide.u32 %rd13, %r18, {row_bytes};",
        "    add.u64 %rd14, %rd10, %rd13;",
        "    add.u64 %rd15, %rd11, %rd13;",
    ]
    if W == 4:
        lines += [
            "    ld.global.v2.u32 {%r19, %r20}, [%rd14];",
            "    mov.b32 {%h0, %h1}, %r19; cvt.f32.f16 %f1, %h0; cvt.f32.f16 %f2, %h1;",
            "    mov.b32 {%h2, %h3}, %r20; cvt.f32.f16 %f3, %h2; cvt.f32.f16 %f4, %h3;",
            "    ld.global.v2.u32 {%r21, %r22}, [%rd15];",
            "    mov.b32 {%h4, %h5}, %r21; cvt.f32.f16 %f5, %h4; cvt.f32.f16 %f6, %h5;",
            "    mov.b32 {%h6, %h7}, %r22; cvt.f32.f16 %f7, %h6; cvt.f32.f16 %f8, %h7;",
        ]
    else:
        lines += [
            "    ld.global.u32 %r19, [%rd14];",
            "    mov.b32 {%h0, %h1}, %r19; cvt.f32.f16 %f1, %h0; cvt.f32.f16 %f2, %h1;",
            "    ld.global.u32 %r21, [%rd15];",
            "    mov.b32 {%h4, %h5}, %r21; cvt.f32.f16 %f5, %h4; cvt.f32.f16 %f6, %h5;",
        ]
    for r in range(4):
        lines.append(f"    @!%p{4+r} bra L_{name}_HSKIP_{r};")
        if W == 4:
            lines += [
                f"    mul.rn.f32 %f9, {q_regs[r][0]}, %f1;",
                f"    fma.rn.f32 %f9, {q_regs[r][1]}, %f2, %f9;",
                f"    fma.rn.f32 %f9, {q_regs[r][2]}, %f3, %f9;",
                f"    fma.rn.f32 %f9, {q_regs[r][3]}, %f4, %f9;",
            ]
        else:
            lines += [
                f"    mul.rn.f32 %f9, {q_regs[r][0]}, %f1;",
                f"    fma.rn.f32 %f9, {q_regs[r][1]}, %f2, %f9;",
            ]
        lines += [
            _warp_sum_f32("%f9", "%f10", "%r19", "%r20"),
            f"    max.f32 %f11, {m_regs[r]}, %f9;",
            f"    sub.rn.f32 %f12, {m_regs[r]}, %f11;",
            f"    mul.rn.f32 %f12, %f12, {LOG2E_HEX};",
            "    ex2.approx.f32 %f13, %f12;",
            f"    setp.eq.f32 %p2, {z_regs[r]}, 0f00000000;",
            "    selp.f32 %f13, 0f00000000, %f13, %p2;",
            "    sub.rn.f32 %f14, %f9, %f11;",
            f"    mul.rn.f32 %f14, %f14, {LOG2E_HEX};",
            "    ex2.approx.f32 %f15, %f14;",
            f"    fma.rn.f32 {z_regs[r]}, {z_regs[r]}, %f13, %f15;",
            f"    mov.f32 {m_regs[r]}, %f11;",
        ]
        for j in range(W):
            lines += [
                f"    mul.rn.f32 {o_regs[r][j]}, {o_regs[r][j]}, %f13;",
                f"    fma.rn.f32 {o_regs[r][j]}, %f15, %f{5+j}, {o_regs[r][j]};",
            ]
        lines.append(f"L_{name}_HSKIP_{r}:")

    lines += [
        "    add.u32 %r18, %r18, 4;",
        f"    bra L_{name}_TLOOP;",
        f"L_{name}_TDONE:",
        "",
        "    // Store each warp's (o, m, z) to smem and merge 4 warps in warp 0",
        "    mov.u32 %r23, smO;",
        "    mov.u32 %r24, smM;",
        "    mov.u32 %r25, smZ;",
        "    setp.eq.u32 %p3, %r8, 0;",
    ]
    for r in range(4):
        lines += [
            f"    @!%p{4+r} bra L_{name}_SMST_{r};",
            f"    shl.b32 %r26, %r7, 2; add.u32 %r26, %r26, {r}; // slot = warp*4 + r",
            f"    mul.lo.u32 %r27, %r26, {D};",
            f"    mad.lo.u32 %r27, %r8, {W}, %r27;",
            "    shl.b32 %r27, %r27, 2; add.u32 %r27, %r23, %r27;",
        ]
        if W == 4:
            lines.append(f"    st.shared.v4.f32 [%r27], {{{o_regs[r][0]}, {o_regs[r][1]}, {o_regs[r][2]}, {o_regs[r][3]}}};")
        else:
            lines.append(f"    st.shared.v2.f32 [%r27], {{{o_regs[r][0]}, {o_regs[r][1]}}};")
        lines += [
            f"    @!%p3 bra L_{name}_SMST_{r};",
            "    shl.b32 %r28, %r26, 2;",
            "    add.u32 %r29, %r24, %r28; st.shared.f32 [%r29], " + m_regs[r] + ";",
            "    add.u32 %r29, %r25, %r28; st.shared.f32 [%r29], " + z_regs[r] + ";",
            f"L_{name}_SMST_{r}:",
        ]

    lines += [
        "    bar.sync 0;",
        "    // Warp 0 merges all 4 warps for each sub_h = 0..R-1 and writes to part_o/m/z",
        "    setp.ne.u32 %p1, %r7, 0;",
        f"    @%p1 bra L_{name}_DONE;",
        "    mov.u32 %r14, 0; // sub_h",
        f"L_{name}_MLOOP:",
        "    setp.ge.u32 %p2, %r14, %r3;",
        f"    @%p2 bra L_{name}_DONE;",
        f"    mov.f32 %f1, {NEG_INF_HEX}; // top_m",
        "    mov.u32 %r15, 0; // w = 0..3",
        f"L_{name}_M1:",
        "    setp.ge.u32 %p8, %r15, 4;",
        f"    @%p8 bra L_{name}_M1D;",
        "    shl.b32 %r16, %r15, 2; add.u32 %r16, %r16, %r14; shl.b32 %r16, %r16, 2;",
        "    add.u32 %r17, %r25, %r16; ld.shared.f32 %f2, [%r17]; // z_w",
        "    setp.gt.f32 %p9, %f2, 0f00000000;",
        f"    @!%p9 bra L_{name}_M1N;",
        "    add.u32 %r17, %r24, %r16; ld.shared.f32 %f3, [%r17]; // m_w",
        "    max.f32 %f1, %f1, %f3;",
        f"L_{name}_M1N:",
        "    add.u32 %r15, %r15, 1;",
        f"    bra L_{name}_M1;",
        f"L_{name}_M1D:",
        "    mov.f32 %f4, 0f00000000; // sum_z",
        "    mov.f32 %f5, 0f00000000; mov.f32 %f6, 0f00000000; mov.f32 %f7, 0f00000000; mov.f32 %f8, 0f00000000;",
        "    mov.u32 %r15, 0;",
        f"L_{name}_M2:",
        "    setp.ge.u32 %p8, %r15, 4;",
        f"    @%p8 bra L_{name}_M2D;",
        "    shl.b32 %r16, %r15, 2; add.u32 %r16, %r16, %r14;",
        "    shl.b32 %r17, %r16, 2;",
        "    add.u32 %r18, %r25, %r17; ld.shared.f32 %f2, [%r18]; // z_w",
        "    setp.gt.f32 %p9, %f2, 0f00000000;",
        f"    @!%p9 bra L_{name}_M2N;",
        "    add.u32 %r18, %r24, %r17; ld.shared.f32 %f3, [%r18]; // m_w",
        "    sub.rn.f32 %f9, %f3, %f1;",
        f"    mul.rn.f32 %f9, %f9, {LOG2E_HEX};",
        "    ex2.approx.f32 %f10, %f9; // f_scale",
        "    fma.rn.f32 %f4, %f10, %f2, %f4;",
        f"    mul.lo.u32 %r19, %r16, {D};",
        f"    mad.lo.u32 %r19, %r8, {W}, %r19;",
        "    shl.b32 %r19, %r19, 2; add.u32 %r19, %r23, %r19;",
    ]
    if W == 4:
        lines += [
            "    ld.shared.v4.f32 {%f11, %f12, %f13, %f14}, [%r19];",
            "    fma.rn.f32 %f5, %f10, %f11, %f5;",
            "    fma.rn.f32 %f6, %f10, %f12, %f6;",
            "    fma.rn.f32 %f7, %f10, %f13, %f7;",
            "    fma.rn.f32 %f8, %f10, %f14, %f8;",
        ]
    else:
        lines += [
            "    ld.shared.v2.f32 {%f11, %f12}, [%r19];",
            "    fma.rn.f32 %f5, %f10, %f11, %f5;",
            "    fma.rn.f32 %f6, %f10, %f12, %f6;",
        ]
    lines += [
        f"L_{name}_M2N:",
        "    add.u32 %r15, %r15, 1;",
        f"    bra L_{name}_M2;",
        f"L_{name}_M2D:",
        "    add.u32 %r20, %r13, %r14; // flat_row",
        f"    mul.wide.u32 %rd14, %r20, {D};",
        f"    mad.wide.u32 %rd14, %r8, {W}, %rd14;",
        "    shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd4, %rd14;",
    ]
    if W == 4:
        lines.append("    st.global.v4.f32 [%rd14], {%f5, %f6, %f7, %f8};")
    else:
        lines.append("    st.global.v2.f32 [%rd14], {%f5, %f6};")
    lines += [
        f"    @!%p3 bra L_{name}_MNEXT;",
        "    mul.wide.u32 %rd15, %r20, 4;",
        "    add.u64 %rd16, %rd5, %rd15; st.global.f32 [%rd16], %f1;",
        "    add.u64 %rd17, %rd6, %rd15; st.global.f32 [%rd17], %f4;",
        f"L_{name}_MNEXT:",
        "    add.u32 %r14, %r14, 1;",
        f"    bra L_{name}_MLOOP;",
        f"L_{name}_DONE:",
        "    ret;",
        "}",
        "",
    ]
    return "\n".join(lines)


def emit_naive_per_agent_kernel(D: int) -> str:
    """Emit rgpu_naive_per_agent_attn_f16_d{D}.
    Matched controlled baseline: identical v4.u32 FP16 coalesced tile load + smK/smV + warp-shuffle +
    split-K online softmax + GQA R-head sharing, EXCEPT each CTA serves ONE agent (B_tile=1) reading
    from independent per-agent KV[B, H_kv, S_cap, D].
    Grid: (n_chunks, H_kv, B), Block: 128 threads (4 warps; warp w handles sub_h = w if w < R).
    """
    assert D in (64, 128)
    W = D // 32
    TK = 2048 // (D * 2)  # 8 tokens/tile for D=128 (128 threads * 16B = 2048B = 8*256B!); 16 tokens for D=64
    name = f"rgpu_naive_per_agent_attn_f16_d{D}"
    row_shift = 4 if D == 128 else 3
    col_mask = (1 << row_shift) - 1
    row_bytes = D * 2
    lane_smem_stride = W * 2

    lines = [
        f".visible .entry {name}(",
        "    .param .u64 pQ, .param .u64 pK, .param .u64 pV, .param .u64 pSlens,",
        "    .param .u64 pPo, .param .u64 pPm, .param .u64 pPz,",
        "    .param .u32 pB, .param .u32 pHq, .param .u32 pHkv, .param .u32 pR,",
        "    .param .u32 pScap, .param .u32 pChunk, .param .f32 pScale",
        ")",
        "{",
        "    .shared .align 16 .b8 smK[2048];",
        "    .shared .align 16 .b8 smV[2048];",
        "    .reg .pred %p<10>;",
        "    .reg .u32 %r<44>;",
        "    .reg .u64 %rd<20>;",
        "    .reg .b16 %h<10>;",
        "    .reg .f32 %f<28>;",
        "",
        "    ld.param.u64 %rd0, [pQ];",
        "    ld.param.u64 %rd1, [pK];",
        "    ld.param.u64 %rd2, [pV];",
        "    ld.param.u64 %rd3, [pSlens];",
        "    ld.param.u64 %rd4, [pPo];",
        "    ld.param.u64 %rd5, [pPm];",
        "    ld.param.u64 %rd6, [pPz];",
        "    ld.param.u32 %r0, [pB];",
        "    ld.param.u32 %r1, [pHq];",
        "    ld.param.u32 %r2, [pHkv];",
        "    ld.param.u32 %r3, [pR];",
        "    ld.param.u32 %r4, [pScap];",
        "    ld.param.u32 %r5, [pChunk];",
        "    ld.param.f32 %f0, [pScale];",
        "",
        "    mov.u32 %r6, %tid.x;       // 0..127",
        "    shr.u32 %r7, %r6, 5;       // warp_id 0..3 == sub_h",
        "    and.b32 %r8, %r6, 31;      // lane 0..31",
        "    mov.u32 %r9, %ctaid.x;     // part_idx",
        "    mov.u32 %r10, %ctaid.y;    // kv_h",
        "    mov.u32 %r11, %ctaid.z;    // agent_a",
        "",
        "    // Load seq_len for agent_a",
        "    mul.wide.u32 %rd7, %r11, 4; add.u64 %rd7, %rd3, %rd7;",
        "    ld.global.u32 %r12, [%rd7];",
        "    min.u32 %r12, %r12, %r4;",
        "    mul.lo.u32 %r13, %r9, %r5;         // t_start",
        "    add.u32 %r14, %r13, %r5;",
        "    min.u32 %r14, %r14, %r12;          // t_end",
        "",
        "    // Each warp owns 1 query head sub_h = warp_id (if warp_id < R)",
        "    setp.lt.u32 %p5, %r7, %r3;",
        f"    mov.f32 %f20, {NEG_INF_HEX}; // m",
        "    mov.f32 %f21, 0f00000000;    // z",
        "    mov.f32 %f16, 0f00000000; mov.f32 %f17, 0f00000000; mov.f32 %f18, 0f00000000; mov.f32 %f19, 0f00000000;",
        "    mov.f32 %f22, 0f00000000; mov.f32 %f23, 0f00000000; mov.f32 %f24, 0f00000000; mov.f32 %f25, 0f00000000;",
        f"    @!%p5 bra L_{name}_QSKIP;",
        "    mad.lo.u32 %r15, %r10, %r3, %r7;   // q_head",
        "    mad.lo.u32 %r16, %r11, %r1, %r15;  // q_row = a*Hq + q_head",
        f"    mul.lo.u32 %r17, %r16, {D};",
        f"    mad.lo.u32 %r17, %r8, {W}, %r17;",
        "    mul.wide.u32 %rd8, %r17, 4; add.u64 %rd8, %rd0, %rd8;",
    ]
    if W == 4:
        lines += [
            "    ld.global.v4.f32 {%f16, %f17, %f18, %f19}, [%rd8];",
            "    mul.rn.f32 %f16, %f16, %f0; mul.rn.f32 %f17, %f17, %f0;",
            "    mul.rn.f32 %f18, %f18, %f0; mul.rn.f32 %f19, %f19, %f0;",
        ]
    else:
        lines += [
            "    ld.global.v2.f32 {%f16, %f17}, [%rd8];",
            "    mul.rn.f32 %f16, %f16, %f0; mul.rn.f32 %f17, %f17, %f0;",
        ]
    lines += [
        f"L_{name}_QSKIP:",
        "    mad.lo.u32 %r18, %r11, %r2, %r10;  // a*Hkv + kv_h",
        "    mul.wide.u32 %rd9, %r18, %r4;",
        f"    mul.lo.u64 %rd9, %rd9, {row_bytes};",
        "    add.u64 %rd10, %rd1, %rd9;         // K_base",
        "    add.u64 %rd11, %rd2, %rd9;         // V_base",
        f"    shr.u32 %r19, %r6, {row_shift};",
        f"    and.b32 %r20, %r6, {col_mask};",
        "    shl.b32 %r21, %r20, 4;",
        "    shl.b32 %r22, %r6, 4;",
        "    mov.u32 %r23, smK; mov.u32 %r24, smV;",
        "    add.u32 %r25, %r23, %r22; add.u32 %r26, %r24, %r22;",
        f"    mul.lo.u32 %r27, %r8, {lane_smem_stride};",
        "",
        "    mov.u32 %r28, %r13; // t0",
        f"L_{name}_TLOOP:",
        "    setp.ge.u32 %p0, %r28, %r14;",
        f"    @%p0 bra L_{name}_TDONE;",
        "    add.u32 %r29, %r28, %r19;",
        "    setp.lt.u32 %p1, %r29, %r14;",
        "    mov.u32 %r30, 0; mov.u32 %r31, 0; mov.u32 %r32, 0; mov.u32 %r33, 0;",
        "    mov.u32 %r34, 0; mov.u32 %r35, 0; mov.u32 %r36, 0; mov.u32 %r37, 0;",
        f"    @!%p1 bra L_{name}_ZLD;",
        f"    mul.wide.u32 %rd12, %r29, {row_bytes};",
        "    cvt.u64.u32 %rd13, %r21; add.u64 %rd12, %rd12, %rd13;",
        "    add.u64 %rd14, %rd10, %rd12; ld.global.v4.u32 {%r30, %r31, %r32, %r33}, [%rd14];",
        "    add.u64 %rd15, %rd11, %rd12; ld.global.v4.u32 {%r34, %r35, %r36, %r37}, [%rd15];",
        f"L_{name}_ZLD:",
        "    st.shared.v4.u32 [%r25], {%r30, %r31, %r32, %r33};",
        "    st.shared.v4.u32 [%r26], {%r34, %r35, %r36, %r37};",
        "    bar.sync 0;",
        "    sub.u32 %r38, %r14, %r28;",
        f"    min.u32 %r38, %r38, {TK};",
        "    mov.u32 %r39, 0;",
        f"L_{name}_ILOOP:",
        "    setp.ge.u32 %p2, %r39, %r38;",
        f"    @%p2 bra L_{name}_IDONE;",
        f"    @!%p5 bra L_{name}_INEXT;",
        f"    mad.lo.u32 %r40, %r39, {row_bytes}, %r27;",
        "    add.u32 %r41, %r23, %r40; add.u32 %r42, %r24, %r40;",
    ]
    if W == 4:
        lines += [
            "    ld.shared.v2.u32 {%r30, %r31}, [%r41];",
            "    mov.b32 {%h0, %h1}, %r30; cvt.f32.f16 %f1, %h0; cvt.f32.f16 %f2, %h1;",
            "    mov.b32 {%h2, %h3}, %r31; cvt.f32.f16 %f3, %h2; cvt.f32.f16 %f4, %h3;",
            "    ld.shared.v2.u32 {%r32, %r33}, [%r42];",
            "    mov.b32 {%h4, %h5}, %r32; cvt.f32.f16 %f5, %h4; cvt.f32.f16 %f6, %h5;",
            "    mov.b32 {%h6, %h7}, %r33; cvt.f32.f16 %f7, %h6; cvt.f32.f16 %f8, %h7;",
            "    mul.rn.f32 %f9, %f16, %f1; fma.rn.f32 %f9, %f17, %f2, %f9;",
            "    fma.rn.f32 %f9, %f18, %f3, %f9; fma.rn.f32 %f9, %f19, %f4, %f9;",
        ]
    else:
        lines += [
            "    ld.shared.u32 %r30, [%r41];",
            "    mov.b32 {%h0, %h1}, %r30; cvt.f32.f16 %f1, %h0; cvt.f32.f16 %f2, %h1;",
            "    ld.shared.u32 %r32, [%r42];",
            "    mov.b32 {%h4, %h5}, %r32; cvt.f32.f16 %f5, %h4; cvt.f32.f16 %f6, %h5;",
            "    mul.rn.f32 %f9, %f16, %f1; fma.rn.f32 %f9, %f17, %f2, %f9;",
        ]
    lines += [
        _warp_sum_f32("%f9", "%f10", "%r30", "%r31"),
        "    max.f32 %f11, %f20, %f9;",
        "    sub.rn.f32 %f12, %f20, %f11;",
        f"    mul.rn.f32 %f12, %f12, {LOG2E_HEX};",
        "    ex2.approx.f32 %f13, %f12;",
        "    setp.eq.f32 %p3, %f21, 0f00000000;",
        "    selp.f32 %f13, 0f00000000, %f13, %p3;",
        "    sub.rn.f32 %f14, %f9, %f11;",
        f"    mul.rn.f32 %f14, %f14, {LOG2E_HEX};",
        "    ex2.approx.f32 %f15, %f14;",
        "    fma.rn.f32 %f21, %f21, %f13, %f15;",
        "    mov.f32 %f20, %f11;",
    ]
    for j in range(W):
        lines += [
            f"    mul.rn.f32 %f{22+j}, %f{22+j}, %f13;",
            f"    fma.rn.f32 %f{22+j}, %f15, %f{5+j}, %f{22+j};",
        ]
    lines += [
        f"L_{name}_INEXT:",
        "    add.u32 %r39, %r39, 1;",
        f"    bra L_{name}_ILOOP;",
        f"L_{name}_IDONE:",
        "    bar.sync 0;",
        f"    add.u32 %r28, %r28, {TK};",
        f"    bra L_{name}_TLOOP;",
        f"L_{name}_TDONE:",
        f"    @!%p5 bra L_{name}_RET;",
        "    mul.lo.u32 %r40, %r9, %r0; add.u32 %r40, %r40, %r11;",
        "    mul.lo.u32 %r40, %r40, %r1;",
        "    mad.lo.u32 %r41, %r10, %r3, %r7;",
        "    add.u32 %r40, %r40, %r41; // flat_row",
        f"    mul.wide.u32 %rd16, %r40, {D};",
        f"    mad.wide.u32 %rd16, %r8, {W}, %rd16;",
        "    shl.b64 %rd16, %rd16, 2; add.u64 %rd16, %rd4, %rd16;",
    ]
    if W == 4:
        lines.append("    st.global.v4.f32 [%rd16], {%f22, %f23, %f24, %f25};")
    else:
        lines.append("    st.global.v2.f32 [%rd16], {%f22, %f23};")
    lines += [
        "    setp.eq.u32 %p4, %r8, 0;",
        f"    @!%p4 bra L_{name}_RET;",
        "    mul.wide.u32 %rd17, %r40, 4;",
        "    add.u64 %rd18, %rd5, %rd17; st.global.f32 [%rd18], %f20;",
        "    add.u64 %rd19, %rd6, %rd17; st.global.f32 [%rd19], %f21;",
        f"L_{name}_RET:",
        "    ret;",
        "}",
        "",
    ]
    return "\n".join(lines)


def emit_support_kernels() -> str:
    """Emit split-K merge, KV append, multi-agent RoPE, RMSNorm, SwiGLU, Add."""
    return f"""
// 7. Exact online-softmax Split-K Merge: merges n_parts (prefix chunks + private tail) -> out[rows, D]
.visible .entry rgpu_attn_splitk_merge(
    .param .u64 pPo, .param .u64 pPm, .param .u64 pPz, .param .u64 pOut,
    .param .u32 pRows, .param .u32 pD, .param .u32 pNparts
)
{{
    .reg .pred %p<5>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd0, [pPo];
    ld.param.u64 %rd1, [pPm];
    ld.param.u64 %rd2, [pPz];
    ld.param.u64 %rd3, [pOut];
    ld.param.u32 %r0, [pRows];
    ld.param.u32 %r1, [pD];
    ld.param.u32 %r2, [pNparts];

    mov.u32 %r3, %ctaid.x; // row
    mov.u32 %r4, %tid.x;   // col d
    setp.ge.u32 %p0, %r3, %r0; @%p0 ret;
    setp.ge.u32 %p0, %r4, %r1; @%p0 ret;

    // Pass 1: find global max across all non-empty partitions (z > 0)
    mov.f32 %f0, {NEG_INF_HEX}; // top_m
    mov.u32 %r5, 0;
L_MG_P1:
    setp.ge.u32 %p1, %r5, %r2; @%p1 bra L_MG_P1D;
    mad.lo.u32 %r6, %r5, %r0, %r3;
    mul.wide.u32 %rd4, %r6, 4;
    add.u64 %rd5, %rd2, %rd4; ld.global.f32 %f1, [%rd5];
    setp.gt.f32 %p2, %f1, 0f00000000;
    @!%p2 bra L_MG_P1N;
    add.u64 %rd6, %rd1, %rd4; ld.global.f32 %f2, [%rd6];
    max.f32 %f0, %f0, %f2;
L_MG_P1N:
    add.u32 %r5, %r5, 1;
    bra L_MG_P1;
L_MG_P1D:
    // Pass 2: rescale and accumulate o and z
    mov.f32 %f3, 0f00000000; // sum_o
    mov.f32 %f4, 0f00000000; // sum_z
    mov.u32 %r5, 0;
L_MG_P2:
    setp.ge.u32 %p1, %r5, %r2; @%p1 bra L_MG_P2D;
    mad.lo.u32 %r6, %r5, %r0, %r3;
    mul.wide.u32 %rd4, %r6, 4;
    add.u64 %rd5, %rd2, %rd4; ld.global.f32 %f1, [%rd5];
    setp.gt.f32 %p2, %f1, 0f00000000;
    @!%p2 bra L_MG_P2N;
    add.u64 %rd6, %rd1, %rd4; ld.global.f32 %f2, [%rd6];
    sub.rn.f32 %f5, %f2, %f0;
    mul.rn.f32 %f5, %f5, {LOG2E_HEX};
    ex2.approx.f32 %f6, %f5;
    fma.rn.f32 %f4, %f6, %f1, %f4;
    mul.wide.u32 %rd7, %r6, %r1;
    cvt.u64.u32 %rd8, %r4; add.u64 %rd7, %rd7, %rd8;
    shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;
    ld.global.f32 %f7, [%rd7];
    fma.rn.f32 %f3, %f6, %f7, %f3;
L_MG_P2N:
    add.u32 %r5, %r5, 1;
    bra L_MG_P2;
L_MG_P2D:
    mov.f32 %f8, 0f00000000;
    setp.gt.f32 %p3, %f4, 0f00000000;
    @!%p3 bra L_MG_ST;
    div.rn.f32 %f8, %f3, %f4;
L_MG_ST:
    mul.wide.u32 %rd9, %r3, %r1;
    cvt.u64.u32 %rd10, %r4; add.u64 %rd9, %rd9, %rd10;
    shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd3, %rd9;
    st.global.f32 [%rd9], %f8;
    ret;
}}

// 8. Bounds-checked Private-Tail KV Append: FP32 K_new/V_new[B, H_kv, D] -> FP16 K_dst/V_dst[B, H_kv, T_cap, D]
.visible .entry rgpu_kv_append_f16(
    .param .u64 pKnew, .param .u64 pVnew,
    .param .u64 pKdst, .param .u64 pVdst,
    .param .u64 pPosArr,
    .param .u32 pB, .param .u32 pHkv, .param .u32 pTcap, .param .u32 pD
)
{{
    .reg .pred %p<4>;
    .reg .u32 %r<12>;
    .reg .u64 %rd<12>;
    .reg .b16 %h<4>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd0, [pKnew];
    ld.param.u64 %rd1, [pVnew];
    ld.param.u64 %rd2, [pKdst];
    ld.param.u64 %rd3, [pVdst];
    ld.param.u64 %rd4, [pPosArr];
    ld.param.u32 %r0, [pB];
    ld.param.u32 %r1, [pHkv];
    ld.param.u32 %r2, [pTcap];
    ld.param.u32 %r3, [pD];

    mov.u32 %r4, %ctaid.y; // agent_a
    mov.u32 %r5, %ctaid.x; // kv_h
    mov.u32 %r6, %tid.x;   // d
    setp.ge.u32 %p0, %r4, %r0; @%p0 ret;
    setp.ge.u32 %p0, %r5, %r1; @%p0 ret;
    setp.ge.u32 %p0, %r6, %r3; @%p0 ret;

    mul.wide.u32 %rd5, %r4, 4; add.u64 %rd5, %rd4, %rd5;
    ld.global.u32 %r7, [%rd5]; // pos_tail
    setp.ge.u32 %p1, %r7, %r2; @%p1 ret; // strict bounds guard!

    mad.lo.u32 %r8, %r4, %r1, %r5; // a * H_kv + kv_h
    mad.lo.u32 %r9, %r8, %r3, %r6; // src idx
    mul.wide.u32 %rd6, %r9, 4;
    add.u64 %rd7, %rd0, %rd6; ld.global.f32 %f0, [%rd7];
    add.u64 %rd8, %rd1, %rd6; ld.global.f32 %f1, [%rd8];
    cvt.rn.f16.f32 %h0, %f0;
    cvt.rn.f16.f32 %h1, %f1;

    mul.wide.u32 %rd9, %r8, %r2;
    cvt.u64.u32 %rd10, %r7; add.u64 %rd9, %rd9, %rd10;
    mul.wide.u32 %rd11, %r3, 2;
    mul.lo.u64 %rd9, %rd9, %rd11;
    mul.wide.u32 %rd10, %r6, 2;
    add.u64 %rd9, %rd9, %rd10;
    add.u64 %rd7, %rd2, %rd9; st.global.b16 [%rd7], %h0;
    add.u64 %rd8, %rd3, %rd9; st.global.b16 [%rd8], %h1;
    ret;
}}

// 9. Multi-Agent NeoX Half-Split RoPE (supports per-agent positions pos[a])
// Grid: (H, B, 1), Block: D/2 threads
.visible .entry rgpu_rope_neox_multi_agent(
    .param .u64 pX, .param .u64 pCos, .param .u64 pSin, .param .u64 pPosArr,
    .param .u32 pB, .param .u32 pH, .param .u32 pD, .param .u32 pMaxPos
)
{{
    .reg .pred %p<4>;
    .reg .u32 %r<12>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd0, [pX];
    ld.param.u64 %rd1, [pCos];
    ld.param.u64 %rd2, [pSin];
    ld.param.u64 %rd3, [pPosArr];
    ld.param.u32 %r0, [pB];
    ld.param.u32 %r1, [pH];
    ld.param.u32 %r2, [pD];
    ld.param.u32 %r3, [pMaxPos];

    mov.u32 %r4, %ctaid.y; // agent_a
    mov.u32 %r5, %ctaid.x; // head h
    mov.u32 %r6, %tid.x;   // pair idx i in 0..D/2-1
    shr.u32 %r7, %r2, 1;   // half = D/2
    setp.ge.u32 %p0, %r4, %r0; @%p0 ret;
    setp.ge.u32 %p0, %r5, %r1; @%p0 ret;
    setp.ge.u32 %p0, %r6, %r7; @%p0 ret;

    mul.wide.u32 %rd4, %r4, 4; add.u64 %rd4, %rd3, %rd4;
    ld.global.u32 %r8, [%rd4]; // pos
    setp.ge.u32 %p1, %r8, %r3; @%p1 ret;

    mad.lo.u32 %r9, %r8, %r7, %r6; // pos * half + i
    mul.wide.u32 %rd5, %r9, 4;
    add.u64 %rd6, %rd1, %rd5; ld.global.f32 %f0, [%rd6]; // cos
    add.u64 %rd7, %rd2, %rd5; ld.global.f32 %f1, [%rd7]; // sin

    mad.lo.u32 %r10, %r4, %r1, %r5; // a * H + h
    mad.lo.u32 %r11, %r10, %r2, %r6; // base + i
    mul.wide.u32 %rd8, %r11, 4; add.u64 %rd8, %rd0, %rd8;
    mul.wide.u32 %rd9, %r7, 4; add.u64 %rd9, %rd8, %rd9;
    ld.global.f32 %f2, [%rd8]; // x0
    ld.global.f32 %f3, [%rd9]; // x1

    // y0 = x0*cos - x1*sin; y1 = x1*cos + x0*sin
    neg.f32 %f4, %f1;
    mul.rn.f32 %f5, %f2, %f0; fma.rn.f32 %f5, %f3, %f4, %f5;
    mul.rn.f32 %f6, %f3, %f0; fma.rn.f32 %f6, %f2, %f1, %f6;
    st.global.f32 [%rd8], %f5;
    st.global.f32 [%rd9], %f6;
    ret;
}}

// 10. Warp-Reduced RMSNorm: Grid (B, 1, 1), Block 256 threads
.visible .entry rgpu_rmsnorm_f32(
    .param .u64 pX, .param .u64 pW, .param .u64 pY,
    .param .u32 pB, .param .u32 pD, .param .f32 pEps
)
{{
    .shared .align 4 .b8 smSum[32];
    .reg .pred %p<4>;
    .reg .u32 %r<12>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd0, [pX];
    ld.param.u64 %rd1, [pW];
    ld.param.u64 %rd2, [pY];
    ld.param.u32 %r0, [pB];
    ld.param.u32 %r1, [pD];
    ld.param.f32 %f0, [pEps];

    mov.u32 %r2, %ctaid.x; // row
    setp.ge.u32 %p0, %r2, %r0; @%p0 ret;
    mov.u32 %r3, %tid.x;   // 0..255
    shr.u32 %r4, %r3, 5;   // warp 0..7
    and.b32 %r5, %r3, 31;  // lane

    mul.wide.u32 %rd3, %r2, %r1; shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd0, %rd3; // X row
    add.u64 %rd5, %rd2, %rd3; // Y row

    mov.f32 %f1, 0f00000000;
    mov.u32 %r6, %r3;
L_RN_S:
    setp.ge.u32 %p1, %r6, %r1; @%p1 bra L_RN_SD;
    mul.wide.u32 %rd6, %r6, 4; add.u64 %rd6, %rd4, %rd6;
    ld.global.f32 %f2, [%rd6];
    fma.rn.f32 %f1, %f2, %f2, %f1;
    add.u32 %r6, %r6, 256;
    bra L_RN_S;
L_RN_SD:
{_warp_sum_f32("%f1", "%f3", "%r7", "%r8")}
    mov.u32 %r9, smSum;
    setp.eq.u32 %p2, %r5, 0;
    @!%p2 bra L_RN_SYNC;
    shl.b32 %r10, %r4, 2; add.u32 %r10, %r9, %r10;
    st.shared.f32 [%r10], %f1;
L_RN_SYNC:
    bar.sync 0;
    mov.f32 %f4, 0f00000000;
    mov.u32 %r6, 0;
L_RN_W:
    setp.ge.u32 %p1, %r6, 8; @%p1 bra L_RN_WD;
    shl.b32 %r10, %r6, 2; add.u32 %r10, %r9, %r10;
    ld.shared.f32 %f5, [%r10];
    add.rn.f32 %f4, %f4, %f5;
    add.u32 %r6, %r6, 1;
    bra L_RN_W;
L_RN_WD:
    cvt.rn.f32.u32 %f5, %r1;
    div.rn.f32 %f4, %f4, %f5;
    add.rn.f32 %f4, %f4, %f0;
    sqrt.rn.f32 %f4, %f4;
    mov.f32 %f6, 0f3F800000;
    div.rn.f32 %f6, %f6, %f4; // rstd

    mov.u32 %r6, %r3;
L_RN_O:
    setp.ge.u32 %p1, %r6, %r1; @%p1 bra L_RN_OD;
    mul.wide.u32 %rd6, %r6, 4;
    add.u64 %rd7, %rd4, %rd6; ld.global.f32 %f2, [%rd7];
    add.u64 %rd8, %rd1, %rd6; ld.global.f32 %f7, [%rd8];
    mul.rn.f32 %f8, %f2, %f6;
    mul.rn.f32 %f8, %f8, %f7;
    add.u64 %rd9, %rd5, %rd6; st.global.f32 [%rd9], %f8;
    add.u32 %r6, %r6, 256;
    bra L_RN_O;
L_RN_OD:
    ret;
}}

// 11. Fused SwiGLU: out[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i]
.visible .entry rgpu_swiglu_f32(
    .param .u64 pGate, .param .u64 pUp, .param .u64 pOut, .param .u32 pN
)
{{
    .reg .pred %p<2>;
    .reg .u32 %r<4>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<8>;
    ld.param.u64 %rd0, [pGate];
    ld.param.u64 %rd1, [pUp];
    ld.param.u64 %rd2, [pOut];
    ld.param.u32 %r0, [pN];
    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    setp.ge.u32 %p0, %r1, %r0; @%p0 ret;
    mul.wide.u32 %rd3, %r1, 4;
    add.u64 %rd4, %rd0, %rd3; ld.global.f32 %f0, [%rd4];
    add.u64 %rd5, %rd1, %rd3; ld.global.f32 %f1, [%rd5];
    neg.f32 %f2, %f0;
    mul.rn.f32 %f2, %f2, {LOG2E_HEX};
    ex2.approx.f32 %f3, %f2;
    add.rn.f32 %f3, %f3, 0f3F800000;
    div.rn.f32 %f4, %f0, %f3;
    mul.rn.f32 %f5, %f4, %f1;
    add.u64 %rd6, %rd2, %rd3; st.global.f32 [%rd6], %f5;
    ret;
}}

// 12. Residual Add In-Place: y[i] += x[i]
.visible .entry rgpu_add_inplace_f32(
    .param .u64 pY, .param .u64 pX, .param .u32 pN
)
{{
    .reg .pred %p<2>;
    .reg .u32 %r<4>;
    .reg .u64 %rd<6>;
    .reg .f32 %f<4>;
    ld.param.u64 %rd0, [pY];
    ld.param.u64 %rd1, [pX];
    ld.param.u32 %r0, [pN];
    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    setp.ge.u32 %p0, %r1, %r0; @%p0 ret;
    mul.wide.u32 %rd2, %r1, 4;
    add.u64 %rd3, %rd0, %rd2; ld.global.f32 %f0, [%rd3];
    add.u64 %rd4, %rd1, %rd2; ld.global.f32 %f1, [%rd4];
    add.rn.f32 %f2, %f0, %f1;
    st.global.f32 [%rd3], %f2;
    ret;
}}
"""


def emit_batched_f16w_gemm(B_FIXED: int) -> str:
    """Emit rgpu_gemm_f16w_b{B_FIXED}: Y[B, N] = X[B, K] @ W_f16[N, K]^T.
    Reads each FP16 weight row W[n, :] ONCE across all B_FIXED agents (matching blood.cpp matmul_dec!).
    Grid: (ceil(N/4), 1, 1), Block: 128 threads (4 warps = 4 output cols/CTA).
    K must be a multiple of 4 (true for all Llama/SmolLM/Qwen dims!).
    """
    name = f"rgpu_gemm_f16w_b{B_FIXED}"
    accs = [f"%fa_{b}" for b in range(B_FIXED)]
    lines = [
        f".visible .entry {name}(",
        "    .param .u64 pX, .param .u64 pW, .param .u64 pY,",
        "    .param .u32 pN, .param .u32 pK",
        ")",
        "{",
        "    .reg .pred %p<4>;",
        "    .reg .u32 %r<16>;",
        "    .reg .u64 %rd<12>;",
        "    .reg .b16 %h<6>;",
        "    .reg .f32 %f<12>;",
        "    .reg .f32 " + ", ".join(accs) + ";",
        "",
        "    ld.param.u64 %rd0, [pX];",
        "    ld.param.u64 %rd1, [pW];",
        "    ld.param.u64 %rd2, [pY];",
        "    ld.param.u32 %r0, [pN];",
        "    ld.param.u32 %r1, [pK];",
        "",
        "    mov.u32 %r2, %tid.x;",
        "    shr.u32 %r3, %r2, 5;       // warp 0..3",
        "    and.b32 %r4, %r2, 31;      // lane 0..31",
        "    mov.u32 %r5, %ctaid.x;",
        "    shl.b32 %r6, %r5, 2; add.u32 %r6, %r6, %r3; // out col n",
        "    setp.ge.u32 %p0, %r6, %r0; @%p0 ret;",
        "",
        "    mul.wide.u32 %rd3, %r6, %r1; shl.b64 %rd3, %rd3, 1; add.u64 %rd3, %rd1, %rd3; // W[n, 0]",
        "    mul.wide.u32 %rd4, %r1, 4; // X row stride bytes",
    ]
    for b in range(B_FIXED):
        lines.append(f"    mov.f32 {accs[b]}, 0f00000000;")
    lines += [
        "    shl.b32 %r7, %r4, 2; // k = lane * 4",
        f"L_{name}_KLOOP:",
        "    setp.ge.u32 %p1, %r7, %r1;",
        f"    @%p1 bra L_{name}_KDONE;",
        "    mul.wide.u32 %rd5, %r7, 2; add.u64 %rd6, %rd3, %rd5;",
        "    ld.global.v2.u32 {%r8, %r9}, [%rd6];",
        "    mov.b32 {%h0, %h1}, %r8; cvt.f32.f16 %f0, %h0; cvt.f32.f16 %f1, %h1;",
        "    mov.b32 {%h2, %h3}, %r9; cvt.f32.f16 %f2, %h2; cvt.f32.f16 %f3, %h3;",
        "    mul.wide.u32 %rd7, %r7, 4; add.u64 %rd8, %rd0, %rd7; // &X[0, k]",
    ]
    for b in range(B_FIXED):
        lines += [
            "    ld.global.v4.f32 {%f4, %f5, %f6, %f7}, [%rd8];",
            f"    fma.rn.f32 {accs[b]}, %f4, %f0, {accs[b]};",
            f"    fma.rn.f32 {accs[b]}, %f5, %f1, {accs[b]};",
            f"    fma.rn.f32 {accs[b]}, %f6, %f2, {accs[b]};",
            f"    fma.rn.f32 {accs[b]}, %f7, %f3, {accs[b]};",
        ]
        if b + 1 < B_FIXED:
            lines.append("    add.u64 %rd8, %rd8, %rd4;")
    lines += [
        "    add.u32 %r7, %r7, 128;",
        f"    bra L_{name}_KLOOP;",
        f"L_{name}_KDONE:",
        "    setp.eq.u32 %p2, %r4, 0;",
        "    mul.wide.u32 %rd9, %r0, 4; // Y row stride bytes",
        "    mul.wide.u32 %rd10, %r6, 4; add.u64 %rd10, %rd2, %rd10; // &Y[0, n]",
    ]
    for b in range(B_FIXED):
        lines += [
            _warp_sum_f32(accs[b], "%f8", "%r10", "%r11"),
            f"    @%p2 st.global.f32 [%rd10], {accs[b]};",
        ]
        if b + 1 < B_FIXED:
            lines.append("    add.u64 %rd10, %rd10, %rd9;")
    lines += [
        "    ret;",
        "}",
        "",
    ]
    return "\n".join(lines)


def emit_batched_q4_0_gemm(B_FIXED: int) -> str:
    """Emit rgpu_gemm_q4_0_b{B_FIXED}: Y[B, N] = X[B, K] @ dequant(W_q4)[N, K]^T.
    GGML Q4_0 layout: each 32-weight block is 18 bytes: [fp16 scale (2B), 16 packed bytes].
      byte j (0..15): low nibble -> elem j (q - 8), high nibble -> elem j + 16 (q - 8).
    Reads each Q4_0 weight row ONCE across all B_FIXED agents!
    Grid: (ceil(N/4), 1, 1), Block: 128 threads (4 warps = 4 output cols/CTA).
    """
    name = f"rgpu_gemm_q4_0_b{B_FIXED}"
    accs = [f"%fa_{b}" for b in range(B_FIXED)]
    lines = [
        f".visible .entry {name}(",
        "    .param .u64 pX, .param .u64 pWq4, .param .u64 pY,",
        "    .param .u32 pN, .param .u32 pK",
        ")",
        "{",
        "    .reg .pred %p<5>;",
        "    .reg .u32 %r<20>;",
        "    .reg .s32 %rs<4>;",
        "    .reg .u64 %rd<12>;",
        "    .reg .b16 %h<4>;",
        "    .reg .f32 %f<10>;",
        "    .reg .f32 " + ", ".join(accs) + ";",
        "",
        "    ld.param.u64 %rd0, [pX];",
        "    ld.param.u64 %rd1, [pWq4];",
        "    ld.param.u64 %rd2, [pY];",
        "    ld.param.u32 %r0, [pN];",
        "    ld.param.u32 %r1, [pK];",
        "",
        "    mov.u32 %r2, %tid.x;",
        "    shr.u32 %r3, %r2, 5;       // warp 0..3",
        "    and.b32 %r4, %r2, 31;      // lane 0..31",
        "    mov.u32 %r5, %ctaid.x;",
        "    shl.b32 %r6, %r5, 2; add.u32 %r6, %r6, %r3; // out col n",
        "    setp.ge.u32 %p0, %r6, %r0; @%p0 ret;",
        "",
        "    shr.u32 %r7, %r1, 5;       // n_blocks = K / 32",
        "    mul.lo.u32 %r8, %r7, 18;   // row_bytes = n_blocks * 18",
        "    mul.wide.u32 %rd3, %r6, %r8; add.u64 %rd3, %rd1, %rd3; // W_q4[n, 0]",
        "    mul.wide.u32 %rd4, %r1, 4; // X row stride bytes",
        "    and.b32 %r9, %r4, 15;      // byte_idx = lane & 15",
        "    add.u32 %r9, %r9, 2;       // +2 past fp16 scale",
        "    setp.ge.u32 %p3, %r4, 16;  // high nibble flag",
    ]
    for b in range(B_FIXED):
        lines.append(f"    mov.f32 {accs[b]}, 0f00000000;")
    lines += [
        "    mov.u32 %r10, 0; // blk = 0..n_blocks-1",
        f"L_{name}_BLOOP:",
        "    setp.ge.u32 %p1, %r10, %r7;",
        f"    @%p1 bra L_{name}_BDONE;",
        "    mul.wide.u32 %rd5, %r10, 18; add.u64 %rd6, %rd3, %rd5;",
        "    ld.global.b16 %h0, [%rd6];",
        "    cvt.f32.f16 %f0, %h0; // scale d",
        "    cvt.u64.u32 %rd7, %r9; add.u64 %rd7, %rd6, %rd7;",
        "    ld.global.u8 %r11, [%rd7];",
        "    shr.u32 %r12, %r11, 4;",
        "    and.b32 %r13, %r11, 15;",
        "    selp.u32 %r14, %r12, %r13, %p3;",
        "    sub.s32 %rs0, %r14, 8;",
        "    cvt.rn.f32.s32 %f1, %rs0;",
        "    mul.rn.f32 %f1, %f1, %f0; // dequant weight w",
        "    shl.b32 %r15, %r10, 5; add.u32 %r15, %r15, %r4; // k = blk*32 + lane",
        "    mul.wide.u32 %rd8, %r15, 4; add.u64 %rd8, %rd0, %rd8;",
    ]
    for b in range(B_FIXED):
        lines += [
            "    ld.global.f32 %f2, [%rd8];",
            f"    fma.rn.f32 {accs[b]}, %f2, %f1, {accs[b]};",
        ]
        if b + 1 < B_FIXED:
            lines.append("    add.u64 %rd8, %rd8, %rd4;")
    lines += [
        "    add.u32 %r10, %r10, 1;",
        f"    bra L_{name}_BLOOP;",
        f"L_{name}_BDONE:",
        "    setp.eq.u32 %p2, %r4, 0;",
        "    mul.wide.u32 %rd9, %r0, 4;",
        "    mul.wide.u32 %rd10, %r6, 4; add.u64 %rd10, %rd2, %rd10;",
    ]
    for b in range(B_FIXED):
        lines += [
            _warp_sum_f32(accs[b], "%f3", "%r16", "%r17"),
            f"    @%p2 st.global.f32 [%rd10], {accs[b]};",
        ]
        if b + 1 < B_FIXED:
            lines.append("    add.u64 %rd10, %rd10, %rd9;")
    lines += [
        "    ret;",
        "}",
        "",
    ]
    return "\n".join(lines)


def emit_shared_prefix_tc_kernel(D: int) -> str:
    """Emit Turing sm_75 Tensor-Core Shared-Prefix Attention: rgpu_shared_prefix_tc_f16_d{D}_m64.

    Uses native PTX 7.5 `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32` Tensor Cores!
    - 128 threads (4 warps) per CTA -> covers up to M_CTA = 64 query rows (16 agents x 4 GQA heads)
      reading shared K_pref and V_pref ONCE from GDDR6 via 128-bit ld.global.v4.u32!
    - Zero smQ, zero smS, zero smP: Q (FP16 packed) and O (FP32 accumulators) live 100% in registers!
    - Block-level online softmax across 8 tokens at a time via 2-step quad shuffle (shfl.sync.bfly 2, 1):
      8x fewer ex2 calls and 8x fewer O rescales vs scalar token-by-token attention!
    - Shared memory: ONLY smK[16, D] + smV[16, D] = 8 KiB (D=128) or 4 KiB (D=64) -> high SM occupancy!
    """
    assert D in (64, 128)
    TK = 16  # 16 tokens per smem tile = two 8-token MMA stages per bar.sync!
    NK = D // 8  # 16 for D=128, 8 for D=64
    row_bytes = D * 2  # 256B for D=128, 128B for D=64
    sm_bytes = TK * row_bytes  # 4096B for D=128, 2048B for D=64
    name = f"rgpu_shared_prefix_tc_f16_d{D}_m64"

    # Registers: Q packed FP16 (NK * 2 u32 regs), O FP32 accumulators (NK * 4 f32 regs)
    qa0 = [f"%rqa0_{k}" for k in range(NK)]
    qa1 = [f"%rqa1_{k}" for k in range(NK)]
    od = [[f"%fo_{c}_{j}" for j in range(4)] for c in range(NK)]
    decl_r = qa0 + qa1
    decl_f = [x for sub in od for x in sub]

    # Cooperative load geometry: 128 threads load sm_bytes bytes via v4.u32 (16B each)
    # D=128: sm_bytes=4096B = 256 v4s -> 2 v4s per thread (16 v4s/row -> 8 rows per pass)
    # D=64:  sm_bytes=2048B = 128 v4s -> 1 v4 per thread  (8 v4s/row -> 16 rows in 1 pass!)
    v4_per_row = row_bytes // 16  # 16 for D=128, 8 for D=64
    row_shift = 4 if D == 128 else 3
    col_mask = v4_per_row - 1
    load_passes = (TK * v4_per_row) // 128  # 2 for D=128, 1 for D=64

    lines = [
        f".visible .entry {name}(",
        "    .param .u64 pQ, .param .u64 pKp, .param .u64 pVp,",
        "    .param .u64 pPo, .param .u64 pPm, .param .u64 pPz,",
        "    .param .u32 pB, .param .u32 pHq, .param .u32 pHkv, .param .u32 pR,",
        "    .param .u32 pPlen, .param .u32 pPcap, .param .u32 pChunk,",
        "    .param .f32 pScale",
        ")",
        ".maxntid 128, 1, 1",
        ".minnctapersm 4",
        "{",
        f"    .shared .align 16 .b8 smK[{sm_bytes}];",
        f"    .shared .align 16 .b8 smV[{sm_bytes}];",
        "    .reg .pred %p<12>;",
        "    .reg .u32 %r<44>;",
        "    .reg .b32 %bm<4>;",
        "    .reg .b32 " + ", ".join(decl_r) + ";",
        "    .reg .u64 %rd<20>;",
        "    .reg .b16 %h<8>;",
        "    .reg .f32 %f<36>;",
        "    .reg .f32 " + ", ".join(decl_f) + ";",
        "",
        "    ld.param.u64 %rd0, [pQ];",
        "    ld.param.u64 %rd1, [pKp];",
        "    ld.param.u64 %rd2, [pVp];",
        "    ld.param.u64 %rd3, [pPo];",
        "    ld.param.u64 %rd4, [pPm];",
        "    ld.param.u64 %rd5, [pPz];",
        "    ld.param.u32 %r0, [pB];",
        "    ld.param.u32 %r1, [pHq];",
        "    ld.param.u32 %r2, [pHkv];",
        "    ld.param.u32 %r3, [pR];",
        "    ld.param.u32 %r4, [pPlen];",
        "    ld.param.u32 %r5, [pPcap];",
        "    ld.param.u32 %r6, [pChunk];",
        "    ld.param.f32 %f0, [pScale];",
        "",
        "    mov.u32 %r7, %tid.x;       // tid 0..127",
        "    shr.u32 %r8, %r7, 5;       // warp_id 0..3",
        "    and.b32 %r9, %r7, 31;      // lane 0..31",
        "    shr.u32 %r10, %r9, 2;      // groupID 0..7",
        "    and.b32 %r11, %r9, 3;      // tid_in_group 0..3",
        "    mov.u32 %r12, %ctaid.x;    // part_idx",
        "    mov.u32 %r13, %ctaid.y;    // kv_h",
        "    mov.u32 %r14, %ctaid.z;    // row_tile (each CTA = 64 rows)",
        "",
        "    mul.lo.u32 %r15, %r12, %r6;        // t_start",
        "    add.u32 %r16, %r15, %r6;",
        "    min.u32 %r16, %r16, %r4;           // t_end",
        "    mul.lo.u32 %r17, %r0, %r3;         // M_total = B * R",
        "    mul.lo.u32 %r18, %r13, %r3;        // base_q_head = kv_h * R",
        "    shl.b32 %r19, %r14, 6;             // row_tile * 64",
        "    shl.b32 %r20, %r8, 4;              // warp_id * 16",
        "    add.u32 %r19, %r19, %r20;          // warp_m_base",
        "    setp.lt.u32 %p9, %r19, %r17;       // warp_active = (warp_m_base < M_total)",
        "    add.u32 %r21, %r19, %r10;          // m0 = warp_m_base + groupID",
        "    add.u32 %r22, %r21, 8;             // m1 = warp_m_base + groupID + 8",
        "    setp.lt.u32 %p10, %r21, %r17;      // valid0",
        "    setp.lt.u32 %p11, %r22, %r17;      // valid1",
        "",
        "    // Initialize Q regs to 0, O regs to 0, m/z to (-1e30, 0)",
        f"    mov.f32 %f20, {NEG_INF_HEX}; // m0",
        "    mov.f32 %f21, 0f00000000;    // z0",
        f"    mov.f32 %f22, {NEG_INF_HEX}; // m1",
        "    mov.f32 %f23, 0f00000000;    // z1",
    ]
    for k in range(NK):
        lines.append(f"    mov.b32 {qa0[k]}, 0; mov.b32 {qa1[k]}, 0;")
        lines.append(f"    mov.f32 {od[k][0]}, 0f00000000; mov.f32 {od[k][1]}, 0f00000000; mov.f32 {od[k][2]}, 0f00000000; mov.f32 {od[k][3]}, 0f00000000;")

    # Load Q row m0 (if valid0) -> qa0[0..NK-1], pre-multiplied by scale and packed to f16x2
    lines += [
        "    mov.u32 %r23, 0; mov.u32 %r24, 0; // q_row0, q_row1",
        "    shl.b32 %r25, %r11, 1; // col_in_8 = tid_in_group * 2",
        f"    @!%p10 bra L_{name}_Q0_SKIP;",
        "    div.u32 %r26, %r21, %r3; rem.u32 %r27, %r21, %r3; add.u32 %r27, %r18, %r27;",
        "    mad.lo.u32 %r23, %r26, %r1, %r27; // q_row0 = a0*Hq + h0",
        f"    mul.wide.u32 %rd6, %r23, {D};",
        "    cvt.u64.u32 %rd7, %r25; add.u64 %rd6, %rd6, %rd7;",
        "    shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd0, %rd6;",
    ]
    for k in range(NK):
        off_b = k * 32  # 8 floats = 32 bytes
        lines += [
            f"    ld.global.v2.f32 {{%f1, %f2}}, [%rd6+{off_b}];",
            "    mul.rn.f32 %f1, %f1, %f0; mul.rn.f32 %f2, %f2, %f0;",
            f"    cvt.rn.f16.f32 %h0, %f1; cvt.rn.f16.f32 %h1, %f2; mov.b32 {qa0[k]}, {{%h0, %h1}};",
        ]
    lines += [
        f"L_{name}_Q0_SKIP:",
        f"    @!%p11 bra L_{name}_Q1_SKIP;",
        "    div.u32 %r26, %r22, %r3; rem.u32 %r27, %r22, %r3; add.u32 %r27, %r18, %r27;",
        "    mad.lo.u32 %r24, %r26, %r1, %r27; // q_row1 = a1*Hq + h1",
        f"    mul.wide.u32 %rd6, %r24, {D};",
        "    cvt.u64.u32 %rd7, %r25; add.u64 %rd6, %rd6, %rd7;",
        "    shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd0, %rd6;",
    ]
    for k in range(NK):
        off_b = k * 32
        lines += [
            f"    ld.global.v2.f32 {{%f1, %f2}}, [%rd6+{off_b}];",
            "    mul.rn.f32 %f1, %f1, %f0; mul.rn.f32 %f2, %f2, %f0;",
            f"    cvt.rn.f16.f32 %h0, %f1; cvt.rn.f16.f32 %h1, %f2; mov.b32 {qa1[k]}, {{%h0, %h1}};",
        ]
    lines += [
        f"L_{name}_Q1_SKIP:",
        "",
        "    // Prefix K/V base pointers for kv_h",
        "    mul.wide.u32 %rd8, %r13, %r5;",
        f"    mul.lo.u64 %rd8, %rd8, {row_bytes};",
        "    add.u64 %rd9, %rd1, %rd8;  // K_head_base",
        "    add.u64 %rd10, %rd2, %rd8; // V_head_base",
        "",
        f"    shr.u32 %r28, %r7, {row_shift};   // load_t0 = tid >> row_shift",
        f"    and.b32 %r29, %r7, {col_mask};    // load_v4 = tid & col_mask",
        "    shl.b32 %r30, %r29, 4;            // load_col_bytes",
        "    shl.b32 %r31, %r7, 4;             // sm_st_off0 = tid * 16",
        "    mov.u32 %r32, smK; mov.u32 %r33, smV;",
        "    add.u32 %r34, %r32, %r31;         // smK_st0",
        "    add.u32 %r35, %r33, %r31;         // smV_st0",
        "",
        "    // Precompute warp smem read base offsets for K (row=groupID, col=tid_in_group*2)",
        f"    mad.lo.u32 %r36, %r10, {row_bytes}, 0;",
        "    shl.b32 %r37, %r11, 2;            // tid_in_group * 4 bytes (2 fp16)",
        "    add.u32 %r36, %r36, %r37;         // smK_lane_off (in stage 0)",
        "    // Precompute warp smem read base offsets for V (row0=tid_in_group*2, col=groupID)",
        f"    mul.lo.u32 %r38, %r25, {row_bytes}; // (tid_in_group*2) * row_bytes",
        "    shl.b32 %r39, %r10, 1;            // groupID * 2 bytes",
        "    add.u32 %r38, %r38, %r39;         // smV_lane_off (row = tid_in_group*2, col = groupID)",
        "",
        "    mov.u32 %r40, %r15;               // t0 = t_start",
        f"L_{name}_TLOOP:",
        "    setp.ge.u32 %p0, %r40, %r16;",
        f"    @%p0 bra L_{name}_TDONE;",
        "",
        "    // Cooperative 128-bit coalesced load of TK=16 FP16 tokens into smK and smV",
    ]
    for lp in range(load_passes):
        t_add = lp * 8  # for D=128, pass 0 loads rows 0..7, pass 1 loads rows 8..15
        sm_add = lp * 2048
        lines += [
            f"    add.u32 %r41, %r40, %r28;" + (f" add.u32 %r41, %r41, {t_add};" if t_add else ""),
            "    setp.lt.u32 %p1, %r41, %r16;",
            "    mov.u32 %r26, 0; mov.u32 %r27, 0; mov.u32 %r42, 0; mov.u32 %r43, 0;",
            f"    @!%p1 bra L_{name}_ZK_{lp};",
            f"    mul.wide.u32 %rd11, %r41, {row_bytes};",
            "    cvt.u64.u32 %rd12, %r30; add.u64 %rd11, %rd11, %rd12;",
            "    add.u64 %rd13, %rd9, %rd11; ld.global.v4.u32 {%r26, %r27, %r42, %r43}, [%rd13];",
            f"L_{name}_ZK_{lp}:",
            f"    st.shared.v4.u32 [%r34+{sm_add}], {{%r26, %r27, %r42, %r43}};",
            "    mov.u32 %r26, 0; mov.u32 %r27, 0; mov.u32 %r42, 0; mov.u32 %r43, 0;",
            f"    @!%p1 bra L_{name}_ZV_{lp};",
            "    add.u64 %rd14, %rd10, %rd11; ld.global.v4.u32 {%r26, %r27, %r42, %r43}, [%rd14];",
            f"L_{name}_ZV_{lp}:",
            f"    st.shared.v4.u32 [%r35+{sm_add}], {{%r26, %r27, %r42, %r43}};",
        ]
    lines += [
        "    bar.sync 0;",
        f"    @!%p9 bra L_{name}_AFTER_MMA;",
    ]

    # Two 8-token Tensor-Core MMA stages per 16-token smem tile!
    for stg in range(2):
        tok_base = stg * 8
        sm_stg_off = tok_base * row_bytes
        lines += [
            f"    // === Stage {stg}: tokens t0+{tok_base} .. t0+{tok_base+7} ===",
            f"    add.u32 %r41, %r40, {tok_base};",
            "    setp.ge.u32 %p2, %r41, %r16;",
            f"    @%p2 bra L_{name}_AFTER_MMA;",
            "    mov.f32 %f1, 0f00000000; mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000;",
            f"    add.u32 %r42, %r32, %r36;" + (f" add.u32 %r42, %r42, {sm_stg_off};" if sm_stg_off else ""),
        ]
        # 1. S[16x8] = Q[16xD] @ K[8xD]^T via mma.sync.aligned.m16n8k8!
        for k in range(NK):
            kb = k * 16  # 8 fp16 = 16 bytes
            lines += [
                f"    ld.shared.b32 %bm2, [%r42+{kb}];",
                f"    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%f1, %f2, %f3, %f4}}, {{{qa0[k]}, {qa1[k]}}}, {{%bm2}}, {{%f1, %f2, %f3, %f4}};",
            ]

        # 2. Mask out-of-bounds tokens in this 8-token stage + quad-shuffle online softmax!
        lines += [
            "    add.u32 %r26, %r41, %r25;           // tok_even = t0 + tok_base + tid_in_group*2",
            "    add.u32 %r27, %r26, 1;              // tok_odd  = tok_even + 1",
            "    setp.lt.u32 %p3, %r26, %r16;        // valid_even",
            "    setp.lt.u32 %p4, %r27, %r16;        // valid_odd",
            f"    selp.f32 %f1, %f1, {NEG_INF_HEX}, %p3;",
            f"    selp.f32 %f2, %f2, {NEG_INF_HEX}, %p4;",
            f"    selp.f32 %f3, %f3, {NEG_INF_HEX}, %p3;",
            f"    selp.f32 %f4, %f4, {NEG_INF_HEX}, %p4;",
            "",
            "    // Row 0 (groupID): quad-max (bfly 2, 1)",
            "    max.f32 %f5, %f1, %f2;",
            "    mov.b32 %r26, %f5; shfl.sync.bfly.b32 %r27, %r26, 2, 0x1f, 0xffffffff; mov.b32 %f6, %r27; max.f32 %f5, %f5, %f6;",
            "    mov.b32 %r26, %f5; shfl.sync.bfly.b32 %r27, %r26, 1, 0x1f, 0xffffffff; mov.b32 %f6, %r27; max.f32 %f5, %f5, %f6;",
            "    max.f32 %f7, %f20, %f5;             // m0_new",
            "    sub.rn.f32 %f8, %f20, %f7;",
            f"    mul.rn.f32 %f8, %f8, {LOG2E_HEX};",
            "    ex2.approx.f32 %f24, %f8;           // alpha0",
            "    setp.eq.f32 %p5, %f21, 0f00000000;",
            "    selp.f32 %f24, 0f00000000, %f24, %p5;",
            "    sub.rn.f32 %f9, %f1, %f7; mul.rn.f32 %f9, %f9, " + LOG2E_HEX + "; ex2.approx.f32 %f9, %f9; selp.f32 %f9, %f9, 0f00000000, %p3;",
            "    sub.rn.f32 %f10, %f2, %f7; mul.rn.f32 %f10, %f10, " + LOG2E_HEX + "; ex2.approx.f32 %f10, %f10; selp.f32 %f10, %f10, 0f00000000, %p4;",
            "    add.rn.f32 %f11, %f9, %f10;",
            "    mov.b32 %r26, %f11; shfl.sync.bfly.b32 %r27, %r26, 2, 0x1f, 0xffffffff; mov.b32 %f6, %r27; add.rn.f32 %f11, %f11, %f6;",
            "    mov.b32 %r26, %f11; shfl.sync.bfly.b32 %r27, %r26, 1, 0x1f, 0xffffffff; mov.b32 %f6, %r27; add.rn.f32 %f11, %f11, %f6;",
            "    fma.rn.f32 %f21, %f21, %f24, %f11;  // z0 = z0*alpha0 + z0_blk",
            "    mov.f32 %f20, %f7;                  // m0 = m0_new",
            "    cvt.rn.f16.f32 %h0, %f9; cvt.rn.f16.f32 %h1, %f10; mov.b32 %bm0, {%h0, %h1}; // pa0",
            "",
            "    // Row 1 (groupID + 8): quad-max (bfly 2, 1)",
            "    max.f32 %f5, %f3, %f4;",
            "    mov.b32 %r42, %f5; shfl.sync.bfly.b32 %r43, %r42, 2, 0x1f, 0xffffffff; mov.b32 %f6, %r43; max.f32 %f5, %f5, %f6;",
            "    mov.b32 %r42, %f5; shfl.sync.bfly.b32 %r43, %r42, 1, 0x1f, 0xffffffff; mov.b32 %f6, %r43; max.f32 %f5, %f5, %f6;",
            "    max.f32 %f7, %f22, %f5;             // m1_new",
            "    sub.rn.f32 %f8, %f22, %f7;",
            f"    mul.rn.f32 %f8, %f8, {LOG2E_HEX};",
            "    ex2.approx.f32 %f25, %f8;           // alpha1",
            "    setp.eq.f32 %p5, %f23, 0f00000000;",
            "    selp.f32 %f25, 0f00000000, %f25, %p5;",
            "    sub.rn.f32 %f9, %f3, %f7; mul.rn.f32 %f9, %f9, " + LOG2E_HEX + "; ex2.approx.f32 %f9, %f9; selp.f32 %f9, %f9, 0f00000000, %p3;",
            "    sub.rn.f32 %f10, %f4, %f7; mul.rn.f32 %f10, %f10, " + LOG2E_HEX + "; ex2.approx.f32 %f10, %f10; selp.f32 %f10, %f10, 0f00000000, %p4;",
            "    add.rn.f32 %f11, %f9, %f10;",
            "    mov.b32 %r42, %f11; shfl.sync.bfly.b32 %r43, %r42, 2, 0x1f, 0xffffffff; mov.b32 %f6, %r43; add.rn.f32 %f11, %f11, %f6;",
            "    mov.b32 %r42, %f11; shfl.sync.bfly.b32 %r43, %r42, 1, 0x1f, 0xffffffff; mov.b32 %f6, %r43; add.rn.f32 %f11, %f11, %f6;",
            "    fma.rn.f32 %f23, %f23, %f25, %f11;  // z1 = z1*alpha1 + z1_blk",
            "    mov.f32 %f22, %f7;                  // m1 = m1_new",
            "    cvt.rn.f16.f32 %h2, %f9; cvt.rn.f16.f32 %h3, %f10; mov.b32 %bm1, {%h2, %h3}; // pa1",
            "",
            "    // 3. Rescale O accumulators once for 8 tokens & compute O += P[16x8] @ V[8xD] via mma.sync!",
            f"    add.u32 %r42, %r33, %r38;" + (f" add.u32 %r42, %r42, {sm_stg_off};" if sm_stg_off else ""),
        ]
        for c in range(NK):
            cb = c * 16  # 8 fp16 columns = 16 bytes
            lines += [
                f"    mul.rn.f32 {od[c][0]}, {od[c][0]}, %f24; mul.rn.f32 {od[c][1]}, {od[c][1]}, %f24;",
                f"    mul.rn.f32 {od[c][2]}, {od[c][2]}, %f25; mul.rn.f32 {od[c][3]}, {od[c][3]}, %f25;",
                f"    ld.shared.b16 %h4, [%r42+{cb}];",
                f"    ld.shared.b16 %h5, [%r42+{cb + row_bytes}];",
                "    mov.b32 %bm2, {%h4, %h5};",
                f"    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{{od[c][0]}, {od[c][1]}, {od[c][2]}, {od[c][3]}}}, {{%bm0, %bm1}}, {{%bm2}}, {{{od[c][0]}, {od[c][1]}, {od[c][2]}, {od[c][3]}}};",
            ]

    lines += [
        f"L_{name}_AFTER_MMA:",
        "    bar.sync 0;",
        f"    add.u32 %r40, %r40, {TK};",
        f"    bra L_{name}_TLOOP;",
        f"L_{name}_TDONE:",
        "",
        "    // Store partial outputs to part_o[part_idx, a, q_head, d], part_m, part_z",
        "    mul.lo.u32 %r41, %r12, %r0; mul.lo.u32 %r41, %r41, %r1; // part_idx * B * Hq",
        "    setp.eq.u32 %p6, %r11, 0; // tid_in_group == 0",
        f"    @!%p10 bra L_{name}_ST1;",
        "    add.u32 %r42, %r41, %r23; // flat_row0 = part*B*Hq + q_row0",
        f"    mul.wide.u32 %rd15, %r42, {D};",
        "    cvt.u64.u32 %rd16, %r25; add.u64 %rd15, %rd15, %rd16;",
        "    shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd3, %rd15;",
    ]
    for c in range(NK):
        lines.append(f"    st.global.v2.f32 [%rd15+{c*32}], {{{od[c][0]}, {od[c][1]}}};")
    lines += [
        f"    @!%p6 bra L_{name}_ST1;",
        "    mul.wide.u32 %rd17, %r42, 4;",
        "    add.u64 %rd18, %rd4, %rd17; st.global.f32 [%rd18], %f20;",
        "    add.u64 %rd19, %rd5, %rd17; st.global.f32 [%rd19], %f21;",
        f"L_{name}_ST1:",
        f"    @!%p11 bra L_{name}_RET;",
        "    add.u32 %r42, %r41, %r24; // flat_row1 = part*B*Hq + q_row1",
        f"    mul.wide.u32 %rd15, %r42, {D};",
        "    cvt.u64.u32 %rd16, %r25; add.u64 %rd15, %rd15, %rd16;",
        "    shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd3, %rd15;",
    ]
    for c in range(NK):
        lines.append(f"    st.global.v2.f32 [%rd15+{c*32}], {{{od[c][2]}, {od[c][3]}}};")
    lines += [
        f"    @!%p6 bra L_{name}_RET;",
        "    mul.wide.u32 %rd17, %r42, 4;",
        "    add.u64 %rd18, %rd4, %rd17; st.global.f32 [%rd18], %f22;",
        "    add.u64 %rd19, %rd5, %rd17; st.global.f32 [%rd19], %f23;",
        f"L_{name}_RET:",
        "    ret;",
        "}",
        "",
    ]
    return "\n".join(lines)


def emit_tc_q4_0_gemm() -> str:
    """Emit Turing Tensor-Core Batched GGML Q4_0 Decode GEMM: rgpu_gemm_q4_0_tc_b16.
    Computes Y[B, N] = X[B, K] @ dequant(W_q4)[N, K]^T for ANY 1 <= B <= 16 using
    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32!
    - Grid: (ceil(N / 32), 1, 1), Block: 128 threads (4 warps x 8 output cols = 32 cols/CTA).
    - Reads each Q4_0 weight row ONCE across all B <= 16 agents (0.5625 bytes/weight!).
    - Cooperative smX[16, 32] FP16 cache = 1,024 bytes smem -> maximum SM occupancy!
    """
    name = "rgpu_gemm_q4_0_tc_b16"
    lines = [
        f".visible .entry {name}(",
        "    .param .u64 pX, .param .u64 pWq4, .param .u64 pY,",
        "    .param .u32 pB, .param .u32 pN, .param .u32 pK",
        ")",
        ".maxntid 128, 1, 1",
        "{",
        "    .shared .align 16 .b8 smX[1024];",
        "    .reg .pred %p<6>;",
        "    .reg .u32 %r<36>;",
        "    .reg .s32 %rs<10>;",
        "    .reg .b32 %bm<10>;",
        "    .reg .u64 %rd<14>;",
        "    .reg .b16 %h<16>;",
        "    .reg .f32 %f<18>;",
        "",
        "    ld.param.u64 %rd0, [pX];",
        "    ld.param.u64 %rd1, [pWq4];",
        "    ld.param.u64 %rd2, [pY];",
        "    ld.param.u32 %r0, [pB];",
        "    ld.param.u32 %r1, [pN];",
        "    ld.param.u32 %r2, [pK];",
        "",
        "    mov.u32 %r3, %tid.x;       // 0..127",
        "    shr.u32 %r4, %r3, 5;       // warp_id 0..3",
        "    and.b32 %r5, %r3, 31;      // lane 0..31",
        "    shr.u32 %r6, %r5, 2;       // groupID 0..7",
        "    and.b32 %r7, %r5, 3;       // tid_in_group 0..3",
        "    mov.u32 %r8, %ctaid.x;",
        "    shl.b32 %r9, %r8, 5;       // cta_n_base = ctaid.x * 32",
        "    shl.b32 %r10, %r4, 3;      // warp_id * 8",
        "    add.u32 %r9, %r9, %r10;    // warp_n_base",
        "    add.u32 %r11, %r9, %r6;    // my_n_col = warp_n_base + groupID",
        "    setp.lt.u32 %p0, %r11, %r1;// valid_n",
        "",
        "    shr.u32 %r12, %r2, 5;      // n_blocks = K / 32",
        "    mul.lo.u32 %r13, %r12, 18; // w_row_bytes",
        "    mul.wide.u32 %rd3, %r11, %r13; add.u64 %rd3, %rd1, %rd3; // W_q4[my_n_col, 0]",
        "",
        "    // Cooperative X loader mapping: 128 threads load 16x32 floats -> smX[16, 32] fp16",
        "    shr.u32 %r14, %r3, 3;      // xr 0..15",
        "    and.b32 %r15, %r3, 7; shl.b32 %r15, %r15, 2; // xc = (tid & 7) * 4",
        "    setp.lt.u32 %p1, %r14, %r0;// xr < B",
        "    mul.wide.u32 %rd4, %r14, %r2; cvt.u64.u32 %rd5, %r15; add.u64 %rd4, %rd4, %rd5;",
        "    shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd0, %rd4; // &X[xr, xc]",
        "    mov.u32 %r16, smX;",
        "    shl.b32 %r17, %r3, 3; add.u32 %r17, %r16, %r17; // smX_st = smX + tid*8 (4 fp16 = 8B)",
        "",
        "    // MMA smX read offsets: row0=groupID, row1=groupID+8, col=tid_in_group*2",
        "    shl.b32 %r18, %r6, 6;      // groupID * 64B (32 fp16 = 64B)",
        "    shl.b32 %r19, %r7, 2;      // tid_in_group * 4B",
        "    add.u32 %r18, %r18, %r19; add.u32 %r18, %r16, %r18; // smX_a0_base",
        "    add.u32 %r19, %r18, 512;   // smX_a1_base (+8 rows * 64B)",
        "",
        "    // Q4_0 nibble byte offsets inside 18B block: +2 + tid_in_group*2 and +10 + tid_in_group*2",
        "    shl.b32 %r20, %r7, 1; add.u32 %r20, %r20, 2;   // off_lo = 2 + tid*2",
        "    add.u32 %r21, %r20, 8;                         // off_hi = 10 + tid*2",
        "",
        "    mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000; mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000;",
        "    mov.u32 %r22, 0; // blk = 0..n_blocks-1",
        f"L_{name}_BLOOP:",
        "    setp.ge.u32 %p2, %r22, %r12;",
        f"    @%p2 bra L_{name}_BDONE;",
        "",
        "    // 1. Load 16x32 slice of X (FP32 -> FP16) into smX",
        "    mov.u32 %r23, 0; mov.u32 %r24, 0;",
        f"    @!%p1 bra L_{name}_ZX;",
        "    shl.b32 %r25, %r22, 7; cvt.u64.u32 %rd6, %r25; add.u64 %rd6, %rd4, %rd6; // +blk*32*4",
        "    ld.global.v4.f32 {%f4, %f5, %f6, %f7}, [%rd6];",
        "    cvt.rn.f16.f32 %h0, %f4; cvt.rn.f16.f32 %h1, %f5; mov.b32 %r23, {%h0, %h1};",
        "    cvt.rn.f16.f32 %h2, %f6; cvt.rn.f16.f32 %h3, %f7; mov.b32 %r24, {%h2, %h3};",
        f"L_{name}_ZX:",
        "    st.shared.v2.u32 [%r17], {%r23, %r24};",
        "    bar.sync 0;",
        "",
        "    // 2. Load 4 bytes + fp16 scale of Q4_0 block for my_n_col and dequant 8 weights (4 f16x2)",
        "    mov.b32 %bm4, 0; mov.b32 %bm5, 0; mov.b32 %bm6, 0; mov.b32 %bm7, 0;",
        f"    @!%p0 bra L_{name}_MMA;",
        "    mul.wide.u32 %rd7, %r22, 18; add.u64 %rd7, %rd3, %rd7;",
        "    ld.global.b16 %h4, [%rd7];",
        "    cvt.f32.f16 %f8, %h4; // scale d",
        "    cvt.u64.u32 %rd8, %r20; add.u64 %rd8, %rd7, %rd8;",
        "    ld.global.u16 %r26, [%rd8]; // bytes b0 (low 8b), b1 (high 8b) -> elems 0..7 & 16..23",
        "    cvt.u64.u32 %rd9, %r21; add.u64 %rd9, %rd7, %rd9;",
        "    ld.global.u16 %r27, [%rd9]; // bytes b8 (low 8b), b9 (high 8b) -> elems 8..15 & 24..31",
        "",
        "    // Unpack b0, b1 low nibbles -> k_sub=0 (%bm4), high nibbles -> k_sub=2 (%bm6)",
        "    and.b32 %r28, %r26, 15; sub.s32 %rs0, %r28, 8; cvt.rn.f32.s32 %f9, %rs0; mul.rn.f32 %f9, %f9, %f8;",
        "    shr.u32 %r29, %r26, 8; and.b32 %r30, %r29, 15; sub.s32 %rs1, %r30, 8; cvt.rn.f32.s32 %f10, %rs1; mul.rn.f32 %f10, %f10, %f8;",
        "    cvt.rn.f16.f32 %h5, %f9; cvt.rn.f16.f32 %h6, %f10; mov.b32 %bm4, {%h5, %h6};",
        "    shr.u32 %r28, %r26, 4; and.b32 %r28, %r28, 15; sub.s32 %rs2, %r28, 8; cvt.rn.f32.s32 %f11, %rs2; mul.rn.f32 %f11, %f11, %f8;",
        "    shr.u32 %r30, %r29, 4; and.b32 %r30, %r30, 15; sub.s32 %rs3, %r30, 8; cvt.rn.f32.s32 %f12, %rs3; mul.rn.f32 %f12, %f12, %f8;",
        "    cvt.rn.f16.f32 %h7, %f11; cvt.rn.f16.f32 %h8, %f12; mov.b32 %bm6, {%h7, %h8};",
        "",
        "    // Unpack b8, b9 low nibbles -> k_sub=1 (%bm5), high nibbles -> k_sub=3 (%bm7)",
        "    and.b32 %r28, %r27, 15; sub.s32 %rs4, %r28, 8; cvt.rn.f32.s32 %f13, %rs4; mul.rn.f32 %f13, %f13, %f8;",
        "    shr.u32 %r29, %r27, 8; and.b32 %r30, %r29, 15; sub.s32 %rs5, %r30, 8; cvt.rn.f32.s32 %f14, %rs5; mul.rn.f32 %f14, %f14, %f8;",
        "    cvt.rn.f16.f32 %h9, %f13; cvt.rn.f16.f32 %h10, %f14; mov.b32 %bm5, {%h9, %h10};",
        "    shr.u32 %r28, %r27, 4; and.b32 %r28, %r28, 15; sub.s32 %rs6, %r28, 8; cvt.rn.f32.s32 %f15, %rs6; mul.rn.f32 %f15, %f15, %f8;",
        "    shr.u32 %r30, %r29, 4; and.b32 %r30, %r30, 15; sub.s32 %rs7, %r30, 8; cvt.rn.f32.s32 %f16, %rs7; mul.rn.f32 %f16, %f16, %f8;",
        "    cvt.rn.f16.f32 %h11, %f15; cvt.rn.f16.f32 %h12, %f16; mov.b32 %bm7, {%h11, %h12};",
        "",
        f"L_{name}_MMA:",
        "    // 3. Four Turing Tensor-Core m16n8k8 MMAs covering all 32 weights x 16 agents x 8 cols!",
        "    ld.shared.b32 %bm0, [%r18+0];  ld.shared.b32 %bm1, [%r19+0];",
        "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%f0, %f1, %f2, %f3}, {%bm0, %bm1}, {%bm4}, {%f0, %f1, %f2, %f3};",
        "    ld.shared.b32 %bm0, [%r18+16]; ld.shared.b32 %bm1, [%r19+16];",
        "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%f0, %f1, %f2, %f3}, {%bm0, %bm1}, {%bm5}, {%f0, %f1, %f2, %f3};",
        "    ld.shared.b32 %bm0, [%r18+32]; ld.shared.b32 %bm1, [%r19+32];",
        "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%f0, %f1, %f2, %f3}, {%bm0, %bm1}, {%bm6}, {%f0, %f1, %f2, %f3};",
        "    ld.shared.b32 %bm0, [%r18+48]; ld.shared.b32 %bm1, [%r19+48];",
        "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%f0, %f1, %f2, %f3}, {%bm0, %bm1}, {%bm7}, {%f0, %f1, %f2, %f3};",
        "    bar.sync 0;",
        "    add.u32 %r22, %r22, 1;",
        f"    bra L_{name}_BLOOP;",
        f"L_{name}_BDONE:",
        "",
        "    // Store Y[groupID, warp_n_base + tid*2..+1] and Y[groupID+8, ...]",
        "    shl.b32 %r26, %r7, 1; add.u32 %r26, %r9, %r26; // col0",
        "    add.u32 %r27, %r26, 1;                          // col1",
        "    setp.lt.u32 %p3, %r26, %r1;",
        "    setp.lt.u32 %p4, %r27, %r1;",
        "    setp.lt.u32 %p5, %r6, %r0;",
        f"    @!%p5 bra L_{name}_ST1;",
        "    mul.wide.u32 %rd10, %r6, %r1; cvt.u64.u32 %rd11, %r26; add.u64 %rd10, %rd10, %rd11;",
        "    shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd2, %rd10;",
        "    @%p3 st.global.f32 [%rd10], %f0;",
        "    @%p4 st.global.f32 [%rd10+4], %f1;",
        f"L_{name}_ST1:",
        "    add.u32 %r28, %r6, 8;",
        "    setp.lt.u32 %p5, %r28, %r0;",
        f"    @!%p5 bra L_{name}_RET;",
        "    mul.wide.u32 %rd10, %r28, %r1; cvt.u64.u32 %rd11, %r26; add.u64 %rd10, %rd10, %rd11;",
        "    shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd2, %rd10;",
        "    @%p3 st.global.f32 [%rd10], %f2;",
        "    @%p4 st.global.f32 [%rd10+4], %f3;",
        f"L_{name}_RET:",
        "    ret;",
        "}",
        "",
    ]
    return "\n".join(lines)


def emit_tc_f16w_gemm() -> str:
    """Emit Turing Tensor-Core Batched FP16-Weight Decode GEMM: rgpu_gemm_f16w_tc_b16.
    Computes Y[B, N] = X[B, K] @ W_f16[N, K]^T for ANY 1 <= B <= 16 using mma.sync.aligned.m16n8k8!
    Reads W_f16 ONCE across all B <= 16 agents! K must be multiple of 32.
    """
    name = "rgpu_gemm_f16w_tc_b16"
    lines = [
        f".visible .entry {name}(",
        "    .param .u64 pX, .param .u64 pW, .param .u64 pY,",
        "    .param .u32 pB, .param .u32 pN, .param .u32 pK",
        ")",
        ".maxntid 128, 1, 1",
        "{",
        "    .shared .align 16 .b8 smX[1024];",
        "    .reg .pred %p<6>;",
        "    .reg .u32 %r<28>;",
        "    .reg .b32 %bm<8>;",
        "    .reg .u64 %rd<12>;",
        "    .reg .b16 %h<6>;",
        "    .reg .f32 %f<10>;",
        "",
        "    ld.param.u64 %rd0, [pX];",
        "    ld.param.u64 %rd1, [pW];",
        "    ld.param.u64 %rd2, [pY];",
        "    ld.param.u32 %r0, [pB];",
        "    ld.param.u32 %r1, [pN];",
        "    ld.param.u32 %r2, [pK];",
        "",
        "    mov.u32 %r3, %tid.x;",
        "    shr.u32 %r4, %r3, 5;       // warp_id 0..3",
        "    and.b32 %r5, %r3, 31;      // lane",
        "    shr.u32 %r6, %r5, 2;       // groupID 0..7",
        "    and.b32 %r7, %r5, 3;       // tid_in_group 0..3",
        "    mov.u32 %r8, %ctaid.x;",
        "    shl.b32 %r9, %r8, 5; shl.b32 %r10, %r4, 3; add.u32 %r9, %r9, %r10; // warp_n_base",
        "    add.u32 %r11, %r9, %r6;    // my_n_col",
        "    setp.lt.u32 %p0, %r11, %r1;",
        "",
        "    mul.wide.u32 %rd3, %r11, %r2; shl.b64 %rd3, %rd3, 1; add.u64 %rd3, %rd1, %rd3; // W[my_n_col, 0]",
        "    shl.b32 %r12, %r7, 2; cvt.u64.u32 %rd4, %r12; add.u64 %rd3, %rd3, %rd4; // +tid_in_group*4B",
        "",
        "    shr.u32 %r14, %r3, 3;      // xr 0..15",
        "    and.b32 %r15, %r3, 7; shl.b32 %r15, %r15, 2; // xc",
        "    setp.lt.u32 %p1, %r14, %r0;",
        "    mul.wide.u32 %rd5, %r14, %r2; cvt.u64.u32 %rd6, %r15; add.u64 %rd5, %rd5, %rd6;",
        "    shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd0, %rd5;",
        "    mov.u32 %r16, smX;",
        "    shl.b32 %r17, %r3, 3; add.u32 %r17, %r16, %r17;",
        "    shl.b32 %r18, %r6, 6; shl.b32 %r19, %r7, 2; add.u32 %r18, %r18, %r19; add.u32 %r18, %r16, %r18;",
        "    add.u32 %r19, %r18, 512;",
        "",
        "    mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000; mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000;",
        "    mov.u32 %r20, 0; // k0 = 0, 32, 64, ...",
        f"L_{name}_KLOOP:",
        "    setp.ge.u32 %p2, %r20, %r2;",
        f"    @%p2 bra L_{name}_KDONE;",
        "    mov.u32 %r21, 0; mov.u32 %r22, 0;",
        f"    @!%p1 bra L_{name}_ZX;",
        "    mul.wide.u32 %rd7, %r20, 4; add.u64 %rd7, %rd5, %rd7;",
        "    ld.global.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];",
        "    cvt.rn.f16.f32 %h0, %f4; cvt.rn.f16.f32 %h1, %f5; mov.b32 %r21, {%h0, %h1};",
        "    cvt.rn.f16.f32 %h2, %f6; cvt.rn.f16.f32 %h3, %f7; mov.b32 %r22, {%h2, %h3};",
        f"L_{name}_ZX:",
        "    st.shared.v2.u32 [%r17], {%r21, %r22};",
        "    bar.sync 0;",
        "    mov.b32 %bm4, 0; mov.b32 %bm5, 0; mov.b32 %bm6, 0; mov.b32 %bm7, 0;",
        f"    @!%p0 bra L_{name}_MMA;",
        "    mul.wide.u32 %rd8, %r20, 2; add.u64 %rd8, %rd3, %rd8;",
        "    ld.global.b32 %bm4, [%rd8+0];",
        "    ld.global.b32 %bm5, [%rd8+16];",
        "    ld.global.b32 %bm6, [%rd8+32];",
        "    ld.global.b32 %bm7, [%rd8+48];",
        f"L_{name}_MMA:",
        "    ld.shared.b32 %bm0, [%r18+0];  ld.shared.b32 %bm1, [%r19+0];",
        "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%f0, %f1, %f2, %f3}, {%bm0, %bm1}, {%bm4}, {%f0, %f1, %f2, %f3};",
        "    ld.shared.b32 %bm0, [%r18+16]; ld.shared.b32 %bm1, [%r19+16];",
        "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%f0, %f1, %f2, %f3}, {%bm0, %bm1}, {%bm5}, {%f0, %f1, %f2, %f3};",
        "    ld.shared.b32 %bm0, [%r18+32]; ld.shared.b32 %bm1, [%r19+32];",
        "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%f0, %f1, %f2, %f3}, {%bm0, %bm1}, {%bm6}, {%f0, %f1, %f2, %f3};",
        "    ld.shared.b32 %bm0, [%r18+48]; ld.shared.b32 %bm1, [%r19+48];",
        "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%f0, %f1, %f2, %f3}, {%bm0, %bm1}, {%bm7}, {%f0, %f1, %f2, %f3};",
        "    bar.sync 0;",
        "    add.u32 %r20, %r20, 32;",
        f"    bra L_{name}_KLOOP;",
        f"L_{name}_KDONE:",
        "    shl.b32 %r23, %r7, 1; add.u32 %r23, %r9, %r23;",
        "    add.u32 %r24, %r23, 1;",
        "    setp.lt.u32 %p3, %r23, %r1; setp.lt.u32 %p4, %r24, %r1;",
        "    setp.lt.u32 %p5, %r6, %r0;",
        f"    @!%p5 bra L_{name}_ST1;",
        "    mul.wide.u32 %rd9, %r6, %r1; cvt.u64.u32 %rd10, %r23; add.u64 %rd9, %rd9, %rd10;",
        "    shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd2, %rd9;",
        "    @%p3 st.global.f32 [%rd9], %f0;",
        "    @%p4 st.global.f32 [%rd9+4], %f1;",
        f"L_{name}_ST1:",
        "    add.u32 %r25, %r6, 8; setp.lt.u32 %p5, %r25, %r0;",
        f"    @!%p5 bra L_{name}_RET;",
        "    mul.wide.u32 %rd9, %r25, %r1; cvt.u64.u32 %rd10, %r23; add.u64 %rd9, %rd9, %rd10;",
        "    shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd2, %rd9;",
        "    @%p3 st.global.f32 [%rd9], %f2;",
        "    @%p4 st.global.f32 [%rd9+4], %f3;",
        f"L_{name}_RET:",
        "    ret;",
        "}",
        "",
    ]
    return "\n".join(lines)


def compact_ptx(src: str) -> str:
    out = []
    for line in src.splitlines():
        if "//" in line:
            line = line.split("//", 1)[0]
        s = line.strip()
        if s:
            out.append(s)
    return "\n".join(out) + "\n"


def build_all_ptx() -> str:
    parts = [
        ".version 7.5\n.target sm_75\n.address_size 64\n",
        emit_shared_prefix_tc_kernel(128),   # 1. Turing Tensor-Core mma.sync m16n8k8 D=128 (64 rows/CTA)
        emit_shared_prefix_tc_kernel(64),    # 2. Turing Tensor-Core mma.sync m16n8k8 D=64  (64 rows/CTA)
        emit_shared_prefix_kernel(128, 4),   # 3. High-precision FP32-Q shared-prefix D=128 (32 rows/CTA, 1e-7 err)
        emit_shared_prefix_kernel(64, 4),    # 4. High-precision FP32-Q shared-prefix D=64  (32 rows/CTA, 1e-7 err)
        emit_private_tail_kernel(128),       # 5. Private per-agent tail GQA D=128
        emit_private_tail_kernel(64),        # 6. Private per-agent tail GQA D=64
        emit_naive_per_agent_kernel(128),    # 7. Matched naive per-agent KV control D=128
        emit_naive_per_agent_kernel(64),     # 8. Matched naive per-agent KV control D=64
        emit_support_kernels(),              # 9..14. splitk_merge, kv_append_f16, rope_neox, rmsnorm, swiglu, add
        emit_tc_q4_0_gemm(),                 # 15. Turing Tensor-Core batched GGML Q4_0 decode GEMM (B<=16)
        emit_tc_f16w_gemm(),                 # 16. Turing Tensor-Core batched FP16 decode GEMM (B<=16)
        emit_batched_f16w_gemm(1),           # 17. Peak-BW B=1 FP16 decode GEMM (303 GB/s, beats cuBLAS)
        emit_batched_q4_0_gemm(1),           # 18. B=1 GGML Q4_0 decode GEMM
    ]
    return compact_ptx("\n".join(parts))


if __name__ == "__main__":
    ptx = build_all_ptx()
    out = pathlib.Path(__file__).parent / "rattle_shared_kv_sm75.ptx"
    out.write_text(ptx, encoding="utf-8", newline="\n")
    raw = out.read_bytes()
    print(f"Wrote {out} ({len(raw)} bytes, sha256={hashlib.sha256(raw).hexdigest()})")
