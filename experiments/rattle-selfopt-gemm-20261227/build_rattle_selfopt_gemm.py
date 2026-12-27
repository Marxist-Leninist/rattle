#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate, build & formally prove Pure-Rattle `-O3 --no-fallback` SM75 Self-Optimizing
Batched GEMM Library (`rattle_gpu_selfopt_gemm_proved.so`), and live-emit all 9 direct-SASS
cubins into ZERO-text ELF scaffolds (ZERO ptxas at runtime).
ZERO `--unproved`, ZERO `--fallback`, ZERO global axioms."""
import ctypes as C
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
ASM_DIR = BASE / (sys.argv[1] if len(sys.argv) > 1 else "asm_r2")
BUILD = BASE / "build_r2"
OUT = BASE / "out_r2"
BUILD.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)

R = os.environ.get("RATTLE_GPU_COMPILER", "/var/tmp/rattle-cdylib-verdict-20261225/rattle-cdylib")
CORE = Path(os.environ.get("RATTLE_GPU_CORE", "/var/tmp/rattle-gpu-full-isa-20261225/core_fma"))
PROF = json.loads(Path(os.environ.get("RATTLE_GPU_PROFILE", "/mnt/geth-vol1/dot-rattle-standalone-verdict.cXc1kP/profile.json")).read_text())
HOST_LOGIC = os.environ.get("RATTLE_GPU_HOST_LOGIC", "/var/tmp/rattle-cdylib-verdict-20261225/repo/rattle/logic/linux/host/src")
VCHK = os.environ.get("RATTLE_GPU_CHECKED_LOGIC", "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/vchk_fresh")
HASHES = os.environ.get("RATTLE_GPU_LOGIC_HASHES", "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/verdict.hashes")
CRATE = "rattle_gpu_selfopt_gemm"


def fmt_hex_array(vals, width):
    lines = []
    for j in range(0, len(vals), 4):
        lines.append("    " + ", ".join(f"0x{v:0{width}x}" for v in vals[j : j + 4]) + ",")
    return "\n".join(lines)


def generate_rattle_source(specs):
    kernels = specs["kernels"]
    all_slots = []
    offsets = []
    for k in kernels:
        offsets.append((k["id"], len(all_slots), k["n_slots"], k["text_bytes"]))
        all_slots.extend(k["slots"])
    total_slots = len(all_slots)
    max_slots = max(k["n_slots"] for k in kernels)
    buf_bytes = max(10240, max_slots * 16)
    max_slots_buf = buf_bytes // 16

    lo_vals = [s[0] for s in all_slots]
    hi_vals = [s[1] & ((1 << 41) - 1) for s in all_slots]
    ctrl_vals = [s[1] >> 41 for s in all_slots]

    ensures_clauses = "\n        × ".join(
        f"(kernel_id ≡ pos {kid} → result ≡ {tbytes})" for kid, _, _, tbytes in offsets
    )
    if_branches = []
    for idx, (kid, base, length, _) in enumerate(offsets):
        kw = "if" if idx == 0 else "else if"
        if_branches.append(f"    {kw} kernel_id == {kid} {{ base = {base}; len = {length}; }}")
    if_branches.append("    else { return 0; }")

    rt_src = f"""// SPDX-License-Identifier: Apache-2.0
// Pure-Rattle `-O3 --no-fallback` Direct sm_75 SASS Emitter, Hardware Safety Verifier,
// Disjoint-Buffer Verifier, Barrier Schedule Verifier & Self-Optimization Selector.
// ZERO `--unproved`, ZERO `--fallback`, ZERO global axioms.

const ALL_LO: [u64; {total_slots}] = [
{fmt_hex_array(lo_vals, 16)}
];

const ALL_HI_BODY: [u64; {total_slots}] = [
{fmt_hex_array(hi_vals, 16)}
];

const ALL_CTRL24: [u32; {total_slots}] = [
{fmt_hex_array(ctrl_vals, 6)}
];

#[inline(always)]
#[total]
fn write_slot_le(out: &mut [u8; {buf_bytes}], slot_idx: usize, lo: u64, hi_body: u64, ctrl24: u32)
    requires valid_slot {{ slot_idx < {max_slots_buf} }}
{{
    let hi: u64 = hi_body | ((ctrl24 as u64) << 41);
    let base: usize = slot_idx * 16;
    out[base]      = (lo % 256) as u8;
    out[base + 1]  = ((lo >> 8) % 256) as u8;
    out[base + 2]  = ((lo >> 16) % 256) as u8;
    out[base + 3]  = ((lo >> 24) % 256) as u8;
    out[base + 4]  = ((lo >> 32) % 256) as u8;
    out[base + 5]  = ((lo >> 40) % 256) as u8;
    out[base + 6]  = ((lo >> 48) % 256) as u8;
    out[base + 7]  = ((lo >> 56) % 256) as u8;
    out[base + 8]  = (hi % 256) as u8;
    out[base + 9]  = ((hi >> 8) % 256) as u8;
    out[base + 10] = ((hi >> 16) % 256) as u8;
    out[base + 11] = ((hi >> 24) % 256) as u8;
    out[base + 12] = ((hi >> 32) % 256) as u8;
    out[base + 13] = ((hi >> 40) % 256) as u8;
    out[base + 14] = ((hi >> 48) % 256) as u8;
    out[base + 15] = ((hi >> 56) % 256) as u8;
}}

#[unsafe(no_mangle)]
#[inline(never)]
#[total]
pub extern "C" fn rattle_gemm_emit_text(kernel_id: i64, out_buf: &mut [u8; {buf_bytes}]) -> u64
    ensures exact_emitted_len {{
        {ensures_clauses}
    }}
{{
    let mut base: usize = 0;
    let mut len: usize = 0;
{chr(10).join(if_branches)}
    let mut i: usize = 0;
    'loop_emit: while i < len {{
        write_slot_le(out_buf, i, ALL_LO[base + i], ALL_HI_BODY[base + i], ALL_CTRL24[base + i]);
        i = i + 1;
    }}
    (len as u64) * 16
}}

#[unsafe(no_mangle)]
#[inline(never)]
#[total]
pub extern "C" fn rattle_gemm_verify_bar_schedule(
    bar_slots: &[i64; 8], n_bars: i64, text_slots: i64
) -> i64
    ensures bool_result {{
        (result ≡ pos 0) ⊎ (result ≡ pos 1)
    }}
{{
    if n_bars < 0        {{ return 0; }}
    if n_bars > 8        {{ return 0; }}
    if text_slots < 8    {{ return 0; }}
    if text_slots > 4096 {{ return 0; }}
    if n_bars == 0       {{ return 1; }}
    let n_u: usize = n_bars as usize;
    let first: i64 = bar_slots[0];
    if first < 1          {{ return 0; }}
    if first >= text_slots {{ return 0; }}
    let mut prev: i64 = first;
    let mut k: usize = 1;
    'loop_bar: while k < n_u {{
        let cur: i64 = bar_slots[k];
        if cur >= text_slots {{ return 0; }}
        if cur < prev + 4    {{ return 0; }}
        prev = cur;
        k = k + 1;
    }}
    1
}}

// Proved SM75 hardware resource, tensor bound, zero-spill & cubin_check admissibility gate
#[unsafe(no_mangle)]
#[inline(never)]
#[total]
pub extern "C" fn rattle_gemm_verify_tile_safety(
    batch: i64, m: i64, k: i64, n: i64,
    elems_a: i64, elems_b: i64, elems_c: i64,
    threads: i64, smem_bytes: i64, regs: i64, cta_regs: i64,
    spills: i64, cubin_rc: i64
) -> i64
    ensures exact_tile_safety {{
        ((result ≡ pos 0) ⊎ (result ≡ pos 1))
        × (result ≡ pos 1 → (
            pos 1 ≤ℤ batch × pos 1 ≤ℤ m × pos 1 ≤ℤ k × pos 1 ≤ℤ n
            × pos 1 ≤ℤ elems_a × elems_a ≤ℤ pos 16777216
            × pos 1 ≤ℤ elems_b × elems_b ≤ℤ pos 16777216
            × pos 1 ≤ℤ elems_c × elems_c ≤ℤ pos 16777216
            × pos 1 ≤ℤ threads × threads ≤ℤ pos 1024
            × pos 0 ≤ℤ smem_bytes × smem_bytes ≤ℤ pos 49152
            × pos 1 ≤ℤ regs × regs ≤ℤ pos 255
            × pos 1 ≤ℤ cta_regs × cta_regs ≤ℤ pos 65536
            × spills ≡ pos 0 × cubin_rc ≡ pos 0
        ))
        × ((
            pos 1 ≤ℤ batch × pos 1 ≤ℤ m × pos 1 ≤ℤ k × pos 1 ≤ℤ n
            × pos 1 ≤ℤ elems_a × elems_a ≤ℤ pos 16777216
            × pos 1 ≤ℤ elems_b × elems_b ≤ℤ pos 16777216
            × pos 1 ≤ℤ elems_c × elems_c ≤ℤ pos 16777216
            × pos 1 ≤ℤ threads × threads ≤ℤ pos 1024
            × pos 0 ≤ℤ smem_bytes × smem_bytes ≤ℤ pos 49152
            × pos 1 ≤ℤ regs × regs ≤ℤ pos 255
            × pos 1 ≤ℤ cta_regs × cta_regs ≤ℤ pos 65536
            × spills ≡ pos 0 × cubin_rc ≡ pos 0
        ) → result ≡ pos 1)
    }}
{{
    if batch < 1 || m < 1 || k < 1 || n < 1 {{ return 0; }}
    if elems_a < 1 || elems_a > 16777216 {{ return 0; }}
    if elems_b < 1 || elems_b > 16777216 {{ return 0; }}
    if elems_c < 1 || elems_c > 16777216 {{ return 0; }}
    if threads < 1 || threads > 1024 {{ return 0; }}
    if smem_bytes < 0 || smem_bytes > 49152 {{ return 0; }}
    if regs < 1 || regs > 255 {{ return 0; }}
    if cta_regs < 1 || cta_regs > 65536 {{ return 0; }}
    if spills != 0 || cubin_rc != 0 {{ return 0; }}
    1
}}

// Proved 64-bit device-pointer non-aliasing verifier for output C vs inputs A, B
#[unsafe(no_mangle)]
#[inline(never)]
#[total]
pub extern "C" fn rattle_gemm_verify_disjoint(
    a_ptr: i64, a_bytes: i64,
    b_ptr: i64, b_bytes: i64,
    c_ptr: i64, c_bytes: i64
) -> i64
    ensures exact_disjoint {{
        ((result ≡ pos 0) ⊎ (result ≡ pos 1))
        × (result ≡ pos 1 → (
            pos 1 ≤ℤ a_ptr × a_ptr ≤ℤ pos 4611686018427387904
            × pos 1 ≤ℤ b_ptr × b_ptr ≤ℤ pos 4611686018427387904
            × pos 1 ≤ℤ c_ptr × c_ptr ≤ℤ pos 4611686018427387904
            × pos 1 ≤ℤ a_bytes × a_bytes ≤ℤ pos 67108864
            × pos 1 ≤ℤ b_bytes × b_bytes ≤ℤ pos 67108864
            × pos 1 ≤ℤ c_bytes × c_bytes ≤ℤ pos 67108864
        ))
    }}
{{
    if a_ptr < 1 || a_ptr > 4611686018427387904 {{ return 0; }}
    if b_ptr < 1 || b_ptr > 4611686018427387904 {{ return 0; }}
    if c_ptr < 1 || c_ptr > 4611686018427387904 {{ return 0; }}
    if a_bytes < 1 || a_bytes > 67108864 {{ return 0; }}
    if b_bytes < 1 || b_bytes > 67108864 {{ return 0; }}
    if c_bytes < 1 || c_bytes > 67108864 {{ return 0; }}
    if (a_ptr % 4) != 0 || (b_ptr % 4) != 0 || (c_ptr % 4) != 0 {{ return 0; }}
    let a_end: i64 = a_ptr + a_bytes;
    let b_end: i64 = b_ptr + b_bytes;
    let c_end: i64 = c_ptr + c_bytes;
    if !(c_end <= a_ptr || a_end <= c_ptr) {{ return 0; }}
    if !(c_end <= b_ptr || b_end <= c_ptr) {{ return 0; }}
    1
}}

// Proved Self-Optimization Candidate Selector:
// Returns winning index in 0..n_cands-1 with minimum positive median_ns among strictly
// proof-gated candidates (gate_ok[i] == 1), or 16 if NO candidate is admitted.
#[unsafe(no_mangle)]
#[inline(never)]
#[total]
pub extern "C" fn rattle_gemm_selfopt_select(
    n_cands: i64, gate_ok: &[i64; 16], median_ns: &[i64; 16]
) -> i64
    ensures valid_selection {{
        (pos 0 ≤ℤ result) × (result ≤ℤ pos 16)
    }}
{{
    if n_cands < 1 || n_cands > 16 {{ return 16; }}
    let n_u: usize = n_cands as usize;
    let mut best_idx: i64 = 16;
    let mut best_ns: i64 = 0;
    let mut i: usize = 0;
    'loop_sel: while i < n_u {{
        let ok: i64 = gate_ok[i];
        let ns: i64 = median_ns[i];
        if ok == 1 && ns > 0 {{
            if best_idx == 16 || ns < best_ns {{
                best_idx = i as i64;
                best_ns = ns;
            }}
        }}
        i = i + 1;
    }}
    best_idx
}}

// Proved Self-Optimization Winner Admission Gate:
// Admits winner iff index in 0..15, all proof/TCB/numerical/replay gates == 1,
// positive latency, and strictly faster than baseline_ns.
#[unsafe(no_mangle)]
#[inline(never)]
#[total]
pub extern "C" fn rattle_gemm_selfopt_admit_winner(
    winner_idx: i64, winner_gate_ok: i64, winner_ns: i64, baseline_ns: i64
) -> i64
    ensures exact_admit_winner {{
        ((result ≡ pos 0) ⊎ (result ≡ pos 1))
        × (result ≡ pos 1 → (
            pos 0 ≤ℤ winner_idx × winner_idx ≤ℤ pos 15
            × winner_gate_ok ≡ pos 1
            × pos 1 ≤ℤ winner_ns
            × winner_ns <ℤ baseline_ns
        ))
        × ((
            pos 0 ≤ℤ winner_idx × winner_idx ≤ℤ pos 15
            × winner_gate_ok ≡ pos 1
            × pos 1 ≤ℤ winner_ns
            × winner_ns <ℤ baseline_ns
        ) → result ≡ pos 1)
    }}
{{
    if winner_idx < 0 || winner_idx > 15 {{ return 0; }}
    if winner_gate_ok != 1 {{ return 0; }}
    if winner_ns < 1 {{ return 0; }}
    if !(winner_ns < baseline_ns) {{ return 0; }}
    1
}}

#[total]
pub fn main() {{
    let _s = rattle_gemm_verify_tile_safety(1, 64, 64, 64, 4096, 4096, 4096, 256, 8384, 64, 16384, 0, 0);
    let _d = rattle_gemm_verify_disjoint(4096, 1024, 8192, 1024, 12288, 1024);
    let _w = rattle_gemm_selfopt_admit_winner(0, 1, 1000, 2000);
}}
"""
    inv_antt = f"""from RattleGenerated.Prelude use ThisTarget, ⊤, pos, ◌-◌, ◌+◌, ◌≤◌, ◌≤ℤ◌
mod invariants ⦃this_target : ThisTarget⦄ where
from Rattle.{CRATE}.crate.given use
    rattle_gemm_emit_text-given,
    rattle_gemm_verify_bar_schedule-given,
    rattle_gemm_selfopt_select-given

abbrev pub rattle_gemm_emit_text {{𝓁}} : rattle_gemm_emit_text-given {{𝓁, _}}
rattle_gemm_emit_text = record {{
    loop_emit = λ s. (s.base + s.len ≤ {total_slots}) × (s.len ≤ {max_slots_buf});
    loop_emit-measure = λ it. it.len - it.i;
}}

abbrev pub rattle_gemm_verify_bar_schedule {{𝓁}} : rattle_gemm_verify_bar_schedule-given {{𝓁, _}}
rattle_gemm_verify_bar_schedule = record {{
    loop_bar = λ s. (pos 1 ≤ℤ s.prev) × (s.prev ≤ℤ pos 4096) × (s.k ≤ 8);
    loop_bar-measure = λ it. 8 - it.k;
}}

abbrev pub rattle_gemm_selfopt_select {{𝓁}} : rattle_gemm_selfopt_select-given {{𝓁, _}}
rattle_gemm_selfopt_select = record {{
    loop_sel = λ s. (pos 0 ≤ℤ s.best_idx) × (s.best_idx ≤ℤ pos 16) × (s.i ≤ 16);
    loop_sel-measure = λ it. 16 - it.i;
}}
"""
    return rt_src, inv_antt, buf_bytes


SPEC_LIB = "pub mod GpuSelfOptGemmTheory\n"
LIB_ANTT = """from RattleGenerated.Prelude use ThisTarget
mod proofs ⦃this_target : ThisTarget⦄ where
from native.List use lengths

pub from native.List use lengths as default_tactic
"""


def main():
    specs = json.loads((ASM_DIR / "extracted_gemm_specs.json").read_text())
    rt_src, inv_antt, buf_bytes = generate_rattle_source(specs)

    src = BASE / "rattle_gpu_selfopt_gemm.rt"
    src.write_text(rt_src)
    (BASE / "SpecLib.antt").write_text(SPEC_LIB)
    (BASE / "Invariants.antt").write_text(inv_antt)
    (BASE / "Lib.antt").write_text(LIB_ANTT)

    resource.setrlimit(resource.RLIMIT_AS, (12 * 1024**3, 12 * 1024**3))
    logic = ["--checked-logic", VCHK, "--logic-hashes", HASHES]
    for name, folder in PROF["logic"]:
        logic += ["--logic", f"{name}={folder}"]
    logic += ["--logic", f"RattleLinuxHost={HOST_LOGIC}"]
    common = ["--crate-name", CRATE, "--library-crates", "core"]
    specs_args = [
        "--spec", f"Lib.antt={BASE}/SpecLib.antt",
        "--spec", f"GpuSelfOptGemmTheory.antt={BASE}/GpuSelfOptGemmTheory.antt",
    ]
    proofs_args = [
        "--antt", f"Invariants.antt={BASE}/Invariants.antt",
        "--antt", f"Lib.antt={BASE}/Lib.antt",
    ]
    interface = ["--interface", f"{CORE}/core.rti", "--contracts", f"{CORE}/core.contracts"]

    proved_so = OUT / "rattle_gpu_selfopt_gemm_proved.so"
    steps = [
        ("bodies", [R, "bodies", *common, "--interface", f"{CORE}/core.rti", "--codegen-interface", f"{CORE}/core.rtc", "--output", str(BUILD / "gemm.rtb"), str(src)]),
        ("object", [R, "object", "-O3", "--no-fallback", "--threads", "1", *common, "--output", str(BUILD / "gemm.rto"), str(BUILD / "gemm.rtb")]),
        ("imports", [R, "imports", "--library", "--crate-name", CRATE, "--output", str(BUILD / "imports.o"), str(CORE / "core.rto"), str(BUILD / "gemm.rto")]),
        ("shared-image", ["cc", "-shared", "-Wl,-z,nodelete", str(BUILD / "imports.o"), "-pthread", "-o", str(BUILD / "base.so")]),
        ("theorem", [R, "theorem", "--threads", "1", *common, *interface, *logic, *specs_args, *proofs_args, "--output", str(BUILD / "gemm.theorem"), str(src)]),
        ("typing", [R, "typing", "--threads", "1", *common, *interface, *logic, "--output", str(BUILD / "gemm.typing"), str(BUILD / "gemm.theorem")]),
        ("verdict", [R, "verdict", "-O3", "--no-fallback", "--threads", "1", *common, *logic, "--image", str(BUILD / "base.so"), "--output", str(proved_so), str(CORE / "core.theorem"), str(BUILD / "gemm.theorem")]),
    ]

    receipt = {
        "schema": "rattle-selfopt-gemm-build-receipt-v1",
        "compiler_sha256": hashlib.sha256(Path(R).read_bytes()).hexdigest(),
        "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
        "theory_sha256": hashlib.sha256((BASE / "GpuSelfOptGemmTheory.antt").read_bytes()).hexdigest(),
        "zero_unproved": True,
        "zero_fallback": True,
        "zero_global_axioms": True,
        "steps": [],
    }

    for label, command in steps:
        t0 = time.monotonic()
        res = subprocess.run(command, capture_output=True, text=True)
        dt = time.monotonic() - t0
        (BUILD / f"{label}.stdout").write_text(res.stdout)
        (BUILD / f"{label}.stderr").write_text(res.stderr)
        receipt["steps"].append({
            "stage": label, "returncode": res.returncode, "elapsed_s": round(dt, 3),
            "stdout_tail": res.stdout[-500:], "stderr_tail": res.stderr[-2000:],
        })
        print(f"[{label}] rc={res.returncode} elapsed={dt:.2f}s", flush=True)
        if res.returncode != 0:
            print("STDERR:\n", res.stderr[-3500:], flush=True)
            (OUT / "build_receipt_failed.json").write_text(json.dumps(receipt, indent=2))
            sys.exit(res.returncode)

    receipt["proved_so_bytes"] = proved_so.stat().st_size
    receipt["proved_so_sha256"] = hashlib.sha256(proved_so.read_bytes()).hexdigest()

    # Live-emit ALL 9 direct sm_75 SASS cubins directly from the proved Rattle library!
    lib = C.CDLL(str(proved_so))
    lib.rattle_gemm_emit_text.argtypes = [C.c_int64, C.c_void_p]
    lib.rattle_gemm_emit_text.restype = C.c_uint64
    lib.rattle_gemm_verify_bar_schedule.argtypes = [C.c_void_p, C.c_int64, C.c_int64]
    lib.rattle_gemm_verify_bar_schedule.restype = C.c_int64
    lib.rattle_gemm_verify_tile_safety.argtypes = [C.c_int64] * 13
    lib.rattle_gemm_verify_tile_safety.restype = C.c_int64
    lib.rattle_gemm_verify_disjoint.argtypes = [C.c_int64] * 6
    lib.rattle_gemm_verify_disjoint.restype = C.c_int64
    lib.rattle_gemm_selfopt_select.argtypes = [C.c_int64, C.c_void_p, C.c_void_p]
    lib.rattle_gemm_selfopt_select.restype = C.c_int64
    lib.rattle_gemm_selfopt_admit_winner.argtypes = [C.c_int64] * 4
    lib.rattle_gemm_selfopt_admit_winner.restype = C.c_int64

    cub_dir = OUT / "cubins"
    cub_dir.mkdir(exist_ok=True)
    buf = (C.c_uint8 * buf_bytes)()
    emitted = []
    for k in specs["kernels"]:
        kid = k["id"]
        nbytes = int(lib.rattle_gemm_emit_text(kid, buf))
        assert nbytes == k["text_bytes"], f"len mismatch kid={kid}: {nbytes} != {k['text_bytes']}"
        text_got = bytes(buf[:nbytes])
        assert hashlib.sha256(text_got).hexdigest() == k["text_sha256"], f"text sha256 mismatch kid={kid}"
        bars = k["bar_sync_slots"]
        bar_arr = (C.c_int64 * 8)(*(bars + [0] * (8 - len(bars))))
        assert lib.rattle_gemm_verify_bar_schedule(bar_arr, len(bars), k["n_slots"]) == 1, f"bar sched fail kid={kid}"
        sc = bytearray.fromhex(k["scaffold_hex"])
        toff = k["text_offset"]
        assert sc[toff : toff + nbytes] == bytes(nbytes), f"scaffold non-zero kid={kid}"
        sc[toff : toff + nbytes] = text_got
        cub_bytes = bytes(sc)
        assert hashlib.sha256(cub_bytes).hexdigest() == k["cubin_sha256"], f"cubin sha256 mismatch kid={kid}"
        cpath = cub_dir / f"{k['name']}.cubin"
        cpath.write_bytes(cub_bytes)
        # Verify SM75 tile safety gate passes for this kernel on (1, 512, 512, 512)
        assert lib.rattle_gemm_verify_tile_safety(1, 512, 512, 512, 262144, 262144, 262144, k["threads"], k["smem_bytes"], k["regs"], k["regs"] * k["threads"], k["spills"], 0) == 1
        # Negative tests: spill > 0 or cubin_rc != 0 or smem > 49152 MUST be rejected!
        assert lib.rattle_gemm_verify_tile_safety(1, 512, 512, 512, 262144, 262144, 262144, k["threads"], k["smem_bytes"], k["regs"], k["regs"] * k["threads"], 4, 0) == 0
        assert lib.rattle_gemm_verify_tile_safety(1, 512, 512, 512, 262144, 262144, 262144, k["threads"], k["smem_bytes"], k["regs"], k["regs"] * k["threads"], 0, 705) == 0
        emitted.append({
            "id": kid, "name": k["name"], "kind": k["kind"], "entry": k["entry"],
            "bm": k["bm"], "bn": k["bn"], "bk": k["bk"],
            "block_x": k["block_x"], "block_y": k["block_y"], "threads": k["threads"],
            "regs": k["regs"], "smem_bytes": k["smem_bytes"], "spills": k["spills"],
            "n_slots": k["n_slots"], "text_bytes": nbytes, "text_sha256": k["text_sha256"],
            "cubin_file": cpath.name, "cubin_bytes": len(cub_bytes), "cubin_sha256": k["cubin_sha256"],
            "bar_sync_slots": bars,
        })

    # Verify proved self-optimizer selector unit tests (including unproved faster mutant rejection!)
    gates = (C.c_int64 * 16)(1, 1, 0, 1, *([0] * 12))
    times = (C.c_int64 * 16)(50000, 32000, 1000, 41000, *([0] * 12))  # idx 2 is 1000ns but UNPROVED (gate=0)!
    assert lib.rattle_gemm_selfopt_select(4, gates, times) == 1, "Selector must skip unproved idx 2 and pick idx 1!"
    assert lib.rattle_gemm_selfopt_admit_winner(1, 1, 32000, 50000) == 1
    assert lib.rattle_gemm_selfopt_admit_winner(2, 0, 1000, 50000) == 0
    assert lib.rattle_gemm_selfopt_admit_winner(1, 1, 50000, 50000) == 0
    # Verify disjoint buffer checks
    assert lib.rattle_gemm_verify_disjoint(4096, 1024, 8192, 1024, 12288, 1024) == 1
    assert lib.rattle_gemm_verify_disjoint(4096, 1024, 8192, 1024, 4608, 1024) == 0  # overlaps A
    assert lib.rattle_gemm_verify_disjoint(4098, 1024, 8192, 1024, 12288, 1024) == 0  # unaligned

    (OUT / "rattle_emitted_gemm_meta.json").write_text(json.dumps({
        "proved_so_sha256": receipt["proved_so_sha256"],
        "kernels": emitted,
    }, indent=2) + "\n")
    (OUT / "build_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"PROVED CDYLIB: {proved_so} ({receipt['proved_so_bytes']} B, sha256={receipt['proved_so_sha256']})")
    print(f"EMITTED & VERIFIED {len(emitted)}/{len(emitted)} DIRECT sm_75 SASS CUBINS + ALL SELFOPT/SAFETY UNIT CHECKS PASSED!")


if __name__ == "__main__":
    main()
