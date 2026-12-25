#!/usr/bin/env python3
"""
Run 11 fail-closed negative mutants on geth covering:
  - Prologue OOB @P0 EXIT & ISETP.GE bounds corruption
  - Hardware SFU MUFU.{EX2,RCP} subop corruption
  - Mode 10 grad-clip 1.0f -> 2.0f immediate corruption
  - Mode 12 loop @!P0 BRA offset & FFMA accumulator register corruption
  - Epilogue STG.E.SYS -> NOP corruption
  - ELF64 EM_CUDA magic corruption
  - SFU positivity precondition weakening & Higham dot-product bound tightening
Every mutant MUST be rejected fail-closed (RC != 0, zero .theorem emitted).
"""
import concurrent.futures, json, pathlib, resource, subprocess, time

try:
    resource.setrlimit(resource.RLIMIT_AS, (12 * 1024**3, 12 * 1024**3))
except Exception:
    pass

R = "/var/tmp/rattle-cdylib-verdict-20261225/rattle-cdylib"
PROF = json.loads(pathlib.Path("/mnt/geth-vol1/dot-rattle-standalone-verdict.cXc1kP/profile.json").read_text())
HOST_LOGIC = "/var/tmp/rattle-cdylib-verdict-20261225/repo/rattle/logic/linux/host/src"
VCHK = "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/vchk_fresh"
HASHES = "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/verdict.hashes"
BASE = pathlib.Path("/var/tmp/rattle-gpu-full-isa-20261225")
CD = BASE / "core_fma"
SRC_DIR = BASE / "src"
ELF_DIR = BASE / "elf_build"
OUT_DIR = BASE / "out"
MUT_DIR = BASE / "mutants"
MUT_DIR.mkdir(parents=True, exist_ok=True)

logic_args = ["--checked-logic", VCHK, "--logic-hashes", HASHES]
for name, folder in PROF["logic"]:
    logic_args += ["--logic", f"{name}={folder}"]
logic_args += ["--logic", f"RattleLinuxHost={HOST_LOGIC}"]

ELF_RT_ORIG = (SRC_DIR / "rattle_gpu_full_isa_elf.rt").read_text()
SFU_ANTT_ORIG = (BASE / "GpuSfuAndDotContracts.antt").read_text()

MUTANTS = [
    ("m1_corrupt_prologue_oob_exit", "rt",
     "imm_word(0x094d, 0, 0, 0),        top_word(0x000fea, 0x0003800000)",
     "imm_word(0x7918, 0, 0, 0),        top_word(0x000fea, 0x0003800000)",
     "Flip prologue @P0 EXIT (0x094d) to NOP (0x7918)"),
    ("m2_corrupt_prologue_bound_cbank", "rt",
     "const_word(0x7a0c, 0, 6, 0x180),  top_word(0x000fd8, 0x0003f06070)",
     "const_word(0x7a0c, 0, 6, 0x178),  top_word(0x000fd8, 0x0003f06070)",
     "Corrupt prologue ISETP.GE bound c[0][0x180] -> c[0][0x178]"),
    ("m3_corrupt_mode4_mufu_ex2_to_lg2", "rt",
     "imm_word(0x7308, 9, 0, 0),        top_word(0x000e24, 0x0000000800)",
     "imm_word(0x7308, 9, 0, 0),        top_word(0x000e24, 0x0000000c00)",
     "Swap Mode 4 MUFU.EX2 (0x800) to MUFU.LG2 (0xc00)"),
    ("m4_corrupt_mode7_mufu_rcp_to_rsq", "rt",
     "imm_word(0x7308, 9, 0, 8),        top_word(0x000e22, 0x0000001000)",
     "imm_word(0x7308, 9, 0, 8),        top_word(0x000e22, 0x0000001400)",
     "Swap Mode 7 MUFU.RCP (0x1000) to MUFU.RSQ (0x1400)"),
    ("m5_corrupt_mode10_clip_imm_to_2f", "rt",
     "imm_word(0x7809, 8, 7, 0x3f800000), top_word(0x000fe2, 0x0003810000)",
     "imm_word(0x7809, 8, 7, 0x40000000), top_word(0x000fe2, 0x0003810000)",
     "Corrupt Mode 10 FMNMX.MIN clip cap 1.0f (0x3f800000) -> 2.0f (0x40000000)"),
    ("m6_corrupt_mode12_loop_bra_target", "rt",
     "imm_word(0x8947, 0, 0, 0xffffff70), top_word(0x000fef, 0x000383ffff)",
     "imm_word(0x8947, 0, 0, 0xffffff80), top_word(0x000fef, 0x000383ffff)",
     "Corrupt Mode 12 @!P0 BRA backward loop offset -0x90 -> -0x80"),
    ("m7_corrupt_mode12_ffma_accum_reg", "rt",
     "imm_word(0x7223, 9, 2, 5),          top_word(0x03ffef, 0x0000000009)",
     "imm_word(0x7223, 9, 2, 5),          top_word(0x03ffef, 0x0000000000)",
     "Corrupt Mode 12 FFMA accumulator rs3=R9 -> rs3=R0"),
    ("m8_corrupt_epilogue_stg_to_nop", "rt",
     "imm_word(0x7386, 0, 6, 9),          top_word(stg_ctrl, 0x000010e900)",
     "imm_word(0x7918, 0, 0, 0),          top_word(stg_ctrl, 0x000010e900)",
     "Corrupt epilogue STG.E.SYS (0x7386) to NOP (0x7918)"),
    ("m9_corrupt_elf64_em_cuda_magic", "rt",
     "    2, 0, 190, 0, 128, 0, 0, 0,",
     "    2, 0, 62, 0, 128, 0, 0, 0,",
     "Corrupt ELF64 e_machine EM_CUDA (190) -> EM_X86_64 (62) in HDR_PART1"),
    ("m10_spec_drop_sfu_positivity", "sfu_antt",
     "    → (1 // 1024 ≤ val (F.add binary32 z b)) × (val (F.add binary32 z b) ≤ nat (2 ^ 21))\n    → let s = F.add binary32 z b in\n      let r = sfu.rsq s in\n      let xa = F.mul binary32 x a in",
     "    → (𝟘 ≤ val (F.add binary32 z b)) × (val (F.add binary32 z b) ≤ nat (2 ^ 21))\n    → let s = F.add binary32 z b in\n      let r = sfu.rsq s in\n      let xa = F.mul binary32 x a in",
     "Weaken Mode 9 MUFU.RSQ positivity precondition 1/1024 <= z+b -> 0 <= z+b"),
    ("m11_spec_bogus_tighter_dot_bound", "sfu_antt",
     "      × Within ℚ_algebra (qnat K * dot_step_err_box) (val res) (dot_exact_Q A x off K b)",
     "      × Within ℚ_algebra dot_step_err_box (val res) (dot_exact_Q A x off K b)",
     "Claim false K-independent 1-step dot-product error bound in thm-fma-dot-higham-bound"),
]

def run_one_mutant(item):
    name, kind, old, new, desc = item
    mdir = MUT_DIR / name
    mdir.mkdir(parents=True, exist_ok=True)
    thm_out = mdir / f"{name}.theorem"
    if thm_out.exists():
        thm_out.unlink()

    if kind == "rt":
        assert old in ELF_RT_ORIG, f"{name}: target snippet not found in ELF .rt!"
        assert ELF_RT_ORIG.count(old) == 1, f"{name}: target snippet not unique ({ELF_RT_ORIG.count(old)})!"
        m_rt = mdir / f"{name}.rt"
        m_rt.write_text(ELF_RT_ORIG.replace(old, new, 1))
        sfu_path = BASE / "GpuSfuAndDotContracts.antt"
    else:
        assert old in SFU_ANTT_ORIG, f"{name}: target snippet not found in GpuSfuAndDotContracts.antt!"
        assert SFU_ANTT_ORIG.count(old) == 1, f"{name}: target snippet not unique!"
        m_rt = BASE / "check_sfu.rt"
        sfu_path = mdir / "GpuSfuAndDotContracts.antt"
        sfu_path.write_text(SFU_ANTT_ORIG.replace(old, new, 1))

    cmd = [
        R, "theorem", "--threads", "1",
        "--crate-name", "rattle_gpu_full_isa_elf",
        "--library-crates", "core",
        "--interface", f"{CD}/core.rti",
        "--contracts", f"{CD}/core.contracts",
        *logic_args,
        "--spec", f"Lib.antt={BASE}/SpecLib.antt",
        "--spec", f"GpuFp32RoundingContracts.antt={BASE}/GpuFp32RoundingContracts.antt",
        "--spec", f"GpuSfuAndDotContracts.antt={sfu_path}",
        "--spec", f"SassFullIsaV2.antt={BASE}/SassFullIsaV2.antt",
    ]
    if kind == "rt":
        cmd += [
            "--antt", f"Invariants.antt={ELF_DIR}/Invariants.antt",
            "--antt", f"Lib.antt={ELF_DIR}/Lib.antt",
        ]
    else:
        cmd += ["--antt", f"Lib.antt={BASE}/CheckFullLib.antt"]
    cmd += ["--output", str(thm_out), str(m_rt)]

    t0 = time.monotonic()
    p = subprocess.run(cmd, capture_output=True, text=True)
    dt = round(time.monotonic() - t0, 2)
    emitted = thm_out.exists()
    combined = (p.stderr + "\n" + p.stdout).strip()
    first_err = next((ln.strip() for ln in combined.splitlines() if "error:" in ln), combined.splitlines()[0] if combined else "")
    ok = (p.returncode != 0) and (not emitted)
    print(f"  [{'REJECTED_OK' if ok else 'UNEXPECTED_PASS'}] {name}: rc={p.returncode}, emitted={emitted}, {dt}s | {first_err[:110]}", flush=True)
    return {
        "name": name,
        "kind": kind,
        "description": desc,
        "rc": p.returncode,
        "theorem_emitted": emitted,
        "fail_closed_rejected": ok,
        "elapsed_s": dt,
        "first_error": first_err[:240],
    }

t_start = time.monotonic()
results = []
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
    for r in ex.map(run_one_mutant, MUTANTS):
        results.append(r)

passed = sum(1 for r in results if r["fail_closed_rejected"])
summary = {
    "total_mutants": len(results),
    "rejected_fail_closed": passed,
    "all_rejected": passed == len(results),
    "total_wall_s": round(time.monotonic() - t_start, 2),
    "mutants": results,
}
(OUT_DIR / "mutant_results.json").write_text(json.dumps(summary, indent=2))
print(f"\n=== MUTANT SUITE COMPLETE: {passed}/{len(results)} REJECTED FAIL-CLOSED ({summary['total_wall_s']}s) ===")
assert summary["all_rejected"], "ONE OR MORE MUTANTS WAS NOT REJECTED!"
