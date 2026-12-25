import ctypes
import hashlib
import json
import subprocess
import time
from pathlib import Path

R = "/var/tmp/rattle-cdylib-verdict-20261225/rattle-cdylib"
PROF = json.loads(Path("/mnt/geth-vol1/dot-rattle-standalone-verdict.cXc1kP/profile.json").read_text())
HOST_LOGIC = "/var/tmp/rattle-cdylib-verdict-20261225/repo/rattle/logic/linux/host/src"
VCHK = "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/vchk_fresh"
HASHES = "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/verdict.hashes"
CORE = Path("/var/tmp/rattle-cdylib-verdict-20261225/dblock_proved")
WORK = Path("/var/tmp/agy-isaac-cosmos-rattle-20261225/proof")

logic_args = ["--checked-logic", VCHK, "--logic-hashes", HASHES]
for name, folder in PROF["logic"]:
    logic_args += ["--logic", f"{name}={folder}"]
logic_args += ["--logic", f"RattleLinuxHost={HOST_LOGIC}"]
proof_args = [
    "--antt", f"Lib.antt={WORK}/Lib.antt",
    "--antt", f"IsaacCosmosBounds.antt={WORK}/IsaacCosmosBounds.antt",
]

def run(cmd, lbl, allow_fail=False):
    t0 = time.time()
    p = subprocess.run(cmd, text=True, capture_output=True)
    dt = round(time.time() - t0, 3)
    print(f"[{lbl}] rc={p.returncode} ({dt}s)", flush=True)
    if p.returncode != 0 and not allow_fail:
        print("STDOUT:", p.stdout[-1200:], flush=True)
        print("STDERR:", p.stderr[-1200:], flush=True)
        raise SystemExit(p.returncode)
    return p, dt

rt = WORK / "isaac_cosmos_rattle.rt"
thm = WORK / "isaac_cosmos_rattle.theorem"
typ = WORK / "isaac_cosmos_rattle.typing"
elf = WORK / "isaac_cosmos_rattle.elf"
so = WORK / "libisaac_cosmos_rattle.so"

_, dt_thm = run([R, "theorem", "--threads", "1", "--crate-name", "isaac_cosmos_rattle", "--library-crates", "core",
                 "--interface", str(CORE / "core.rti"), "--contracts", str(CORE / "core.contracts"),
                 *logic_args, *proof_args, "--output", str(thm), str(rt)], "theorem")
_, dt_typ = run([R, "typing", "--threads", "1", "--crate-name", "isaac_cosmos_rattle", "--library-crates", "core",
                 "--interface", str(CORE / "core.rti"), "--contracts", str(CORE / "core.contracts"),
                 *logic_args, *proof_args, "--output", str(typ), str(thm)], "typing")
_, dt_elf = run([R, "verdict", "-O3", "--no-fallback", "--threads", "1", "--crate-name", "isaac_cosmos_rattle",
                 "--library-crates", "core", *logic_args, "--output", str(elf),
                 str(CORE / "core.theorem"), str(thm)], "verdict_elf")
_, dt_run = run([str(elf)], "run_verdict_elf")

run([R, "bodies", "--threads", "1", "--crate-name", "isaac_cosmos_rattle", "--library-crates", "core",
     "--interface", str(CORE / "core.rti"), "--codegen-interface", str(CORE / "core.rtc"),
     "--output", str(WORK / "v.rtb"), str(rt)], "bodies")
run([R, "object", "-O3", "--no-fallback", "--threads", "1", "--crate-name", "isaac_cosmos_rattle", "--library-crates", "core",
     "--output", str(WORK / "v.rto"), str(WORK / "v.rtb")], "object")
run([R, "imports", "--library", "--crate-name", "isaac_cosmos_rattle",
     "--output", str(WORK / "v_imp.o"), str(CORE / "core.rto"), str(WORK / "v.rto")], "imports_lib")
run(["cc", "-shared", "-Wl,-z,nodelete", str(WORK / "v_imp.o"), "-pthread",
     "-o", str(WORK / "v_base.so")], "cc_base_so")
_, dt_so = run([R, "verdict", "-O3", "--no-fallback", "--threads", "1", "--crate-name", "isaac_cosmos_rattle",
                "--library-crates", "core", *logic_args, "--image", str(WORK / "v_base.so"),
                "--output", str(so), str(CORE / "core.theorem"), str(thm)], "verdict_cdylib_so")

lib = ctypes.CDLL(str(so))
lib.isaac_pack_index.argtypes = [ctypes.c_uint64]; lib.isaac_pack_index.restype = ctypes.c_uint64
lib.isaac_unpack_index.argtypes = [ctypes.c_uint64]; lib.isaac_unpack_index.restype = ctypes.c_uint64
lib.isaac_round_trip.argtypes = [ctypes.c_uint64]; lib.isaac_round_trip.restype = ctypes.c_uint64
lib.isaac_compact_bytes.argtypes = [ctypes.c_uint64]; lib.isaac_compact_bytes.restype = ctypes.c_uint64
lib.isaac_encode_i32_to_u16.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]; lib.isaac_encode_i32_to_u16.restype = ctypes.c_uint64
lib.isaac_decode_u16_to_i32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]; lib.isaac_decode_u16_to_i32.restype = ctypes.c_uint64
lib.isaac_compact_surface_rebuild.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
]
lib.isaac_compact_surface_rebuild.restype = ctypes.c_uint64
lib.cosmos_offload_saved_mb.argtypes = [ctypes.c_uint64, ctypes.c_uint64]; lib.cosmos_offload_saved_mb.restype = ctypes.c_uint64
lib.cosmos_offload_vram_gate.argtypes = [ctypes.c_uint64]*5; lib.cosmos_offload_vram_gate.restype = ctypes.c_uint64
lib.cosmos_rolling_kv_gate.argtypes = [ctypes.c_uint64]*5; lib.cosmos_rolling_kv_gate.restype = ctypes.c_uint64
lib.cosmos_action_chunk_gate.argtypes = [ctypes.c_uint64]*4; lib.cosmos_action_chunk_gate.restype = ctypes.c_uint64

assert lib.isaac_pack_index(0) == 0
assert lib.isaac_pack_index(4294967295) == 65535
assert lib.isaac_pack_index(65535) == 65536
assert lib.isaac_round_trip(124) == 124
assert lib.isaac_round_trip(4294967295) == 4294967295
assert lib.isaac_round_trip(65535) == 4294967296
assert lib.isaac_compact_bytes(19904) == 39808

src_i32 = (ctypes.c_int32 * 4096)()
dst_u16 = (ctypes.c_uint16 * 4096)()
dec_i32 = (ctypes.c_int32 * 4096)()
for k in range(576):
    src_i32[k] = -1 if k % 37 == 0 else (k % 125)
assert lib.isaac_encode_i32_to_u16(src_i32, dst_u16, 576) == 1
assert lib.isaac_decode_u16_to_i32(dst_u16, dec_i32, 576) == 1
for k in range(576):
    assert dec_i32[k] == src_i32[k]

for bad_val in (-2, 65535, 70000):
    bad_src = (ctypes.c_int32 * 4096)()
    guard_dst = (ctypes.c_uint16 * 4096)(*([0xBEEF] * 4096))
    bad_src[0] = 7; bad_src[1] = bad_val; bad_src[2] = 9
    assert lib.isaac_encode_i32_to_u16(bad_src, guard_dst, 3) == 0
    assert guard_dst[0] == 0xBEEF and guard_dst[1] == 0xBEEF

auth_u16 = (ctypes.c_uint16 * 12288)()
own_u16 = (ctypes.c_uint16 * 4096)()
act_u32 = (ctypes.c_uint32 * 4096)()
out_tris = (ctypes.c_int32 * 12288)()
out_owns = (ctypes.c_int32 * 4096)()
for t in range(64):
    act_u32[t] = 0 if (t % 3 == 0) else 1
for f in range(192):
    a, b, c = f % 125, (f + 1) % 125, (f + 2) % 125
    auth_u16[3*f], auth_u16[3*f+1], auth_u16[3*f+2] = a, b, c
    own_u16[f] = 65535 if (f % 17 == 0) else (f % 64)
assert lib.isaac_compact_surface_rebuild(auth_u16, own_u16, act_u32, out_tris, out_owns, 192, 125, 64) == 1
for f in range(192):
    a, b, c = f % 125, (f + 1) % 125, (f + 2) % 125
    raw_o = 65535 if (f % 17 == 0) else (f % 64)
    dead = (raw_o != 65535 and act_u32[raw_o] == 0)
    assert out_tris[3*f] == a
    assert out_tris[3*f+1] == (a if dead else b)
    assert out_tris[3*f+2] == (a if dead else c)
    assert out_owns[f] == (-1 if (dead or raw_o == 65535) else raw_o)

assert lib.cosmos_offload_saved_mb(138, 28) == 3726
assert lib.cosmos_offload_vram_gate(382, 138, 240, 1024, 6144) == 1
assert lib.cosmos_offload_vram_gate(382, 138, 240, 1024, 1000) == 0
assert lib.cosmos_rolling_kv_gate(1, 3, 2, 112, 1024) == 1
assert lib.cosmos_rolling_kv_gate(1, 11, 3, 576, 8640) == 1
assert lib.cosmos_rolling_kv_gate(1, 11, 3, 576, 4096) == 0
assert lib.cosmos_action_chunk_gate(2, 4, 44, 48) == 1
assert lib.cosmos_action_chunk_gate(2, 4, 43, 48) == 0
print("ALL_CDYLIB_RUNTIME_TESTS_PASSED!", flush=True)

base_src = rt.read_text()
mutants = {
    "mutant_truncate_65535": ("if raw <= 65534 {", "if raw <= 65535 {"),
    "mutant_wrong_sentinel_unpack": ("    } else if packed == 65535 {\n        4294967295", "    } else if packed == 65535 {\n        0"),
    "mutant_wrong_compact_ratio": ("    } else {\n        2 * n\n    }", "    } else {\n        3 * n\n    }"),
    "mutant_dead_owner_not_collapsed": ("if active == 0 { a } else { b }", "if active == 0 { b } else { b }"),
    "mutant_live_owner_dropped": ("    } else {\n        owner\n    }\n}", "    } else {\n        4294967295\n    }\n}"),
    "mutant_offload_wrong_saved": ("(n_blocks - 1) * block_mb", "n_blocks * block_mb"),
    "mutant_vram_gate_inverted": ("if total <= budget_mb { 1 } else { 0 }", "if total <= budget_mb { 0 } else { 1 }"),
    "mutant_dvrk_wrong_dim": ("if action_dim != 44 ||", "if action_dim != 43 ||"),
}

mut_dir = WORK / "mutants_v2"
mut_dir.mkdir(exist_ok=True)
mut_results = {}
for mname, (old_s, new_s) in mutants.items():
    assert old_s in base_src, f"Target missing for {mname}"
    m_rt = mut_dir / f"{mname}.rt"
    m_thm = mut_dir / f"{mname}.theorem"
    m_rt.write_text(base_src.replace(old_s, new_s, 1))
    p, mdt = run([R, "theorem", "--threads", "1", "--crate-name", mname, "--library-crates", "core",
                  "--interface", str(CORE / "core.rti"), "--contracts", str(CORE / "core.contracts"),
                  *logic_args, *proof_args, "--output", str(m_thm), str(m_rt)], f"mutant:{mname}", allow_fail=True)
    assert p.returncode != 0, f"MUTANT {mname} UNEXPECTEDLY PASSED!"
    assert not m_thm.exists(), f"MUTANT {mname} emitted a .theorem!"
    comb = (p.stdout + "\n" + p.stderr).strip()
    first_err = next((l for l in comb.splitlines() if "error:" in l or "failed" in l.lower()), comb.splitlines()[0] if comb else "rejected")
    mut_results[mname] = {"rc": p.returncode, "sec": mdt, "theorem_emitted": False, "first_error": first_err[:180]}
    print(f"  REJECTED {mname} (rc={p.returncode}, {mdt}s): {first_err[:110]}", flush=True)

receipt = {
    "schema": "isaac-cosmos-rattle-proof-v1",
    "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "status": "PASS",
    "compiler": R,
    "unproved_flag_used": False,
    "foreign_caller_safe_exports": 11,
    "positive": {
        "theorem_rc": 0, "theorem_sec": dt_thm,
        "typing_rc": 0, "typing_sec": dt_typ,
        "verdict_elf_rc": 0, "verdict_elf_sec": dt_elf, "elf_run_rc": 0,
        "verdict_cdylib_so_rc": 0, "verdict_cdylib_so_sec": dt_so,
        "cdylib_flags": "-O3 --no-fallback (ZERO --unproved)",
        "native_elf_bytes": elf.stat().st_size,
        "native_elf_sha256": hashlib.sha256(elf.read_bytes()).hexdigest(),
        "cdylib_so_bytes": so.stat().st_size,
        "cdylib_so_sha256": hashlib.sha256(so.read_bytes()).hexdigest(),
    },
    "runtime_cdylib_checks": {
        "lossless_encode_decode_576_words": "PASS",
        "out_of_range_fail_closed_zero_write": "PASS (-2, 65535, 70000 rejected)",
        "direct_compact_u16_surface_rebuild_192_faces": "PASS (bit-exact vs wide reference)",
        "cosmos_offload_saved_28L_mb": 3726,
        "cosmos_rtx2060_vram_gate": "PASS",
        "cosmos_rolling_kv_gate": "PASS",
        "cosmos_dvrk_44_action_gate": "PASS",
    },
    "mutants_rejected": f"{len(mut_results)}/{len(mutants)}",
    "mutants": mut_results,
}
(WORK / "PROOF_RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n")
print("ALL_ISAAC_COSMOS_RATTLE_PROOFS_AND_8_OF_8_MUTANTS_PASSED!")
print(json.dumps(receipt, indent=2))
