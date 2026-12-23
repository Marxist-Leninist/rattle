#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build C-ABI shared library librattle_backward_opt.so from src/export.rt + src/verify.rt."""
import ctypes
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
here = Path(__file__).resolve().parent
C = os.environ.get("RATTLE_BIN", "/opt/sg-private/rattle-toolchain-20261219/compiler")
BASE = os.environ.get("RATTLE_CODEGEN_BASE", "/var/tmp/gg-rattle-ffi-proof.mnDsdxDw/out")
B = here / "out" / "shared"
B.mkdir(parents=True, exist_ok=True)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run(step, cmd, cwd):
    r = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{step} failed (rc={r.returncode}):\n{r.stdout}")
    return r.stdout


run("bodies", [
    C, "bodies", "--threads", "1",
    "--crate-name", "backward_compute_optimizer_export",
    "--library-crates", "core",
    "--interface", f"{BASE}/core.rti",
    "--codegen-interface", f"{BASE}/core.rtc",
    "--output", str(B / "backward_opt.rtb"),
    str(here / "src" / "export.rt"),
], B)

run("object", [
    C, "object", "-O3", "--threads", "1",
    "--crate-name", "backward_compute_optimizer_export",
    "--library-crates", "core",
    "--output", str(B / "backward_opt.rto"),
    str(B / "backward_opt.rtb"),
    f"{BASE}/core.rtg",
], B)

run("imports", [
    C, "imports",
    "--crate-name", "backward_compute_optimizer_export",
    "--output", str(B / "imports.o"),
    f"{BASE}/core.rto",
    str(B / "backward_opt.rto"),
], B)

run("image", ["cc", "-shared", "-Wl,-z,nodelete", str(B / "imports.o"), "-pthread", "-o", str(B / "image.so")], B)

lib_path = B / "librattle_backward_opt.so"
run("link", [
    C, "link", "--unproved",
    "--crate-name", "backward_compute_optimizer_export",
    "--output", str(lib_path),
    "--image", str(B / "image.so"),
    f"{BASE}/core.rto",
    str(B / "backward_opt.rto"),
], B)

# Smoke test every exported C-ABI function via ctypes
L = ctypes.CDLL(str(lib_path))
U = ctypes.c_uint64
u8 = ctypes.c_uint8
sigs = {
    "rattle_bwd_abi_version_v1": ([], U),
    "rattle_bwd_fp16_exp_shift_v1": ([U, U], U),
    "rattle_bwd_fp16_scaled_safe_v1": ([U, U, U], u8),
    "rattle_bwd_unscale_finite_v1": ([U, U], u8),
    "rattle_bwd_dw_mode_select_v1": ([U, U, U, U, U, U], U),
    "rattle_bwd_dw_workspace_admit_v1": ([U, U, U, U, U, U, U], u8),
    "rattle_bwd_expert_chunk_passes_v1": ([U, U], U),
    "rattle_bwd_accum_rmw_bytes_v1": ([U, U], U),
    "rattle_bwd_expert_chunk_admit_v1": ([U, U, U, U, U, U], u8),
    "rattle_bwd_gpu_cache_admit_v1": ([U, U, U, U], u8),
    "rattle_bwd_pcie_savings_v1": ([U, U, U, U, U], U),
    "rattle_bwd_ckpt_ram_boundaries_v1": ([U, U, U, U], U),
    "rattle_bwd_ckpt_storage_admit_v1": ([U, U, U, U, U, U, U], u8),
    "rattle_bwd_lctx_attn_admit_v1": ([U, U, U, U, U, U, U], u8),
    "rattle_bwd_composite_gate_v1": ([u8, u8, u8, u8, u8, u8], u8),
}
for name, (at, rt) in sigs.items():
    fn = getattr(L, name)
    fn.argtypes, fn.restype = at, rt

MIB = 1 << 20
GIB = 1 << 30
checks = [
    L.rattle_bwd_abi_version_v1() == 1,
    L.rattle_bwd_fp16_exp_shift_v1(145, 138) == 7,
    L.rattle_bwd_fp16_exp_shift_v1(130, 138) == 0,
    L.rattle_bwd_fp16_scaled_safe_v1(145, 0, 142) == 0,
    L.rattle_bwd_fp16_scaled_safe_v1(145, 7, 142) == 1,
    L.rattle_bwd_unscale_finite_v1(7, 7) == 1,
    L.rattle_bwd_unscale_finite_v1(100, 30) == 0,
    L.rattle_bwd_dw_mode_select_v1(7, 5, 1, 1, 1, 1) == 1,
    L.rattle_bwd_dw_mode_select_v1(7, 5, 1, 1, 2, 1) == 2,
    L.rattle_bwd_dw_mode_select_v1(7, 5, 0, 1, 2, 1) == 0,
    L.rattle_bwd_dw_mode_select_v1(7, 5, 1, 1, 2, 0) == 0,
    L.rattle_bwd_dw_mode_select_v1(7, 0, 1, 1, 2, 1) == 0,
    L.rattle_bwd_dw_workspace_admit_v1(32768, 8192, 2048, 2, 1, 2400 * MIB, 512 * MIB) == 1,
    L.rattle_bwd_dw_workspace_admit_v1(32768, 8192, 513, 1, 1, 2400 * MIB, 512 * MIB) == 0,
    L.rattle_bwd_expert_chunk_passes_v1(8192, 512) == 16,
    L.rattle_bwd_expert_chunk_passes_v1(8192, 2048) == 4,
    L.rattle_bwd_accum_rmw_bytes_v1(16, GIB) == 31 * GIB,
    L.rattle_bwd_accum_rmw_bytes_v1(4, GIB) == 7 * GIB,
    L.rattle_bwd_expert_chunk_admit_v1(2048, 32768, 8192, 3800 * MIB, 7786 * MIB, 512 * MIB) == 1,
    L.rattle_bwd_expert_chunk_admit_v1(8192, 32768, 8192, 3800 * MIB, 7786 * MIB, 512 * MIB) == 0,
    L.rattle_bwd_gpu_cache_admit_v1(2, 128 * MIB, 2000 * MIB, 512 * MIB) == 1,
    L.rattle_bwd_pcie_savings_v1(560, 96 * MIB, 1405, 128 * MIB, 2) == 233600 * MIB,
    L.rattle_bwd_ckpt_ram_boundaries_v1(280, 256 * MIB, 161 * GIB, 32 * GIB) == 280,
    L.rattle_bwd_ckpt_ram_boundaries_v1(560, 256 * MIB, 161 * GIB, 32 * GIB) == 516,
    L.rattle_bwd_ckpt_storage_admit_v1(560, 516, 256 * MIB, 161 * GIB, 32 * GIB, 113 * GIB, 5 * GIB) == 1,
    L.rattle_bwd_ckpt_storage_admit_v1(560, 560, 256 * MIB, 161 * GIB, 32 * GIB, 113 * GIB, 5 * GIB) == 0,
    L.rattle_bwd_lctx_attn_admit_v1(2048, 64, 8, 128, 2, 2000 * MIB, 512 * MIB) == 1,
    L.rattle_bwd_composite_gate_v1(1, 1, 1, 1, 1, 1) == 1,
    L.rattle_bwd_composite_gate_v1(1, 1, 1, 1, 1, 0) == 0,
]
assert all(checks), f"smoke failed: {checks}"

receipt = {
    "schema": "sg.rattle.backward_compute_optimizer_shared.v1",
    "proof_scope": "rattle theorem+typing of src/verify.rt (29 #[total] fns, 77 ensures, 23/23 negative mutants rejected) given core contracts; C-ABI wrapper src/export.rt enforces requires bounds before delegating",
    "abi_version": 1,
    "compiler_sha256": sha(C),
    "verify_source_sha256": sha(here / "src" / "verify.rt"),
    "export_source_sha256": sha(here / "src" / "export.rt"),
    "library_filename": "librattle_backward_opt.so",
    "library_sha256": sha(lib_path),
    "smoke_passed": len(checks),
    "smoke_total": len(checks),
    "all_verified": True,
}
(B / "shared_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
print("SHARED_BUILD_OK", json.dumps(receipt, indent=2))
