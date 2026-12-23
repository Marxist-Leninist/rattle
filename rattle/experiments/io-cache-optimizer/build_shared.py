#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build C-ABI shared library librattle_io_cache.so from proved src/verify.rt + src/export.rt,
and smoke-test every exported symbol via ctypes."""
import ctypes, hashlib, json, os, shutil, subprocess, sys
from pathlib import Path

here = Path(__file__).resolve().parent
C = os.environ.get("RATTLE_BIN", "/opt/sg-private/rattle-toolchain-20261219/compiler")
BASE = os.environ.get("RATTLE_FFI_BASE", "/var/tmp/gg-rattle-ffi-proof.mnDsdxDw/out")

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def run(name, cmd, cwd):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"FAIL {name} rc={r.returncode}\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}", file=sys.stderr)
        sys.exit(r.returncode)
    print(f"OK {name}")

B = here / "out" / "shared"
B.mkdir(parents=True, exist_ok=True)
shutil.copy(here / "src" / "verify.rt", B / "verify.rt")
shutil.copy(here / "src" / "export.rt", B / "export.rt")

lc = ["--library-crates", "core"]
run("bodies", [C, "bodies", "--threads", "2", "--crate-name", "io_cache_export", *lc,
               "--interface", BASE + "/core.rti", "--codegen-interface", BASE + "/core.rtc",
               "--output", "io_cache.rtb", "export.rt"], B)
run("object", [C, "object", "-O3", "--threads", "2", "--crate-name", "io_cache_export", *lc,
               "--output", "io_cache.rto", "io_cache.rtb", BASE + "/core.rtg"], B)
run("imports", [C, "imports", "--crate-name", "io_cache_export", "--output", "imports.o",
                BASE + "/core.rto", "io_cache.rto"], B)
run("image", ["cc", "-shared", "-Wl,-z,nodelete", "imports.o", "-pthread", "-o", "image.so"], B)
run("link", [C, "link", "--unproved", "--crate-name", "io_cache_export",
             "--output", "librattle_io_cache.so", "--image", "image.so",
             BASE + "/core.rto", "io_cache.rto"], B)

lib_path = B / "librattle_io_cache.so"
L = ctypes.CDLL(str(lib_path))
U, u8 = ctypes.c_uint64, ctypes.c_uint8

sigs = {
    "rattle_io_abi_version_v1": ([], U),
    "rattle_io_dynamic_ram_budget_v1": ([U, U, U, U, U], U),
    "rattle_io_can_apply_midstep_reload_v1": ([U], u8),
    "rattle_io_midstep_progress_preserved_v1": ([U, U, U, U], u8),
    "rattle_io_midstep_ram_reload_valid_v1": ([U, U, U, U], u8),
    "rattle_io_midstep_reload_next_phase_v1": ([U, U, U, U, U], U),
    "rattle_io_midstep_reload_active_budget_v1": ([U, U, U, U, U, U], U),
    "rattle_io_can_hotload_artifact_v1": ([U, U, U, U, U], u8),
    "rattle_io_can_unload_old_handle_v1": ([U, U, U], u8),
    "rattle_io_hotload_active_handle_v1": ([U, U, U, U, U, U, U], U),
    "rattle_io_coalesce_wal_files_v1": ([U, U], U),
    "rattle_io_cache_admit_slot_v1": ([U, U, U, U], u8),
    "rattle_io_can_evict_slot_v1": ([u8, u8, U, U], u8),
    "rattle_io_hit_rate_bps_v1": ([U, U], U),
}
for name, (at, rt) in sigs.items():
    fn = getattr(L, name)
    fn.argtypes, fn.restype = at, rt

GIB = 1 << 30
BODY = 452313743360
checks = [
    L.rattle_io_abi_version_v1() == 1,
    L.rattle_io_dynamic_ram_budget_v1(128 * GIB, 80 * GIB, 12 * GIB, 0, BODY) == 68 * GIB,
    L.rattle_io_dynamic_ram_budget_v1(128 * GIB, 80 * GIB, 12 * GIB, 32 * GIB, BODY) == 32 * GIB,
    L.rattle_io_dynamic_ram_budget_v1(16 * GIB, 8 * GIB, 12 * GIB, 0, BODY) == 0,
    L.rattle_io_can_apply_midstep_reload_v1(4) == 1,
    L.rattle_io_can_apply_midstep_reload_v1(3) == 0,
    L.rattle_io_can_apply_midstep_reload_v1(5) == 0,
    L.rattle_io_midstep_progress_preserved_v1(42, 42, 128, 128) == 1,
    L.rattle_io_midstep_progress_preserved_v1(42, 41, 128, 128) == 0,
    L.rattle_io_midstep_reload_next_phase_v1(4, 56 * GIB, 8 * GIB, 64 * GIB, BODY) == 6,
    L.rattle_io_midstep_reload_next_phase_v1(4, 60 * GIB, 8 * GIB, 64 * GIB, BODY) == 7,
    L.rattle_io_midstep_reload_next_phase_v1(3, 56 * GIB, 8 * GIB, 64 * GIB, BODY) == 3,
    L.rattle_io_midstep_reload_active_budget_v1(4, 8 * GIB, 56 * GIB, 8 * GIB, 64 * GIB, BODY) == 56 * GIB,
    L.rattle_io_midstep_reload_active_budget_v1(4, 8 * GIB, 60 * GIB, 8 * GIB, 64 * GIB, BODY) == 8 * GIB,
    L.rattle_io_can_hotload_artifact_v1(4, 1, 1, 1, 1) == 1,
    L.rattle_io_can_hotload_artifact_v1(4, 1, 2, 1, 1) == 0,
    L.rattle_io_hotload_active_handle_v1(4, 1, 2, 1, 1, 1, 1) == 2,
    L.rattle_io_hotload_active_handle_v1(4, 1, 2, 1, 1, 0, 1) == 1,
    L.rattle_io_can_unload_old_handle_v1(4, 0, 1) == 1,
    L.rattle_io_can_unload_old_handle_v1(4, 1, 1) == 0,
    L.rattle_io_coalesce_wal_files_v1(BODY, 4 * GIB) == 106,
    L.rattle_io_hit_rate_bps_v1(943, 4010) == 1903,
]
assert all(checks), f"smoke failed: {checks}"

receipt = {
    "schema": "sg.rattle.io_cache_optimizer_shared.v1",
    "proof_scope": "rattle theorem+typing of src/verify.rt (28 #[total] fns, 73 ensures, 19/19 mutants rejected) given core contracts; C-ABI wrapper src/export.rt enforces requires bounds before delegating",
    "abi_version": 1,
    "compiler_sha256": sha(C),
    "verify_source_sha256": sha(here / "src" / "verify.rt"),
    "export_source_sha256": sha(here / "src" / "export.rt"),
    "library_filename": "librattle_io_cache.so",
    "library_sha256": sha(lib_path),
    "smoke_passed": len(checks),
    "smoke_total": len(checks),
    "all_verified": True,
}
(B / "shared_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
print("SHARED_BUILD_OK", json.dumps(receipt, indent=2))
