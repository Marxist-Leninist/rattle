#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""End-to-end verification for Rattle-proved dynamic RAM sizing, mid-step safe-point
control (live resize, coldest-first disk eviction, pause/resume, rollback), and
live versioned .so artifact hotloading."""
import ctypes
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
LIB_PATH = EXP / "out" / "shared" / "librattle_io_cache.so"
RECEIPT_PATH = EXP / "out" / "shared" / "shared_receipt.json"

sys.path.insert(0, str(HERE))
import faa364_midstep_hotload as msh

GIB = 1 << 30
BODY_906B = 452_313_743_360


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_mod(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_receipt_and_tamper():
    gate = msh.RattleIOCacheGate(LIB_PATH, RECEIPT_PATH)
    assert gate.abi_version == 1
    try:
        msh.RattleIOCacheGate(LIB_PATH, expected_sha256="0" * 64)
        raise AssertionError("expected SHA-256 rejection")
    except ValueError:
        pass
    print("[PASS] 1. Rattle shared library receipt verification & tamper rejection")
    return gate


def test_dynamic_ram_sizing(gate):
    inputs_k4 = 75_161_927_680
    total_120g = 129_765_474_304
    avail_80g = 85_000_000_000
    extra_k4 = 10 << 30
    reserve = 12 << 30

    dyn = msh.compute_dynamic_ram_budget(
        available_ram_bytes=avail_80g,
        inputs_bytes=inputs_k4,
        extra_bytes=extra_k4,
        total_ram_bytes=total_120g,
        os_reserve_bytes=reserve,
        configured_cap_bytes=0,
        gate=gate,
    )
    expected = avail_80g - (reserve + extra_k4)
    assert dyn == expected and dyn > 57 * GIB

    capped = msh.compute_dynamic_ram_budget(
        avail_80g, inputs_k4, extra_bytes=extra_k4, total_ram_bytes=total_120g,
        os_reserve_bytes=reserve, configured_cap_bytes=32 * GIB, gate=gate,
    )
    assert capped == 32 * GIB

    tight = msh.compute_dynamic_ram_budget(
        10 * GIB, inputs_k4, extra_bytes=0, total_ram_bytes=16 * GIB,
        os_reserve_bytes=12 * GIB, configured_cap_bytes=0, gate=gate,
    )
    assert tight == 0

    hlim = msh.dynamic_host_limit(default_limit=45_000_000_000, os_reserve_bytes=reserve, total_ram_bytes=total_120g, gate=gate)
    assert hlim == total_120g - reserve and hlim > 116_000_000_000
    print(f"[PASS] 2. Dynamic host RAM sizing (8.00 GiB -> {dyn/GIB:.2f} GiB; HOST_LIMIT {hlim/1e9:.1f} GB)")


def test_standalone_hotload_and_controller(gate):
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        bad_abi_c = td / "bad_abi.c"
        bad_abi_so = td / "libbad_abi.so"
        bad_abi_c.write_text("unsigned long long rattle_io_abi_version_v1(void) { return 99ULL; }\n")
        subprocess.run(["cc", "-shared", "-fPIC", str(bad_abi_c), "-o", str(bad_abi_so)], check=True)

        so_v2 = td / "librattle_io_cache_v2.so"
        so_v3 = td / "librattle_io_cache_v3.so"
        shutil.copy2(LIB_PATH, so_v2)
        shutil.copy2(LIB_PATH, so_v3)

        ctrl_path = td / "hotload_control.json"
        status_path = td / "hotload_status.json"
        ctrl = msh.MidStepController(
            gate=gate, control_path=ctrl_path, status_path=status_path,
            avail_fn=lambda: 64 * GIB, total_fn=lambda: 128 * GIB,
            os_reserve_bytes=8 * GIB, body_bytes=BODY_906B, poll_interval_s=0.02,
        )
        slot = msh.ArtifactSlot(
            name="io_cache", initial_path=LIB_PATH, abi_version=1,
            loader_fn=lambda p: ctypes.CDLL(p),
            abi_fn=lambda lib: int(lib.rattle_io_abi_version_v1()),
            smoke_fn=msh.default_smoke_check, gate=gate,
        )
        ctrl.register_slot(slot)

        class DummySpill:
            def __init__(self, ram):
                self.ram = ram
                self.settled = 0
            def settle(self):
                self.settled += 1
            def shrink_to_budget(self, budget):
                self.ram = budget
                return 0

        sp = DummySpill(8 * GIB)
        # Valid mid-step resize at SAFE_POINT
        r1 = ctrl.apply_command({"seq": 1, "action": "set_ram_budget", "budget_bytes": 56 * GIB}, spill=sp, phase=msh.PHASE_SAFE_POINT, completed_layers=10)
        assert r1["applied"] and r1["next_phase"] == msh.PHASE_RELOADED and sp.ram == 56 * GIB
        # Invalid resize rolls back
        r2 = ctrl.apply_command({"seq": 2, "action": "set_ram_budget", "budget_bytes": 60 * GIB}, spill=sp, phase=msh.PHASE_SAFE_POINT, completed_layers=12)
        assert (not r2["applied"]) and r2["next_phase"] == msh.PHASE_ROLLED_BACK and sp.ram == 56 * GIB
        # Blocked during WAL_COMMIT and OPTIMIZER_STEP
        r3 = ctrl.apply_command({"seq": 3, "action": "set_ram_budget", "budget_bytes": 24 * GIB}, spill=sp, phase=msh.PHASE_WAL_COMMIT)
        r4 = ctrl.apply_command({"seq": 4, "action": "set_ram_budget", "budget_bytes": 24 * GIB}, spill=sp, phase=msh.PHASE_OPTIMIZER_STEP)
        assert (not r3["applied"]) and (not r4["applied"]) and sp.ram == 56 * GIB
        # Valid hotload v1 -> v2, bad-SHA rollback, bad-ABI rollback, refcount-gated v2 -> v3
        r5 = ctrl.apply_command({"seq": 5, "action": "hotload_artifact", "slot": "io_cache", "path": str(so_v2), "sha256": sha256(so_v2)}, phase=msh.PHASE_SAFE_POINT)
        assert r5["applied"] and slot.active.handle_id == 2 and r5["old_unloaded"]
        r6 = ctrl.apply_command({"seq": 6, "action": "hotload_artifact", "slot": "io_cache", "path": str(so_v3), "sha256": "0" * 64}, phase=msh.PHASE_SAFE_POINT)
        assert (not r6["applied"]) and r6["reason"] == "sha256_mismatch" and slot.active.handle_id == 2
        r7 = ctrl.apply_command({"seq": 7, "action": "hotload_artifact", "slot": "io_cache", "path": str(bad_abi_so), "sha256": sha256(bad_abi_so)}, phase=msh.PHASE_SAFE_POINT)
        assert (not r7["applied"]) and r7["reason"] == "abi_mismatch" and slot.active.handle_id == 2
        with slot.acquire():
            r8 = ctrl.apply_command({"seq": 8, "action": "hotload_artifact", "slot": "io_cache", "path": str(so_v3), "sha256": sha256(so_v3)}, phase=msh.PHASE_SAFE_POINT)
            assert r8["applied"] and slot.active.handle_id == 3 and (not r8["old_unloaded"])
        ctrl.safe_point(spill=sp, completed_layers=14)
        assert 2 in slot.unloaded_ids
    print("[PASS] 3. Standalone mid-step controller, phase guards, ABI/SHA rollback & refcount drain")


def test_patched_spill_enospc(torch, ao, fw, gate):
    """Exercise the patched production Spill's real writer on a partial failure."""
    import errno
    from unittest.mock import patch

    with tempfile.TemporaryDirectory() as td:
        shape = (1, 2, 16)
        segment = torch.arange(32, dtype=torch.float32).reshape(shape)
        n = segment.numel() * segment.element_size()
        bufs = fw.Buffers(torch, False)
        bufs.fit(shape, torch.float32)
        spill = fw.Spill(ao, td, 3*n, bufs)
        try:
            for k in range(3):
                spill.put(k, segment+k)
            old = dict(spill.kept)
            ctrl = msh.MidStepController(gate=gate, avail_fn=lambda: 64*GIB,
                                         total_fn=lambda: 64*GIB, os_reserve_bytes=8*GIB)
            e1 = ctrl.begin_window()
            ctrl.safe_point(spill=spill, completed_layers=1120, window_epoch=e1)
            e2 = ctrl.begin_window()
            orig_write = ao._write_exact
            count = 0
            def fail_second(fd, data):
                nonlocal count
                count += 1
                assert all(spill.kept[k] is old[k] for k in old)
                if count == 2:
                    orig_write(fd, data[:3])
                    raise OSError(errno.ENOSPC, "injected partial spill")
                return orig_write(fd, data)
            cmd = {"seq": 1, "action": "set_ram_budget", "budget_bytes": n}
            with patch.object(ao, "_write_exact", side_effect=fail_second):
                result = ctrl.apply_command(cmd, spill=spill, completed_layers=0, window_epoch=e2)
            assert count == 2, (count, result)
            assert not result["applied"] and result["reason"] == "spill_io_error:28", result
            assert spill.ram == spill.ram_bytes == 3*n and spill.disk_bytes == 0 and not spill.files
            assert not list(spill.folder.iterdir()) and all(spill.kept[k] is old[k] for k in old)
            cmd["seq"] = 2
            result = ctrl.apply_command(cmd, spill=spill, completed_layers=1, window_epoch=e2)
            assert result["applied"] and result["evicted_segments"] == 2
            for k in (2, 1, 0):
                actual = spill.get(k)
                assert torch.equal(actual, segment+k)
                bufs.give(actual)
        finally:
            spill.close()
    print("[PASS] Patched production Spill preserved and reloaded exact tensors after injected ENOSPC")


def test_isolated_faa364_bit_exact(gate):
    iso_env = os.environ.get("FAA364_ISOLATED_DIR", "").strip()
    if not iso_env:
        print("[INFO] 4. Skipping isolated production-module PyTorch test (set FAA364_ISOLATED_DIR to enable)")
        return
    import torch
    iso_root = Path(iso_env)
    os.environ["SG_FAA364_RATTLE_IO_LIB"] = str(LIB_PATH)
    ao_orig = load_mod(iso_root / "orig" / "activation_offload.py", "ao_orig")
    fw_orig = load_mod(iso_root / "orig" / "faa364_windows.py", "fw_orig")
    ao_pat = load_mod(iso_root / "patched" / "activation_offload.py", "ao_pat")
    fw_pat = load_mod(iso_root / "patched" / "faa364_windows.py", "fw_pat")

    # These tiny disposable fixtures test I/O behavior, not the production
    # disk reserve; permit writes even on a small isolated filesystem.
    fw_orig.DISK_FLOOR = fw_pat.DISK_FLOOR = 0
    test_patched_spill_enospc(torch, ao_pat, fw_pat, gate)

    cfg = {"L": 560, "d": 8192}
    os.environ["SG_FAA364_DYNAMIC_RAM"] = "0"
    assert ao_pat.budget(cfg, 2048)["ram_cap_bytes"] == 8 * GIB
    os.environ["SG_FAA364_DYNAMIC_RAM"] = "1"
    orig_avail, orig_total = ao_pat.host_available, msh.host_total_limit
    ao_pat.host_available = lambda: 80 * GIB
    msh.host_total_limit = lambda: 120 * GIB
    try:
        b_on = ao_pat.budget(cfg, 2048)
        assert b_on["ram_cap_bytes"] == 68 * GIB
    finally:
        ao_pat.host_available, msh.host_total_limit = orig_avail, orig_total

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        so_v2 = td / "librattle_io_cache_v2.so"
        shutil.copy2(LIB_PATH, so_v2)
        sha_v2 = sha256(so_v2)

        torch.manual_seed(20261223)
        num_segs = 8
        shape = (4, 64, 64)
        seg_bytes = 4 * 64 * 64 * 4
        weights = [torch.nn.Parameter(torch.randn(64, 64) * 0.05) for _ in range(num_segs)]
        x0 = torch.randn(*shape)
        target = torch.randn(*shape)

        def run_pass(ao_mod, fw_mod, with_midstep=False):
            ws = [torch.nn.Parameter(w.detach().clone()) for w in weights]
            bufs = fw_mod.Buffers(torch, False)
            bufs.fit(shape, torch.float32)
            spill = fw_mod.Spill(ao_mod, td / ("mid" if with_midstep else "base"), ram=2 * seg_bytes, buffers=bufs)
            ctrl_path = td / "ctrl.json"
            status_path = td / "status.json"
            ctrl = None
            slot = None
            if with_midstep:
                ctrl = msh.MidStepController(
                    gate=gate, control_path=ctrl_path, status_path=status_path,
                    avail_fn=lambda: 64 * GIB, total_fn=lambda: 128 * GIB,
                    os_reserve_bytes=8 * GIB, body_bytes=BODY_906B, poll_interval_s=0.02,
                )
                slot = msh.ArtifactSlot(
                    name="io_cache", initial_path=LIB_PATH, abi_version=1,
                    loader_fn=lambda p: ctypes.CDLL(p),
                    abi_fn=lambda lib: int(lib.rattle_io_abi_version_v1()),
                    smoke_fn=msh.default_smoke_check, gate=gate,
                )
                ctrl.register_slot(slot)
            x = x0.clone()
            for k in range(num_segs):
                if with_midstep:
                    if k == 2:
                        msh._atomic_write_json(ctrl_path, {"seq": 1, "action": "set_ram_budget", "budget_bytes": 6 * seg_bytes})
                        assert ctrl.safe_point(spill=spill, completed_layers=k * 2)["applied"]
                    elif k == 4:
                        msh._atomic_write_json(ctrl_path, {"seq": 2, "action": "set_ram_budget", "budget_bytes": 1 * seg_bytes})
                        st = ctrl.safe_point(spill=spill, completed_layers=k * 2)
                        assert st["evicted_segments"] == 3 and list(spill.kept.keys()) == [3] and spill.files == {0, 1, 2}
                    elif k == 6:
                        msh._atomic_write_json(ctrl_path, {"seq": 3, "action": "pause"})
                        def driver():
                            for _ in range(200):
                                if status_path.is_file() and json.loads(status_path.read_text()).get("state") == "paused":
                                    break
                                time.sleep(0.01)
                            msh._atomic_write_json(ctrl_path, {"seq": 4, "action": "hotload_artifact", "slot": "io_cache", "path": str(so_v2), "sha256": sha_v2})
                            for _ in range(200):
                                if json.loads(status_path.read_text()).get("seq") == 4:
                                    break
                                time.sleep(0.01)
                            msh._atomic_write_json(ctrl_path, {"seq": 5, "action": "resume"})
                        th = threading.Thread(target=driver, daemon=True)
                        th.start()
                        st = ctrl.safe_point(spill=spill, completed_layers=k * 2)
                        th.join(timeout=5)
                        assert st["action"] == "resume" and slot.active.handle_id == 2
                spill.put(k, x)
                with torch.no_grad():
                    x = torch.tanh(x @ ws[k])
            spill.settle()
            x_leaf = x.detach().clone().requires_grad_(True)
            loss = ((x_leaf - target) ** 2).mean()
            loss.backward()
            g = x_leaf.grad.detach().clone()
            for k in reversed(range(num_segs)):
                kept = spill.get(k)
                if k:
                    spill.ahead(k - 1)
                inp = kept.detach().clone().requires_grad_(True)
                y = torch.tanh(inp @ ws[k])
                torch.autograd.backward(y, g)
                g = inp.grad.detach().clone()
                bufs.give(kept)
            spill.close()
            return loss.detach().clone(), x.detach().clone(), g.detach().clone(), [w.grad.detach().clone() for w in ws]

        la, oa, gxa, gsa = run_pass(ao_orig, fw_orig, False)
        lb, ob, gxb, gsb = run_pass(ao_pat, fw_pat, True)
        assert torch.equal(la, lb) and torch.equal(oa, ob) and torch.equal(gxa, gxb)
        for ga, gb in zip(gsa, gsb):
            assert torch.equal(ga, gb)
    print(f"[PASS] 4. Bit-exact PyTorch 8-segment forward+backward match (0.0 diff, loss={la.item():.6f})")


if __name__ == "__main__":
    g = test_receipt_and_tamper()
    test_dynamic_ram_sizing(g)
    test_standalone_hotload_and_controller(g)
    import test_hotload_regressions as regress
    regress.run_wrapper_tests(g)
    test_isolated_faa364_bit_exact(g)
    print("ALL_TESTS_PASSED")
