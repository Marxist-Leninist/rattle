#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exercise the runtime wrapper against a contract double or the real native gate."""
import errno
from pathlib import Path
import tempfile
from unittest.mock import patch

import faa364_midstep_hotload as m

GIB = 1 << 30


class ContractDouble:
    """Executable spec for Python integration only; not the Rattle shared library."""
    def dynamic_ram_budget(self, total, avail, reserve, cap, body):
        total = min(max(0, total), m.MAX_RATTLE_BYTES)
        avail = min(max(0, avail), total)
        reserve = min(max(0, reserve), m.MAX_RATTLE_BYTES)
        body = min(max(0, body), m.MAX_RATTLE_BYTES)
        cap = min(max(0, cap), m.MAX_RATTLE_BYTES)
        return min(max(0, avail - reserve), cap or body, body)

    def midstep_progress_preserved(self, old_layers, layers, old_wal, wal):
        return 0 <= old_layers <= layers <= 1_000_000 and 0 <= old_wal <= wal <= 1_000_000_000

    def can_apply_midstep_reload(self, phase):
        return phase == m.PHASE_SAFE_POINT

    def midstep_reload_next_phase(self, phase, budget, reserve, avail, body):
        if not self.can_apply_midstep_reload(phase):
            return phase
        return m.PHASE_RELOADED if (0 <= budget <= body and 0 <= reserve and budget + reserve <= avail) else m.PHASE_ROLLED_BACK

    def midstep_reload_active_budget(self, phase, prev, budget, reserve, avail, body):
        next_phase = self.midstep_reload_next_phase(phase, budget, reserve, avail, body)
        return budget if next_phase == m.PHASE_RELOADED else prev


class TensorFixture:
    def __init__(self, byte):
        self.data = bytes([byte]) * 8

    def numel(self):
        return len(self.data)

    def element_size(self):
        return 1


class DiskSpillFixture:
    """Known Spill protocol, but uses tiny bytes instead of trainer tensors."""
    def __init__(self, folder):
        self.folder = folder
        self.kept = {k: TensorFixture(k+10) for k in (2, 0, 1)}
        self.ram = self.ram_bytes = 24
        self.disk_bytes = 0
        self.files = set()
        self.reading = {}
        self.writing = []
        self.writes = 0
        self.fail_write = None
        self.before_write_completed = lambda: None

    def path(self, k):
        return self.folder / f"segment-{k:04d}.bin"

    def _write_activation(self, path, tensor, sync=False):
        assert sync
        self.writes += 1
        with open(path, "xb") as output:
            output.write(tensor.data[:3])
            self.before_write_completed()
            if self.writes == self.fail_write:
                raise OSError(errno.ENOSPC, "injected after partial write")
            output.write(tensor.data[3:])
            output.flush()
            m.os.fsync(output.fileno())

    def shrink_to_budget(self, budget):
        return m.transactional_spill_resize(self, budget)


def put_control(path, seq, budget=8, action="set_ram_budget"):
    m._atomic_write_json(path, {"seq": seq, "action": action, "budget_bytes": budget})


def run_wrapper_tests(gate):
    assert m.dynamic_host_limit(total_ram_bytes=16*GIB, os_reserve_bytes=8*GIB, gate=gate) == 8*GIB
    assert m.dynamic_host_limit(total_ram_bytes=8*GIB, os_reserve_bytes=8*GIB, gate=gate) == 0
    assert m.dynamic_host_limit(total_ram_bytes=128*GIB, os_reserve_bytes=8*GIB, gate=gate) == 120*GIB

    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        control = root / "control.json"
        # Leftover pause from a prior process is not replayed after restart.
        put_control(control, 500, action="pause")
        ctrl = m.MidStepController(gate=gate, control_path=control, avail_fn=lambda: 100,
                                   total_fn=lambda: 80, os_reserve_bytes=8, body_bytes=100)
        directory = root / "spill"
        directory.mkdir()
        spill = DiskSpillFixture(directory)
        before = dict(spill.kept)
        def unchanged():
            assert spill.kept == before and not spill.files
            assert (spill.ram, spill.ram_bytes, spill.disk_bytes) == (24, 24, 0)
        spill.before_write_completed = unchanged

        e1 = ctrl.begin_window()
        assert ctrl.safe_point(spill=spill, completed_layers=1120, committed_wal_segments=12,
                               window_epoch=e1, should_stop=lambda: True) is None
        put_control(control, 501, 75)  # reported free=100, total limit=80, reserve=8
        st = ctrl.safe_point(spill=spill, completed_layers=1120, window_epoch=e1)
        assert not st["applied"] and st["available_ram_bytes"] == 80
        unchanged()

        e2 = ctrl.begin_window()
        assert e2 == e1+1 and ctrl.committed_wal_segments == 0
        assert ctrl.safe_point(spill=spill, completed_layers=0, window_epoch=e2) is None
        for epoch, layers in [(e2, -1), (e1, 1)]:
            try:
                ctrl.safe_point(spill=spill, completed_layers=layers, window_epoch=epoch)
            except RuntimeError:
                pass
            else:
                raise AssertionError("same-epoch regression or stale boundary accepted")

        put_control(control, 502)
        spill.fail_write = 2
        st = ctrl.safe_point(spill=spill, completed_layers=3, window_epoch=e2)
        assert st["window_epoch"] == e2 and not st["applied"]
        assert (st["reason"], st["active_ram_budget"], st["evicted_segments"]) == ("spill_io_error:28", 24, 0)
        unchanged()
        assert not list(directory.iterdir()), "partial staging leaked"
        try:
            ctrl.safe_point(spill=spill, completed_layers=2, window_epoch=e2)
        except RuntimeError:
            pass
        else:
            raise AssertionError("nonnegative same-epoch regression accepted")

        spill.fail_write = None
        put_control(control, 503)
        real_link = m.os.link
        def fail_second_link(src, dst):
            unchanged()
            if dst == spill.path(1):
                raise OSError(errno.EIO, "injected second publication failure")
            return real_link(src, dst)
        with patch.object(m.os, "link", side_effect=fail_second_link):
            st = ctrl.safe_point(spill=spill, completed_layers=4, window_epoch=e2)
        assert not st["applied"] and st["reason"] == "spill_io_error:5"
        unchanged()
        assert not list(directory.iterdir()), "first publication not cleaned up"

        put_control(control, 504)
        st = ctrl.safe_point(spill=spill, completed_layers=5, window_epoch=e2)
        assert st["applied"] and st["evicted_segments"] == 2
        assert (spill.ram, spill.ram_bytes, spill.disk_bytes) == (8, 8, 16)
        assert spill.files == {0, 1} and spill.kept == {2: before[2]}
        assert {k: spill.path(k).read_bytes() for k in (0, 1)} == {k: before[k].data for k in (0, 1)}
        assert len(list(directory.iterdir())) == 2
        put_control(control, 503, 32)
        assert ctrl.safe_point(spill=spill, completed_layers=5, window_epoch=e2) is None
        assert spill.ram == 8
    print("PASS host bounds, fresh-start control, epoch isolation, failure rollback and byte-exact reload")


if __name__ == "__main__":
    print("Using a contract double; no native theorem or trainer run is implied.")
    run_wrapper_tests(ContractDouble())
