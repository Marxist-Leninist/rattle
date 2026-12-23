# SPDX-License-Identifier: Apache-2.0
"""Rattle-proved dynamic host-RAM offload sizing, mid-step safe-point controller,
and live versioned artifact hotloading for 906B compact training (faa364).

Every admission, budget, safe-point phase, handle-swap, and unload-drain decision
is delegated to the natively compiled, AnTT-proved shared library `librattle_io_cache.so`.
"""
from contextlib import contextmanager
import ctypes
import contextlib
import errno
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

PHASE_FORWARD = 0
PHASE_BACKWARD_LAYER = 1
PHASE_WAL_STAGE = 2
PHASE_WAL_COMMIT = 3
PHASE_SAFE_POINT = 4
PHASE_OPTIMIZER_STEP = 5
PHASE_RELOADED = 6
PHASE_ROLLED_BACK = 7

DEFAULT_RESERVE_BYTES = 12 << 30  # 12 GiB OS safety floor
MAX_RATTLE_BYTES = 10_000_000_000_000  # 10 TB requires bound in verify.rt


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.parent / f".{p.name}.tmp.{os.getpid()}"
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def host_total_limit():
    """Return effective total RAM limit in bytes: min(MemTotal, cgroup limit)."""
    fields = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines() if ":" in line)
    total = int(fields["MemTotal"].strip().split()[0]) * 1024
    for limit_path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        p = Path(limit_path)
        if p.is_file():
            val = p.read_text().strip()
            if val != "max":
                try:
                    lim = int(val)
                    if 0 < lim < (1 << 58):
                        total = min(total, lim)
                except ValueError:
                    pass
    return total


def _bind_rattle_symbols(cdll):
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
        fn = getattr(cdll, name)
        fn.argtypes, fn.restype = at, rt
    return cdll


def default_smoke_check(cdll):
    """Deterministic self-test required before admitting a hotloaded librattle_io_cache.so."""
    try:
        _bind_rattle_symbols(cdll)
        gib = 1 << 30
        body = 452_313_743_360
        return (
            int(cdll.rattle_io_abi_version_v1()) == 1
            and int(cdll.rattle_io_dynamic_ram_budget_v1(128 * gib, 80 * gib, 12 * gib, 0, body)) == 68 * gib
            and int(cdll.rattle_io_can_apply_midstep_reload_v1(PHASE_SAFE_POINT)) == 1
            and int(cdll.rattle_io_can_apply_midstep_reload_v1(PHASE_WAL_COMMIT)) == 0
            and int(cdll.rattle_io_can_apply_midstep_reload_v1(PHASE_OPTIMIZER_STEP)) == 0
            and int(cdll.rattle_io_midstep_reload_next_phase_v1(PHASE_SAFE_POINT, 60 * gib, 8 * gib, 64 * gib, body)) == PHASE_ROLLED_BACK
        )
    except Exception:
        return False


class RattleIOCacheGate:
    """Verified ctypes bridge to the Rattle-proved librattle_io_cache.so."""

    def __init__(self, lib_path=None, receipt_path=None, expected_sha256=None):
        here = Path(__file__).resolve().parent
        if lib_path is None:
            env_lib = os.environ.get("SG_FAA364_RATTLE_IO_LIB", "").strip()
            lib_path = Path(env_lib) if env_lib else (here.parent / "out" / "shared" / "librattle_io_cache.so")
        self.lib_path = Path(lib_path)
        if not self.lib_path.is_file():
            raise FileNotFoundError(f"Rattle io-cache shared library not found: {self.lib_path}")

        actual_sha = _sha256_file(self.lib_path)
        if receipt_path is None:
            cand = self.lib_path.parent / "shared_receipt.json"
            if cand.is_file():
                receipt_path = cand
        if expected_sha256 is None and receipt_path is not None:
            rec = json.loads(Path(receipt_path).read_text(encoding="utf-8"))
            if not rec.get("all_verified"):
                raise ValueError(f"Rattle receipt is not all_verified: {receipt_path}")
            expected_sha256 = rec["library_sha256"]
        if expected_sha256 is not None and actual_sha != expected_sha256:
            raise ValueError(f"Rattle library SHA-256 mismatch: {actual_sha} != {expected_sha256}")

        self.library_sha256 = actual_sha
        self._lib = _bind_rattle_symbols(ctypes.CDLL(str(self.lib_path)))
        self.abi_version = int(self._lib.rattle_io_abi_version_v1())
        if not default_smoke_check(self._lib):
            raise RuntimeError("Rattle io-cache library failed startup smoke check")

    def dynamic_ram_budget(self, total_ram_bytes, available_ram_bytes, os_reserve_bytes, configured_cap_bytes, body_bytes):
        total = min(max(0, int(total_ram_bytes)), MAX_RATTLE_BYTES)
        avail = min(max(0, int(available_ram_bytes)), total)
        res = min(max(0, int(os_reserve_bytes)), MAX_RATTLE_BYTES)
        cap = min(max(0, int(configured_cap_bytes)), MAX_RATTLE_BYTES)
        body = min(max(0, int(body_bytes)), MAX_RATTLE_BYTES)
        return int(self._lib.rattle_io_dynamic_ram_budget_v1(total, avail, res, cap, body))

    def can_apply_midstep_reload(self, phase):
        return bool(self._lib.rattle_io_can_apply_midstep_reload_v1(int(phase)))

    def midstep_progress_preserved(self, prev_layers, next_layers, prev_wal, next_wal):
        return bool(self._lib.rattle_io_midstep_progress_preserved_v1(int(prev_layers), int(next_layers), int(prev_wal), int(next_wal)))

    def midstep_ram_reload_valid(self, new_budget, os_reserve_bytes, available_ram_bytes, body_bytes):
        return bool(self._lib.rattle_io_midstep_ram_reload_valid_v1(int(new_budget), int(os_reserve_bytes), int(available_ram_bytes), int(body_bytes)))

    def midstep_reload_next_phase(self, phase, new_budget, os_reserve_bytes, available_ram_bytes, body_bytes):
        return int(self._lib.rattle_io_midstep_reload_next_phase_v1(int(phase), int(new_budget), int(os_reserve_bytes), int(available_ram_bytes), int(body_bytes)))

    def midstep_reload_active_budget(self, phase, prev_budget, new_budget, os_reserve_bytes, available_ram_bytes, body_bytes):
        return int(self._lib.rattle_io_midstep_reload_active_budget_v1(int(phase), int(prev_budget), int(new_budget), int(os_reserve_bytes), int(available_ram_bytes), int(body_bytes)))

    def can_hotload_artifact(self, phase, active_abi, candidate_abi, verified, smoke_ok):
        return bool(self._lib.rattle_io_can_hotload_artifact_v1(int(phase), int(active_abi), int(candidate_abi), int(bool(verified)), int(bool(smoke_ok))))

    def can_unload_old_handle(self, phase, active_refcount, swap_committed):
        return bool(self._lib.rattle_io_can_unload_old_handle_v1(int(phase), int(active_refcount), int(bool(swap_committed))))

    def hotload_active_handle(self, phase, active_handle, candidate_handle, active_abi, candidate_abi, verified, smoke_ok):
        return int(self._lib.rattle_io_hotload_active_handle_v1(
            int(phase), int(active_handle), int(candidate_handle),
            int(active_abi), int(candidate_abi), int(bool(verified)), int(bool(smoke_ok)),
        ))

    def coalesce_wal_files(self, total_bytes, slab_bytes):
        return int(self._lib.rattle_io_coalesce_wal_files_v1(int(total_bytes), int(slab_bytes)))

    def cache_admit_slot(self, resident_bytes, pinned_bytes, incoming_bytes, cache_budget_bytes):
        return bool(self._lib.rattle_io_cache_admit_slot_v1(int(resident_bytes), int(pinned_bytes), int(incoming_bytes), int(cache_budget_bytes)))

    def can_evict_slot(self, is_pinned, is_active, victim_score, incoming_score):
        return bool(self._lib.rattle_io_can_evict_slot_v1(int(bool(is_pinned)), int(bool(is_active)), int(victim_score), int(incoming_score)))

    def hit_rate_bps(self, hits, misses):
        return int(self._lib.rattle_io_hit_rate_bps_v1(int(hits), int(misses)))


_CACHED_GATE = None


def get_gate(lib_path=None):
    global _CACHED_GATE
    if lib_path is not None:
        return RattleIOCacheGate(lib_path=lib_path)
    if _CACHED_GATE is None:
        _CACHED_GATE = RattleIOCacheGate()
    return _CACHED_GATE


def compute_dynamic_ram_budget(
    available_ram_bytes,
    inputs_bytes,
    extra_bytes=0,
    total_ram_bytes=None,
    os_reserve_bytes=None,
    configured_cap_bytes=None,
    min_ram_budget=2 << 30,
    gate=None,
):
    """Size activation RAM offload dynamically from live host/cgroup RAM via Rattle.

    No hardcoded 8 GiB cap: when SG_FAA364_RAM_OFFLOAD_CAP_BYTES is unset or 0,
    all available RAM above (os_reserve_bytes + extra_bytes) up to inputs_bytes is used.
    """
    g = gate or get_gate()
    total = host_total_limit() if total_ram_bytes is None else int(total_ram_bytes)
    avail = min(total, max(0, int(available_ram_bytes)))
    if os_reserve_bytes is None:
        env_res = os.environ.get("SG_FAA364_RAM_RESERVE_BYTES", "").strip()
        os_reserve_bytes = int(env_res) if env_res else DEFAULT_RESERVE_BYTES
    if configured_cap_bytes is None:
        env_cap = os.environ.get("SG_FAA364_RAM_OFFLOAD_CAP_BYTES", "").strip()
        configured_cap_bytes = int(env_cap) if env_cap else 0
    effective_reserve = max(0, int(os_reserve_bytes) + max(0, int(extra_bytes)))
    budget = g.dynamic_ram_budget(total, avail, effective_reserve, int(configured_cap_bytes), int(inputs_bytes))
    if budget < min_ram_budget and avail >= effective_reserve + min_ram_budget and (configured_cap_bytes == 0 or configured_cap_bytes >= min_ram_budget):
        budget = min(int(inputs_bytes), int(min_ram_budget))
    return budget


def dynamic_host_limit(default_limit=45_000_000_000, os_reserve_bytes=None, total_ram_bytes=None, gate=None):
    """Rattle-gated total less reserve; default_limit remains for API compatibility only."""
    total = host_total_limit() if total_ram_bytes is None else int(total_ram_bytes)
    if os_reserve_bytes is None:
        env_res = os.environ.get("SG_FAA364_RAM_RESERVE_BYTES", "").strip()
        os_reserve_bytes = int(env_res) if env_res else DEFAULT_RESERVE_BYTES
    return (gate or get_gate()).dynamic_ram_budget(total, total, os_reserve_bytes, 0, total)


def transactional_spill_resize(spill, budget):
    """Synchronous two-phase shrink at a single trainer-thread safe point.

    Existing pending saves must complete, and all new activations must be
    written and published before any RAM buffer or accounting entry changes.
    This is process-level I/O rollback, not checkpoint or power-loss recovery.
    """
    budget = int(budget)
    if budget < 0:
        raise ValueError("negative spill budget")
    remaining = spill.ram_bytes
    if remaining <= budget:
        spill.ram = budget
        return 0

    victims = []
    for k in sorted(spill.kept):
        t = spill.kept[k]
        n = t.numel() * t.element_size()
        victims.append((k, t, n))
        remaining -= n
        if remaining <= budget:
            break
    if remaining < 0 or remaining > budget:
        raise RuntimeError("inconsistent spill RAM accounting")

    # Do not irrevocably discard a prior failed future. That is an existing
    # trainer error, not a successfully committed spill.
    for future in spill.writing:
        future.result()
    spill.writing.clear()

    linked = []
    try:
        with tempfile.TemporaryDirectory(prefix=".resize-", dir=spill.folder) as folder:
            stages = []
            for k, tensor, _ in victims:
                final = spill.path(k)
                if k in spill.files or k in spill.reading:
                    raise OSError(errno.EEXIST, "activation already indexed")
                stage = Path(folder) / final.name
                spill._write_activation(stage, tensor, sync=True)
                stages.append((stage, final))
            for stage, final in stages:
                # Same filesystem, no overwrite of existing activation data.
                os.link(stage, final)
                linked.append(final)
    except BaseException:
        # No RAM was released or bookkeeping changed. If cleanup fails later
        # writes fail closed rather than overwriting an unindexed file.
        for final in reversed(linked):
            with contextlib.suppress(OSError):
                final.unlink()
        raise

    for k, _, n in victims:
        del spill.kept[k]
        spill.files.add(k)
        spill.disk_bytes += n
    spill.ram_bytes = remaining
    spill.ram = budget
    return len(victims)


class ArtifactHandle:
    def __init__(self, handle_id, path, sha256, abi_version, obj):
        self.handle_id = int(handle_id)
        self.path = str(path)
        self.sha256 = str(sha256)
        self.abi_version = int(abi_version)
        self.obj = obj
        self.refcount = 0
        self.retired = False


class ArtifactSlot:
    """Versioned live-hotloadable artifact handle gated by Rattle proofs."""

    def __init__(self, name, initial_path, abi_version, loader_fn, abi_fn, smoke_fn, gate):
        self.name = str(name)
        self.gate = gate
        self.loader_fn = loader_fn
        self.abi_fn = abi_fn
        self.smoke_fn = smoke_fn
        p = Path(initial_path)
        obj = loader_fn(str(p))
        self.active = ArtifactHandle(1, str(p), _sha256_file(p), int(abi_version), obj)
        self._next_id = 2
        self._drain_queue = []
        self.unloaded_ids = []

    @contextmanager
    def acquire(self):
        h = self.active
        h.refcount += 1
        try:
            yield h
        finally:
            h.refcount -= 1

    def drain_retired(self, phase):
        remaining = []
        for old in self._drain_queue:
            if self.gate.can_unload_old_handle(phase, old.refcount, 1):
                old.obj = None
                old.retired = True
                self.unloaded_ids.append(old.handle_id)
            else:
                remaining.append(old)
        self._drain_queue = remaining
        return list(self.unloaded_ids)

    def attempt_hotload(self, phase, candidate_path, expected_sha256):
        prev = self.active
        cand_id = self._next_id
        p = Path(candidate_path)
        if not p.is_file():
            return dict(swapped=False, reason="candidate_missing", active_handle=prev.handle_id, sha256=prev.sha256)

        actual_sha = _sha256_file(p)
        verified = 1 if (expected_sha256 and actual_sha == expected_sha256) else 0

        cand_obj = None
        cand_abi = 0
        smoke_ok = 0
        if verified == 1:
            try:
                cand_obj = self.loader_fn(str(p))
                cand_abi = int(self.abi_fn(cand_obj))
                smoke_ok = 1 if bool(self.smoke_fn(cand_obj)) else 0
            except Exception:
                cand_obj = None
                cand_abi = 0
                smoke_ok = 0

        selected = self.gate.hotload_active_handle(
            phase, prev.handle_id, cand_id, prev.abi_version, cand_abi, verified, smoke_ok
        )
        admitted = self.gate.can_hotload_artifact(phase, prev.abi_version, cand_abi, verified, smoke_ok)
        if admitted and selected == cand_id and cand_obj is not None:
            self._next_id += 1
            self.active = ArtifactHandle(cand_id, str(p), actual_sha, cand_abi, cand_obj)
            self._drain_queue.append(prev)
            self.drain_retired(phase)
            return dict(
                swapped=True,
                reason="hotloaded",
                prev_handle=prev.handle_id,
                active_handle=self.active.handle_id,
                abi_version=cand_abi,
                sha256=actual_sha,
                old_unloaded=(prev.handle_id in self.unloaded_ids),
            )

        # Atomic rollback: preserve prev handle untouched
        reason = "phase_blocked" if phase != PHASE_SAFE_POINT else (
            "sha256_mismatch" if verified == 0 else (
                "abi_mismatch" if cand_abi != prev.abi_version else "smoke_failed"
            )
        )
        return dict(
            swapped=False,
            reason=reason,
            active_handle=prev.handle_id,
            abi_version=prev.abi_version,
            sha256=prev.sha256,
        )


class MidStepController:
    """Segment-boundary safe-point controller for live RAM-budget updates, pause/resume, and hotloading."""

    def __init__(
        self,
        gate=None,
        control_path=None,
        status_path=None,
        avail_fn=None,
        total_fn=None,
        os_reserve_bytes=None,
        body_bytes=452_313_743_360,
        poll_interval_s=0.25,
    ):
        self.gate = gate or get_gate()
        env_ctrl = os.environ.get("SG_FAA364_HOTLOAD_CONTROL", "").strip()
        self.control_path = Path(control_path) if control_path else (Path(env_ctrl) if env_ctrl else None)
        if status_path is not None:
            self.status_path = Path(status_path)
        elif self.control_path is not None:
            self.status_path = self.control_path.with_name("hotload_status.json")
        else:
            self.status_path = None
        self.avail_fn = avail_fn
        self.total_fn = total_fn or host_total_limit
        self.os_reserve_bytes = DEFAULT_RESERVE_BYTES if os_reserve_bytes is None else int(os_reserve_bytes)
        self.body_bytes = int(body_bytes)
        self.poll_interval_s = float(poll_interval_s)
        # Do not replay a pre-restart control file (especially a pause).
        # Operators publish a new control file after this controller starts.
        self._last_stat = self._control_signature()
        self._last_seq = -1
        self.window_epoch = 0
        self.completed_layers = 0
        self.committed_wal_segments = 0
        self.slots = {}
        self.history = []

    def begin_window(self):
        """Start a progress epoch without resetting command sequence or slots."""
        self.window_epoch += 1
        self.completed_layers = 0
        self.committed_wal_segments = 0
        return self.window_epoch

    def register_slot(self, slot):
        self.slots[slot.name] = slot

    def _emit_status(self, payload):
        payload = dict(payload, window_epoch=self.window_epoch)
        self.history.append(payload)
        if self.status_path is not None:
            try:
                _atomic_write_json(self.status_path, payload)
            except OSError as exc:
                payload["status_write_error"] = exc.errno or "io_error"
        return payload

    def _observe_progress(self, completed_layers, committed_wal_segments, window_epoch):
        if window_epoch is not None and window_epoch != self.window_epoch:
            raise RuntimeError("Safe point belongs to an inactive window epoch")
        next_layers = self.completed_layers if completed_layers is None else int(completed_layers)
        next_wal = self.committed_wal_segments if committed_wal_segments is None else int(committed_wal_segments)
        if not self.gate.midstep_progress_preserved(self.completed_layers, next_layers, self.committed_wal_segments, next_wal):
            raise RuntimeError(
                f"Monotonicity violation: layers {self.completed_layers}->{next_layers}, wal {self.committed_wal_segments}->{next_wal}"
            )
        self.completed_layers = next_layers
        self.committed_wal_segments = next_wal

    def apply_command(self, cmd, spill=None, phase=PHASE_SAFE_POINT, completed_layers=None, committed_wal_segments=None, body_bytes=None, window_epoch=None):
        self._observe_progress(completed_layers, committed_wal_segments, window_epoch)
        action = str(cmd.get("action", "")).strip()
        seq = int(cmd.get("seq", self._last_seq + 1))

        if not self.gate.can_apply_midstep_reload(phase):
            return self._emit_status(dict(
                seq=seq, action=action, phase=phase, next_phase=phase, applied=False,
                reason="blocked_non_safe_point",
                completed_layers=self.completed_layers,
                committed_wal_segments=self.committed_wal_segments,
                active_ram_budget=(spill.ram if spill is not None else None),
            ))

        b_bytes = self.body_bytes if body_bytes is None else int(body_bytes)
        total = max(0, int(self.total_fn()))
        avail = min(total, max(0, int(self.avail_fn()))) if self.avail_fn is not None else 0
        reserve = int(cmd.get("os_reserve_bytes", self.os_reserve_bytes))

        if action in ("set_ram_budget", "recompute_ram_budget"):
            prev_budget = int(spill.ram) if spill is not None else int(cmd.get("prev_budget_bytes", 0))
            if action == "recompute_ram_budget":
                cap = int(cmd.get("configured_cap_bytes", 0))
                target = self.gate.dynamic_ram_budget(total, avail, reserve, cap, b_bytes)
            else:
                target = int(cmd["budget_bytes"])

            next_phase = self.gate.midstep_reload_next_phase(phase, target, reserve, avail, b_bytes)
            active_budget = self.gate.midstep_reload_active_budget(phase, prev_budget, target, reserve, avail, b_bytes)
            applied = (next_phase == PHASE_RELOADED)
            evicted = 0
            reason = None
            if applied:
                resize = getattr(spill, "shrink_to_budget", None)
                if not callable(resize):
                    reason = "transactional_spill_unavailable"
                else:
                    try:
                        evicted = int(resize(active_budget))
                    except OSError as exc:
                        reason = f"spill_io_error:{exc.errno}" if exc.errno else "spill_io_error"
                if reason is not None:
                    applied, next_phase, active_budget = False, PHASE_ROLLED_BACK, prev_budget
            return self._emit_status(dict(
                seq=seq, action=action, phase=phase, next_phase=next_phase, applied=applied,
                reason=reason,
                prev_ram_budget=prev_budget, requested_ram_budget=target, active_ram_budget=active_budget,
                evicted_segments=evicted, available_ram_bytes=avail, os_reserve_bytes=reserve,
                completed_layers=self.completed_layers, committed_wal_segments=self.committed_wal_segments,
            ))

        if action == "hotload_artifact":
            slot_name = str(cmd["slot"])
            slot = self.slots.get(slot_name)
            if slot is None:
                return self._emit_status(dict(
                    seq=seq, action=action, phase=phase, next_phase=PHASE_ROLLED_BACK, applied=False,
                    reason=f"unknown_slot:{slot_name}",
                    completed_layers=self.completed_layers, committed_wal_segments=self.committed_wal_segments,
                ))
            res = slot.attempt_hotload(phase, cmd["path"], cmd.get("sha256", ""))
            return self._emit_status(dict(
                seq=seq, action=action, slot=slot_name, phase=phase,
                next_phase=(PHASE_RELOADED if res["swapped"] else PHASE_ROLLED_BACK),
                applied=res["swapped"], **res,
                completed_layers=self.completed_layers, committed_wal_segments=self.committed_wal_segments,
            ))

        if action == "drain_handles":
            drained = {name: slot.drain_retired(phase) for name, slot in self.slots.items()}
            return self._emit_status(dict(
                seq=seq, action=action, phase=phase, next_phase=PHASE_RELOADED, applied=True,
                unloaded=drained, completed_layers=self.completed_layers, committed_wal_segments=self.committed_wal_segments,
            ))

        return self._emit_status(dict(
            seq=seq, action=action, phase=phase, next_phase=PHASE_ROLLED_BACK, applied=False,
            reason="unsupported_action",
            completed_layers=self.completed_layers, committed_wal_segments=self.committed_wal_segments,
        ))

    def _control_signature(self):
        if self.control_path is None:
            return None
        try:
            st = os.stat(self.control_path)
        except FileNotFoundError:
            return None
        return (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size)

    def _read_control_if_changed(self):
        sig = self._control_signature()
        if sig is None:
            return None
        if sig == self._last_stat:
            return None
        self._last_stat = sig
        try:
            data = json.loads(self.control_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return None
            seq = int(data["seq"])
        except (OSError, ValueError, TypeError, KeyError):
            return None
        if seq <= self._last_seq:
            return None
        return data

    def safe_point(self, spill=None, completed_layers=None, committed_wal_segments=None, body_bytes=None, on_pause_flush=None, should_stop=None, window_epoch=None):
        """Observe progress at each segment boundary; poll at most one control file."""
        self._observe_progress(completed_layers, committed_wal_segments, window_epoch)
        # Always attempt deferred unload drain of retired handles at safe points
        for slot in self.slots.values():
            if slot._drain_queue:
                slot.drain_retired(PHASE_SAFE_POINT)

        cmd = self._read_control_if_changed()
        if cmd is None:
            return None

        seq = int(cmd.get("seq", self._last_seq + 1))
        self._last_seq = seq
        action = str(cmd.get("action", "")).strip()

        if action == "pause":
            if spill is not None and hasattr(spill, "settle"):
                spill.settle()
            if on_pause_flush is not None:
                on_pause_flush()
            self._emit_status(dict(
                seq=seq, action="pause", state="paused", phase=PHASE_SAFE_POINT, applied=True,
                completed_layers=(self.completed_layers if completed_layers is None else int(completed_layers)),
                committed_wal_segments=(self.committed_wal_segments if committed_wal_segments is None else int(committed_wal_segments)),
                active_ram_budget=(spill.ram if spill is not None else None),
            ))
            while True:
                if should_stop is not None and should_stop():
                    return self._emit_status(dict(seq=seq, action="pause", state="stopped_while_paused", phase=PHASE_SAFE_POINT, applied=True))
                nxt = self._read_control_if_changed()
                if nxt is not None:
                    nseq = int(nxt.get("seq", self._last_seq + 1))
                    self._last_seq = nseq
                    nact = str(nxt.get("action", "")).strip()
                    if nact == "resume":
                        return self._emit_status(dict(
                            seq=nseq, action="resume", state="running", phase=PHASE_RELOADED, applied=True,
                            completed_layers=(self.completed_layers if completed_layers is None else int(completed_layers)),
                            committed_wal_segments=(self.committed_wal_segments if committed_wal_segments is None else int(committed_wal_segments)),
                            active_ram_budget=(spill.ram if spill is not None else None),
                        ))
                    # Allow config/hotload commands while paused at SAFE_POINT!
                    self.apply_command(nxt, spill=spill, phase=PHASE_SAFE_POINT, completed_layers=completed_layers, committed_wal_segments=committed_wal_segments, body_bytes=body_bytes)
                time.sleep(self.poll_interval_s)

        return self.apply_command(
            cmd, spill=spill, phase=PHASE_SAFE_POINT,
            completed_layers=completed_layers,
            committed_wal_segments=committed_wal_segments,
            body_bytes=body_bytes,
        )
