"""Concurrent admission, failure recovery and exact recipient visibility tests."""
from __future__ import annotations

import asyncio
import collections
import copy
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import sg_lane_slim as lane
from sg_lane_note_delivery import NoteDeliveryGate

NOTE = ("[resource-note] source plans to touch your watch a1b2c3 on geth via remote_exec "
        "(process on geth) Intent only; execution and peer read are not confirmed.")
SPEC = {
    "dup_field_drop_admit": (("has_primary", "exact_equal", "is_error", "verbose"), (1, 1, 0, 0)),
    "common_field_hoist_admit": (("in_every_record", "equals_shared", "two_or_more_records", "is_error", "verbose"), (1, 1, 1, 0, 0)),
    "standing_text_hold_admit": (("shown_before", "same_text", "within_window", "is_blocking", "is_error", "verbose"), (1, 1, 1, 0, 0, 0)),
    "legacy_section_drop_admit": (("live_present", "live_ok", "legacy_alert", "asked_legacy", "is_error", "verbose"), (1, 1, 0, 0, 0, 0)),
    "auto_note_collapse_admit": (("is_auto_note", "same_key", "is_blocking", "is_error", "verbose"), (1, 1, 0, 0, 0)),
}


def fixture_bundle(path):
    tables = {}
    for name, (flags, expected) in SPEC.items():
        tables[name] = "".join("1" if tuple((i >> (len(flags)-1-j)) & 1 for j in range(len(flags))) == expected else "0"
                               for i in range(1 << len(flags)))
    data = json.dumps(tables, sort_keys=True).encode()
    binary = b"unit-test fixture only; not a compiler proof receipt"
    (path / "admit_tables.json").write_bytes(data)
    (path / "rattle-mcp-token-guard").write_bytes(binary)
    (path / "receipt.json").write_text(json.dumps({"all_verified": True,
        "admit_tables_sha256": hashlib.sha256(data).hexdigest(),
        "binary_sha256": hashlib.sha256(binary).hexdigest(), "proved_functions": list(SPEC), "schema": "unit-fixture"}))


class LaneDeliveryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.saved = (lane.HOLDS, lane.DM_SENT, lane._now, lane.GUARD_DIR, lane.ENABLED, lane.DM_REPEAT_SEC)
        self.saved_agents = dict(lane._lane_agents)
        self.saved_verbose = os.environ.pop("SG_MCP_VERBOSE_OUTPUT", None)
        self.clock = 1000.0
        lane.HOLDS = lane.Holds(900, clock=lambda: self.clock)
        lane.DM_SENT = lane.Holds(900, clock=lambda: self.clock)
        lane._now = lambda: self.clock
        lane._lane_agents.clear()
        lane.ENABLED, lane.DM_REPEAT_SEC = True, 900
        bundle = os.environ.get("SG_REAL_GUARD_BUNDLE")
        if bundle:
            lane.GUARD_DIR = Path(bundle)
        else:
            lane.GUARD_DIR = Path(self.tmp.name)
            fixture_bundle(lane.GUARD_DIR)
        self.assertTrue(lane.guard_status(force=True)["verified"])
        self.gate = NoteDeliveryGate(wait_seconds=2)
        self.calls = []
        lane.note_lane_agent("agent-a")

    def tearDown(self):
        lane.HOLDS, lane.DM_SENT, lane._now, lane.GUARD_DIR, lane.ENABLED, lane.DM_REPEAT_SEC = self.saved
        lane._lane_agents.clear()
        lane._lane_agents.update(self.saved_agents)
        if self.saved_verbose is not None:
            os.environ["SG_MCP_VERBOSE_OUTPUT"] = self.saved_verbose
        else:
            os.environ.pop("SG_MCP_VERBOSE_OUTPUT", None)
        lane.guard_status(force=True)
        self.tmp.cleanup()

    @staticmethod
    def notice(to="agent-a", text=NOTE, **kw):
        return {"to": to, "msg": text, **kw}

    async def submit(self, sender, notices):
        self.calls.append((sender, copy.deepcopy(notices)))
        await asyncio.sleep(.001)
        return {"accepted": len(notices), "coalesced": 0, "capacity_shed": 0, "capacity_superseded": 0}

    async def run_note(self, notice=None, sender="source", submit=None):
        return await self.gate.submit(sender, [notice or self.notice()], submit or self.submit, lane)

    async def test_64_concurrent_exact_repeats_one_enqueue(self):
        results = await asyncio.gather(*(self.run_note() for _ in range(64)))
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(sum(r.get("accepted", 0) for r in results), 1)
        self.assertEqual(sum(r.get("lane_repeat_count", 0) for r in results), 63)
        self.assertEqual(self.gate.pending_keys(), 0)

    async def test_other_agents_senders_and_changed_text_keep_first(self):
        lane.note_lane_agent("agent-b")
        await asyncio.gather(self.run_note(), self.run_note(self.notice("agent-b")),
                             self.run_note(sender="other-source"), self.run_note(self.notice(text=NOTE+" changed")))
        self.assertEqual(len(self.calls), 4)

    async def test_independent_identities_run_simultaneously(self):
        lane.note_lane_agent("agent-b")
        both = asyncio.Event()
        active = 0
        peak = 0
        async def concurrent(sender, notices):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            if active == 2:
                both.set()
            await asyncio.wait_for(both.wait(), .5)
            active -= 1
            return {"accepted": len(notices), "coalesced": 0}
        await asyncio.gather(self.run_note(submit=concurrent), self.run_note(self.notice("agent-b"), submit=concurrent))
        self.assertEqual(peak, 2)

    async def test_error_partial_capacity_and_invalid_receipts_do_not_mark(self):
        bad = [{"error": "disk full"}, {"accepted": 0, "coalesced": 0},
               {"accepted": 0, "coalesced": 0, "capacity_shed": 1},
               {"accepted": 1, "coalesced": 0, "capacity_superseded": 1},
               {"accepted": True, "coalesced": 0}, {"accepted": 99, "coalesced": 0},
               {"accepted": 1, "ok": False}, None]
        for result in bad:
            async def failed(sender, notices, result=result):
                return result
            await self.run_note(submit=failed)
            self.assertEqual(lane.DM_SENT.size(), 0)
        await self.run_note()
        self.assertEqual(len(self.calls), 1)

    async def test_raised_failure_not_retried_and_next_call_recovers(self):
        calls = 0
        async def failed(sender, notices):
            nonlocal calls
            calls += 1
            raise OSError("enqueue failure")
        with self.assertRaises(OSError):
            await self.run_note(submit=failed)
        self.assertEqual(calls, 1)
        self.assertEqual(lane.DM_SENT.size(), 0)
        await self.run_note()
        self.assertEqual(len(self.calls), 1)

    async def test_pre_submit_helper_fault_falls_through_once(self):
        saved = lane.DM_SENT.check
        def broken(*args):
            raise RuntimeError("injected cache fault")
        lane.DM_SENT.check = broken
        try:
            await self.run_note()
        finally:
            lane.DM_SENT.check = saved
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(lane.DM_SENT.size(), 0)

    async def test_post_submit_mark_fault_never_retries(self):
        saved = lane.DM_SENT.mark
        def broken(*args):
            raise RuntimeError("injected cache commit fault")
        lane.DM_SENT.mark = broken
        try:
            with self.assertRaises(RuntimeError):
                await self.run_note()
        finally:
            lane.DM_SENT.mark = saved
        self.assertEqual(len(self.calls), 1)

    async def test_cancellation_releases_lock_without_mark(self):
        entered = asyncio.Event()
        async def stalled(sender, notices):
            entered.set()
            await asyncio.Event().wait()
        task = asyncio.create_task(self.run_note(submit=stalled))
        await entered.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(lane.DM_SENT.size(), 0)
        self.assertEqual(self.gate.pending_keys(), 0)
        await self.run_note()
        self.assertEqual(len(self.calls), 1)

    async def test_guard_unavailable_keeps_all(self):
        lane.GUARD_DIR = Path(self.tmp.name) / "missing"
        lane.guard_status(force=True)
        await asyncio.gather(*(self.run_note() for _ in range(8)))
        self.assertEqual(len(self.calls), 8)

    async def test_urgent_error_verbose_unnamed_and_standard_notes_keep_all(self):
        for word in ("urgent", "URGENT", "Critical", "do not", "STOP", "blocked"):
            for _ in range(2):
                await self.run_note(self.notice(text=NOTE+" "+word))
        for _ in range(2):
            await self.run_note(self.notice("standard-agent"))
            await self.run_note(self.notice(""))
            await self.run_note(self.notice(tool="chat_send"))
            await self.run_note(self.notice(text="manual message"))
        os.environ["SG_MCP_VERBOSE_OUTPUT"] = "1"
        await self.run_note()
        await self.run_note()
        self.assertEqual(len(self.calls), 22)

    async def test_expiry_and_backwards_clock_repeat_full(self):
        await self.run_note()
        self.clock += 900
        await self.run_note()
        self.clock -= 1
        await self.run_note()
        self.assertEqual(len(self.calls), 3)

    async def test_cached_lane_identity_rejects_backwards_clock(self):
        self.clock -= 1
        self.assertFalse(lane.is_lane_agent("agent-a"))
        await self.run_note()
        await self.run_note()
        self.assertEqual(len(self.calls), 2)

    async def test_batch_duplicates_fold_but_failure_does_not_hide_first(self):
        notices = [self.notice() for _ in range(32)]
        failures = []
        async def fail(sender, passed):
            failures.append(passed)
            return {"accepted": 0, "capacity_shed": len(passed)}
        result = await self.gate.submit("source", notices, fail, lane)
        self.assertEqual(len(failures[0]), 1)
        self.assertEqual(result["lane_repeat_count"], 31)
        self.assertEqual(lane.DM_SENT.size(), 0)
        await self.run_note()
        self.assertEqual(len(self.calls), 1)

    async def test_overlapping_batches_sorted_locks_no_deadlock(self):
        lane.note_lane_agent("agent-b")
        a, b = self.notice(), self.notice("agent-b")
        await asyncio.wait_for(asyncio.gather(self.gate.submit("source", [a, b], self.submit, lane),
                                           self.gate.submit("source", [b, a], self.submit, lane)), 1)
        self.assertEqual(sum(len(notices) for _, notices in self.calls), 2)
        self.assertEqual(self.gate.pending_keys(), 0)

    async def test_lock_capacity_and_timeout_keep_all(self):
        lane.note_lane_agent("agent-b")
        self.gate = NoteDeliveryGate(max_keys=1, wait_seconds=.005)
        await self.gate.submit("source", [self.notice(), self.notice("agent-b")], self.submit, lane)
        self.assertEqual(len(self.calls[0][1]), 2)
        self.assertEqual(lane.DM_SENT.size(), 0)
        entered, release = asyncio.Event(), asyncio.Event()
        async def wait(sender, notices):
            entered.set()
            await release.wait()
            return {"accepted": len(notices), "coalesced": 0}
        task = asyncio.create_task(self.run_note(submit=wait))
        await entered.wait()
        await self.run_note()
        release.set()
        await task
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.gate.pending_keys(), 0)


def measure():
    """Payload/call counts, not a claim about whole-system runtime."""
    async def run():
        test = LaneDeliveryTests()
        test.setUp()
        try:
            notices = [test.notice() for _ in range(64)]
            before_bytes = sum(len(json.dumps([n], separators=(",", ":")).encode()) for n in notices)
            results = await asyncio.gather(*(test.run_note(n) for n in notices))
            after_bytes = sum(len(json.dumps(ns, separators=(",", ":")).encode()) for _, ns in test.calls)
            return {"scenario": "64 concurrent exact automatic notes, same sender and named lane recipient",
                    "before_submit_calls": 64, "after_submit_calls": len(test.calls),
                    "before_notice_payload_bytes": before_bytes, "after_notice_payload_bytes": after_bytes,
                    "suppressed_repeats": sum(r.get("lane_repeat_count", 0) for r in results),
                    "proof_bundle": lane.guard_status(force=True),
                    "scope": "enqueue payload and submission count; actual peer delivery not claimed"}
        finally:
            test.tearDown()
    return asyncio.run(run())


if __name__ == "__main__":
    if "--measure" in sys.argv:
        print(json.dumps(measure(), indent=2))
    else:
        unittest.main()
