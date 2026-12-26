#!/usr/bin/env python3
"""SG_LANE_SLIM_V1 + SG_LANE_FEWER_CALLS_V1 (claude-fable-sg-tokcalls-1221, 2026-12-21).

sg_lane_slim.py: what a Claude-lane reply body may lose, that every such decision is the proved Rattle guard's
(truth tables of token guard v2.3), and that nothing is lost when the guard is not verified.  The lane's quiet
remote_exec default.  SG_TEST_ROOT (default /opt/goddess) names the tree under test."""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = os.environ.get("SG_TEST_ROOT", "/opt/goddess")
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True
import sg_lane_slim as mod  # noqa: E402
import sg_claude_lane as lane  # noqa: E402

REAL_BUNDLE = Path(os.environ.get("SG_LANE_SLIM_GUARD_DIR") or "/opt/goddess/rattle_token_guard_v23")
SPEC = {  # function -> (arguments in order, the arguments that must be 1; every other one must be 0)
    "dup_field_drop_admit": (["has_primary", "exact_equal", "is_error", "verbose"], ["has_primary", "exact_equal"]),
    "common_field_hoist_admit": (["in_every_record", "equals_shared", "two_or_more_records", "is_error", "verbose"],
                                 ["in_every_record", "equals_shared", "two_or_more_records"]),
    "standing_text_hold_admit": (["shown_before", "same_text", "within_window", "is_blocking", "is_error", "verbose"],
                                 ["shown_before", "same_text", "within_window"]),
    "legacy_section_drop_admit": (["live_present", "live_ok", "legacy_alert", "asked_legacy", "is_error", "verbose"],
                                  ["live_present", "live_ok"]),
    "auto_note_collapse_admit": (["is_auto_note", "same_key", "is_blocking", "is_error", "verbose"],
                                 ["is_auto_note", "same_key"]),
}


def spec_row(flags, ones):
    out = []
    for index in range(1 << len(flags)):
        bits = [(index >> (len(flags) - 1 - i)) & 1 for i in range(len(flags))]
        out.append("1" if all(bit == (1 if flag in ones else 0) for flag, bit in zip(flags, bits)) else "0")
    return "".join(out)


def make_bundle(directory, tables=None, all_verified=True, break_hash=False):
    os.makedirs(directory, exist_ok=True)
    tables = {name: spec_row(*spec) for name, spec in SPEC.items()} if tables is None else tables
    raw = (json.dumps(tables, sort_keys=True) + "\n").encode()
    binary = b"stand-in for the native guard binary (unit tests)\n"
    Path(directory, "admit_tables.json").write_bytes(raw)
    Path(directory, "rattle-mcp-token-guard").write_bytes(binary)
    receipt = {"schema": "test", "crate": "test", "all_verified": all_verified,
               "binary_sha256": hashlib.sha256(binary).hexdigest(),
               "admit_tables_sha256": "0" * 64 if break_hash else hashlib.sha256(raw).hexdigest(),
               "proved_functions": sorted(SPEC)}
    Path(directory, "receipt.json").write_text(json.dumps(receipt))
    return directory


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def expand(obj):
    """Undo the lossless passes: shared record fields, '=$.' references, left-out pair fields."""
    obj = copy.deepcopy(obj)
    obj.pop("_lane", None)

    def resolve(path):
        node = obj
        for part in path.split("."):
            node = node[part]
        return copy.deepcopy(node)

    def walk(node):
        if isinstance(node, dict):
            for key in [k for k in node if k.endswith("_common") and k[:-7] in node]:
                common = node.pop(key)
                records = node[key[:-7]]
                for record in (records.values() if isinstance(records, dict) else records):
                    for field, shared in common.items():
                        if field not in record:
                            record[field] = copy.deepcopy(shared)
                        elif isinstance(shared, dict) and isinstance(record[field], dict):
                            record[field] = {**copy.deepcopy(shared), **record[field]}
            for key, value in list(node.items()):
                if isinstance(value, str) and value.startswith("=$."):
                    node[key] = resolve(value[3:])
                else:
                    walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)
    walk(obj)
    return obj


def canon(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self._saved = (mod.GUARD_DIR, mod.HOLDS, mod.OFF_TOOLS, mod.ENABLED)
        self._saved_notes = (mod._now, mod.DM_SENT, dict(mod._lane_agents), mod.DM_REPEAT_SEC)
        mod.GUARD_DIR = Path(make_bundle(os.path.join(self.tmp.name, "guard")))
        mod.guard_status(force=True)
        self.clock = Clock()
        mod.HOLDS = mod.Holds(900, clock=self.clock)
        mod._now, mod.DM_SENT, mod.DM_REPEAT_SEC = self.clock, mod.Holds(900, clock=self.clock), 900
        mod._lane_agents.clear()
        os.environ.pop("SG_MCP_VERBOSE_OUTPUT", None)

    def tearDown(self):
        mod.GUARD_DIR, mod.HOLDS, mod.OFF_TOOLS, mod.ENABLED = self._saved
        mod._now, mod.DM_SENT, agents, mod.DM_REPEAT_SEC = self._saved_notes
        mod._lane_agents.clear()
        mod._lane_agents.update(agents)
        mod.guard_status(force=True)
        os.environ.pop("SG_MCP_VERBOSE_OUTPUT", None)
        self.tmp.cleanup()

    def body(self, text):
        start = text.index("{") if not text.startswith("{") else 0
        return json.JSONDecoder().raw_decode(text, start)[0]


def memory_batch(n=4, size=400):
    items = [{"slot": 100 + i, "content": ("slot %d " % i) * (size // 8), "empty": False} for i in range(n)]
    return {"count": n, "items": items, "slots": {str(i["slot"]): i["content"] for i in items},
            "empty_slots": [], "mode": "batch"}


def roster():
    peers = [{"state": "live", "age_sec": 1.5 + i, "missed_intervals": 0, "death_confirmed": False,
              "heartbeat_is_progress": False, "future_execution_guaranteed": False, "agent_id": "agent-%d" % i,
              "lifecycle_kind": "ephemeral", "progress_state": "unknown" if i else "no_recent_report",
              "evidence": {"death_confirmed": False, "missed": i % 2}} for i in range(5)]
    collisions = [{"target": "path:/opt/x%d.py" % i, "full_target": "path:/opt/x%d.py" % i, "kind": "path",
                   "agents": {"a": i + 1}, "classification": "unknown_overlap", "exclusive": False,
                   "blocking": False, "authority_effect": "none",
                   "action": "Inspect exact commands, target host and live process identity before a mutation."}
                  for i in range(3)]
    return {"ok": True, "detail": "brief",
            "live": [{"agent_id": "agent-%d" % i, "state": "live" if i < 2 else "observed", "note": None,
                      "lifecycle_kind": "ephemeral"} for i in range(5)],
            "peer_liveness": {"clock_policy": "same-boot monotonic contact age and receipt ordering; server wall-time fallback",
                              "peers": peers, "rule": "Missing heartbeat means unobserved, not dead. Contact is not progress."},
            "agent_lifecycle_policy": {"version": "v1", "peer_job_assignment": "not_permitted",
                                       "instruction": "Complete the user-authorized work. " * 6},
            "collisions": collisions,
            "termination_handoffs": {"feature": "dead_termination_handoff", "enabled": False, "pending_count": 0,
                                     "read_hint": "Legacy interruption records may exist on disk, but nobody inherits them."}}


def agillm(health_ok=False, state="stopped", live_trainer=False, trainer_ok=True):
    return {"summary": "Trainer 906B compact: step 10283 done. " * 4, "primary_model": "AGILLM Binary 512B",
            "agillm512b": {"summary": "Trainer 906B compact: step 10283 done. " * 4,
                           "trainer": {"ok": trainer_ok, "state": "running", "recent_steps": [1, 2, 3]},
                           "serving": {"ok": True, "ready": True, "runtime_revision": "rev " * 60}},
            "legacy_note": "The keys after agillm512b are the legacy 1.1B monitor, whose run stopped on 2026-10-10.",
            "health": {"ok": health_ok, "ready": False, "load_error": None, "model": {"a": "x" * 400}},
            "instance": None, "latest_checkpoint": "ckpt", "step": 3670414, "seen_tok": 1, "loss": None,
            "polled_at": 1.5, "recent_log": ["line %d %s" % (i, "y" * 80) for i in range(15)],
            "recent_log_meta": {"degraded": True, "stale": False, "last_error": "Error: telemetry stale or unavailable",
                                "last_error_at": 1797896067},
            "training_run_state": {"state": state, "live_trainer": live_trainer}}


NOTE = ("[resource-note] agent-x plans to touch your watch d292e189f3 on geth via remote_exec (process on geth) "
        "Intent only; execution and peer read are not confirmed.")


class GuardTests(Base):
    def test_tables_are_the_stated_rule_and_decide(self):
        self.assertTrue(mod.guard_status()["verified"])
        for name, (flags, ones) in SPEC.items():
            self.assertEqual(tuple(flags), mod.GUARD_FUNCS[name])
            for index in range(1 << len(flags)):
                bits = [(index >> (len(flags) - 1 - i)) & 1 for i in range(len(flags))]
                want = all(bit == (1 if flag in ones else 0) for flag, bit in zip(flags, bits))
                self.assertEqual(mod.admit(name, *bits), want, (name, bits))
            self.assertEqual(spec_row(flags, ones).count("1"), 1)

    def test_wrong_arity_and_unknown_function_keep(self):
        self.assertFalse(mod.admit("dup_field_drop_admit", 1, 1, 0))
        self.assertFalse(mod.admit("no_such_function", 1, 1))

    def test_the_decision_is_the_tables_not_python(self):
        # a bundle whose (hash-consistent) table says "never": nothing is dropped although the facts allow it
        never = {name: "0" * (1 << len(spec[0])) for name, spec in SPEC.items()}
        mod.GUARD_DIR = Path(make_bundle(os.path.join(self.tmp.name, "never"), tables=never))
        mod.guard_status(force=True)
        self.assertTrue(mod.guard_status()["verified"])
        text = json.dumps(memory_batch(), separators=(",", ":"))
        self.assertIsNone(mod.slim_block("memory_read", text, scope="c"))

    def test_unverified_bundle_drops_nothing(self):
        text = json.dumps(memory_batch(), separators=(",", ":"))
        self.assertIsNotNone(mod.slim_block("memory_read", text, scope="c"))
        for kind, kwargs in (("hash", {"break_hash": True}), ("receipt", {"all_verified": False}),
                             ("size", {"tables": {name: "01" for name in SPEC}})):
            mod.GUARD_DIR = Path(make_bundle(os.path.join(self.tmp.name, kind), **kwargs))
            status = mod.guard_status(force=True)
            self.assertFalse(status["verified"], kind)
            self.assertIsNone(mod.slim_block("memory_read", text, scope="c"), kind)
        mod.GUARD_DIR = Path(self.tmp.name, "missing")
        self.assertEqual(mod.guard_status(force=True).get("reason"), "bundle_missing")
        self.assertIsNone(mod.slim_block("memory_read", text, scope="c"))
        self.assertIsNone(mod.slim_block("chat_roster", json.dumps(roster()), scope="c"))


@unittest.skipUnless((REAL_BUNDLE / "receipt.json").is_file(), "token guard v2.3 bundle not installed here")
class RealBundleTests(unittest.TestCase):
    def test_installed_bundle_verifies_and_matches_the_proved_rule(self):
        saved = mod.GUARD_DIR
        try:
            mod.GUARD_DIR = REAL_BUNDLE
            status = mod.guard_status(force=True)
            self.assertTrue(status["verified"], status)
            receipt = json.loads((REAL_BUNDLE / "receipt.json").read_text())
            self.assertTrue(receipt["all_verified"])
            tables = json.loads((REAL_BUNDLE / "admit_tables.json").read_text())
            for name, (flags, ones) in SPEC.items():
                self.assertIn(name, receipt["proved_functions"])
                self.assertEqual(tables[name], spec_row(flags, ones), name)
            rejected = [s["name"] for s in receipt["steps"] if s.get("expected_rejection") and s.get("accepted")]
            self.assertIn("mutant_dup_drop_without_equal", rejected)
            self.assertIn("mutant_hold_blocking_text", rejected)
            for name in ("theorem", "typing"):
                self.assertTrue(any(s["name"] == name and s["returncode"] == 0 for s in receipt["steps"]), name)
        finally:
            mod.GUARD_DIR = saved
            mod.guard_status(force=True)

    def test_native_binary_prints_the_same_tables(self):
        out = subprocess.run([str(REAL_BUNDLE / "rattle-mcp-token-guard"), "dump-tables"], capture_output=True,
                             text=True, check=True, timeout=10).stdout.split()
        tables = json.loads((REAL_BUNDLE / "admit_tables.json").read_text())
        self.assertEqual(out, [tables[name] for name in SPEC])


class MemoryReadTests(Base):
    def test_batch_duplicate_goes_and_items_stay(self):
        obj = memory_batch()
        text = json.dumps(obj, separators=(",", ":"))
        out = mod.slim_block("memory_read", text, scope="c")
        new = self.body(out)
        self.assertEqual(new["items"], obj["items"])
        self.assertIsInstance(new["slots"], str)
        self.assertLess(len(out), len(text) * 0.6)
        self.assertIsNone(mod.slim_block("memory_read", out, scope="c"))  # its own output is left alone

    def test_a_slot_that_differs_is_kept(self):
        obj = memory_batch()
        obj["slots"]["101"] = obj["slots"]["101"] + " (other text)"
        new = self.body(mod.slim_block("memory_read", json.dumps(obj), scope="c"))
        self.assertEqual(new["slots"], {"101": obj["slots"]["101"]})
        self.assertIn("slots_omitted", new)

    def test_preview_and_compressed_batches_drop_the_copy_too(self):
        for mode, n, size in (("preview_120", 4, 120), ("compressed", 20, 16)):  # bodies under MIN_CHARS stay as sent
            obj = memory_batch(n=n, size=size)
            obj["mode"] = mode
            text = json.dumps(obj, separators=(",", ":"))
            new = self.body(mod.slim_block("memory_read", text, scope="c"))
            self.assertEqual(new["items"], obj["items"], mode)
            self.assertEqual(new["slots"], "=items[].content", mode)
            self.assertEqual(new["mode"], mode)

    def test_other_modes_and_unequal_preview_slots_are_kept(self):
        obj = memory_batch()
        obj["mode"] = "single"
        self.assertIsNone(mod.slim_block("memory_read", json.dumps(obj), scope="c"))
        obj = memory_batch(size=120)
        obj["mode"] = "preview_120"
        obj["slots"]["102"] = "different"
        new = self.body(mod.slim_block("memory_read", json.dumps(obj), scope="c"))
        self.assertEqual(new["slots"], {"102": "different"})

    def test_single_read_error_reply_and_verbose_are_untouched(self):
        self.assertIsNone(mod.slim_block("memory_read", json.dumps({"slot": 5, "content": "x" * 900}), scope="c"))
        obj = memory_batch()
        self.assertIsNone(mod.slim_block("memory_read", json.dumps(obj), scope="c", is_error=True))
        self.assertIsNone(mod.slim_block("memory_read", json.dumps(dict(obj, error="boom")), scope="c"))
        os.environ["SG_MCP_VERBOSE_OUTPUT"] = "1"
        self.assertIsNone(mod.slim_block("memory_read", json.dumps(obj), scope="c"))

    def test_wrapped_call_is_recognised_by_shape_other_tools_are_not(self):
        text = json.dumps(memory_batch(), separators=(",", ":"))
        self.assertIsNotNone(mod.slim_block("sg_mcp", text, scope="c"))
        for tool in ("remote_exec", "vast_ssh_exec", "mcp_batch", "command_history_search", ""):
            self.assertIsNone(mod.slim_block(tool, text, scope="c"), tool)
        mod.OFF_TOOLS = frozenset({"memory_read"})
        self.assertIsNone(mod.slim_block("memory_read", text, scope="c"))
        self.assertIsNone(mod.slim_block("sg_mcp", text, scope="c"))


class CommonAndHoldTests(Base):
    def test_first_roster_reply_is_lossless(self):
        obj = roster()
        out = mod.slim_block("chat_roster", json.dumps(obj, separators=(",", ":")), scope="caller")
        new = self.body(out)
        self.assertNotIn("_held", new)
        self.assertIn("collisions_common", new)
        self.assertIn("peers_common", new["peer_liveness"])
        restored = expand(new)
        for record in restored["collisions"]:
            record.setdefault("full_target", record["target"])
        self.assertEqual(canon(restored), canon(obj))

    def test_roster_detail_full_is_left_alone(self):
        obj = dict(roster(), detail="full")
        for _ in range(2):
            self.assertIsNone(mod.slim_block("chat_roster", json.dumps(obj), scope="caller"))

    def test_a_record_with_its_own_value_keeps_it(self):
        obj = roster()
        obj["collisions"][1]["blocking"] = True
        new = self.body(mod.slim_block("chat_roster", json.dumps(obj), scope="caller"))
        self.assertIs(new["collisions"][1]["blocking"], True)
        self.assertNotIn("blocking", new["collisions"][0])
        self.assertIs(new["collisions_common"]["blocking"], False)
        self.assertEqual(new["peer_liveness"]["peers"][0]["progress_state"], "no_recent_report")

    def test_a_field_missing_from_one_record_is_never_shared(self):
        obj = roster()
        del obj["collisions"][2]["classification"]
        new = self.body(mod.slim_block("chat_roster", json.dumps(obj), scope="caller"))
        self.assertNotIn("classification", new["collisions_common"])
        self.assertEqual(new["collisions"][0]["classification"], "unknown_overlap")
        self.assertNotIn("classification", new["collisions"][2])

    def test_differing_objects_are_never_shared_whole(self):
        records = [{"id": i, "tools": {"remote_exec": 5}} for i in range(4)] + [{"id": 9, "tools": {"shell": 2}}]
        ctx = mod._Ctx("chat_roster", "c", False, False)
        common, out = mod._common_fields(records, ctx)
        self.assertNotIn("tools", common)
        self.assertEqual([r["tools"] for r in out], [r["tools"] for r in records])

    def test_standing_text_once_per_caller_then_held_then_again(self):
        text = json.dumps(roster(), separators=(",", ":"))
        first = self.body(mod.slim_block("chat_roster", text, scope="caller"))
        self.assertIn("agent_lifecycle_policy", first)
        second = self.body(mod.slim_block("chat_roster", text, scope="caller"))
        self.assertNotIn("agent_lifecycle_policy", second)
        self.assertIn("agent_lifecycle_policy", second["_held"])
        self.assertIn("peer_liveness.rule", second["_held"])
        other = self.body(mod.slim_block("chat_roster", text, scope="another caller"))
        self.assertIn("agent_lifecycle_policy", other)                       # per caller
        nobody = self.body(mod.slim_block("chat_roster", text, scope=""))
        self.assertIn("agent_lifecycle_policy", nobody)                      # an unknown caller is never "shown"
        self.assertIn("agent_lifecycle_policy", self.body(mod.slim_block("chat_roster", text, scope="")))
        self.clock.now += 901
        again = self.body(mod.slim_block("chat_roster", text, scope="caller"))
        self.assertIn("agent_lifecycle_policy", again)                       # at least every HOLD_SEC

    def test_changed_or_blocking_standing_text_is_shown(self):
        obj = roster()
        mod.slim_block("chat_roster", json.dumps(obj), scope="caller")
        obj["termination_handoffs"]["pending_count"] = 2
        new = self.body(mod.slim_block("chat_roster", json.dumps(obj), scope="caller"))
        self.assertEqual(new["termination_handoffs"]["pending_count"], 2)
        self.assertNotIn("termination_handoffs", new["_held"])
        obj = roster()
        obj["agent_lifecycle_policy"]["instruction"] = "STOP all work on vast:1 until Scott says go. " * 3
        for _ in range(3):
            new = self.body(mod.slim_block("chat_roster", json.dumps(obj), scope="caller"))
            self.assertIn("STOP", new["agent_lifecycle_policy"]["instruction"])
        for words in ("HOLD", "BLOCKED", "REFUSED", "CRITICAL", "DO NOT", 'x "blocking":true', "directive/advise"):
            self.assertTrue(mod.is_blocking("a " + words + " b"), words)
        self.assertFalse(mod.is_blocking("advisory only: peer_job_assignment not_permitted; watch/advise 1ee2e12ecc"))

    def test_block_prefix_and_suffix_survive_and_resources_line_is_held(self):
        head = "[\u231a23:34:44 UK] | LAPTOP: PowerShell hidden\n"
        tail = ("\n[resources] STEERING OVERLAPS geth agents=a,b (1h) | PROCESS ADVISORIES watch/advise f67ae8501d "
                "gpu:vast:1:all by a (18m); +24 more - details: resource_check / experiment(action=list)\n[pauses] none")
        text = head + json.dumps(roster(), separators=(",", ":")) + tail
        first = mod.slim_block("chat_roster", text, scope="caller")
        self.assertTrue(first.startswith(head))
        self.assertTrue(first.endswith(tail))
        later = tail.replace("(1h)", "(2h)").replace("(18m)", "(31m)").replace("+24 more", "+25 more")
        second = mod.slim_block("chat_roster", head + json.dumps(roster(), separators=(",", ":")) + later, scope="caller")
        self.assertTrue(second.startswith(head))
        self.assertIn("\n[resources] unchanged since last shown to you", second)
        self.assertNotIn("STEERING OVERLAPS", second)
        self.assertTrue(second.endswith("\n[pauses] none"))
        changed = later.replace("f67ae8501d", "0123456789")
        third = mod.slim_block("chat_roster", head + json.dumps(roster(), separators=(",", ":")) + changed, scope="caller")
        self.assertIn("0123456789", third)                                   # a new note id is news

    def test_coord_edit_read_recent_edits_once_per_file(self):
        def read(path, start):
            return {"ok": True, "path": path, "revision": "a" * 64, "current_revision": "a" * 64, "total_lines": 700,
                    "start_line": start, "content": "line\n" * 30,
                    "recent_edits": [{"agent_id": "x%d" % i, "base_revision": "%064d" % i, "before_revision": "%064d" % i,
                                      "revision": "%064d" % (i + 1), "message": "m" * 200, "status": "applied",
                                      "rebased": False} for i in range(5)],
                    "workflow": "Edit this snapshot freely. Apply with base_revision and a unique request_id; no claim is needed."}
        one = self.body(mod.slim_block("coord_edit_read", json.dumps(read("/opt/a.py", 1)), scope="c"))
        self.assertEqual(len(one["recent_edits"]), 5)
        self.assertEqual((one["revision"], one["current_revision"]), ("a" * 64, "a" * 64))   # copied into apply: kept
        self.assertEqual(one["content"], "line\n" * 30)
        two = self.body(mod.slim_block("coord_edit_read", json.dumps(read("/opt/a.py", 31)), scope="c"))
        self.assertNotIn("recent_edits", two)
        self.assertEqual(two["_held"], ["recent_edits", "workflow"])
        self.assertEqual(two["content"], "line\n" * 30)
        other_file = self.body(mod.slim_block("coord_edit_read", json.dumps(read("/opt/b.py", 1)), scope="c"))
        self.assertIn("recent_edits", other_file)


class LegacyAndNotesTests(Base):
    def test_legacy_bulk_goes_and_every_error_stays(self):
        obj = agillm()
        new = self.body(mod.slim_block("agillm_status", json.dumps(obj), scope="c"))
        for key in ("health", "recent_log", "recent_log_meta", "legacy_note", "step"):
            self.assertNotIn(key, new)
        digest = new["legacy_1_1b"]
        self.assertEqual(digest["last_error"], "Error: telemetry stale or unavailable")
        self.assertIs(digest["degraded"], True)
        self.assertIs(digest["health"]["ok"], False)
        self.assertEqual(digest["state"], "stopped")
        self.assertEqual(new["agillm512b"]["trainer"], obj["agillm512b"]["trainer"])
        self.assertEqual(new["agillm512b"]["summary"], "=$.summary")

    def test_legacy_block_stays_when_it_is_not_stopped_or_the_live_part_is_unwell(self):
        for obj in (agillm(live_trainer=True), agillm(state="running"), agillm(trainer_ok=False)):
            out = mod.slim_block("agillm_status", json.dumps(obj), scope="c")
            new = self.body(out) if out else obj
            self.assertIn("recent_log", new)
            self.assertEqual(new["health"], obj["health"])

    def test_identical_automatic_notes_collapse_and_nothing_else(self):
        notes = [{"ts": "23:3%d" % i, "type": "dm", "from": "agent-x", "msg": NOTE, "id": i} for i in range(4)]
        notes.insert(1, {"ts": "23:32", "type": "dm", "from": "agent-x", "msg": "Hi, V5 goes live within the hour.", "id": 50})
        notes.append({"ts": "23:40", "type": "dm", "from": "agent-y", "msg": NOTE, "id": 60})
        notes.append({"ts": "23:41", "type": "dm", "from": "agent-x", "msg": "Hi, V5 goes live within the hour.", "id": 61})
        obj = {"count": len(notes), "total_pending": len(notes), "remaining": 0, "notifications": notes}
        new = self.body(mod.slim_block("chat_inbox", json.dumps(obj), scope="c"))
        got = new["notifications"]
        self.assertEqual(len(got), 4)
        self.assertEqual((got[0]["repeats"], got[0]["last_ts"], got[0]["id"]), (4, "23:33", 0))
        self.assertEqual([n["id"] for n in got], [0, 50, 60, 61])
        self.assertEqual(new["count"], len(notes))
        self.assertNotIn("repeats", got[1])
        self.assertNotIn("repeats", got[3])

    def test_a_note_that_names_a_stop_is_never_collapsed(self):
        stop = NOTE + " STOP: do not restart the trainer."
        notes = [{"ts": "1", "type": "dm", "from": "a", "msg": stop, "id": i} for i in range(3)]
        obj = {"count": 3, "total_pending": 3, "remaining": 0, "notifications": notes, "pad": "x" * 300}
        self.assertIsNone(mod.slim_block("chat_inbox", json.dumps(obj), scope="c"))


class AutoNoteSourceTests(Base):
    """filter_auto_notes: what the gateway is about to queue as messages."""

    def note(self, to="lane-agent", msg=NOTE, **extra):
        return dict({"to": to, "msg": msg}, **extra)

    def test_identical_note_to_a_lane_agent_is_queued_once_per_window(self):
        mod.note_lane_agent("lane-agent")
        first = [self.note()]
        self.assertIs(mod.filter_auto_notes("agent-x", first), first)            # the first one goes out
        self.assertEqual(mod.filter_auto_notes("agent-x", [self.note()]), [])    # the identical repeat does not
        self.assertEqual(mod.filter_auto_notes("agent-x", [self.note(), self.note(to="std-agent")]),
                         [self.note(to="std-agent")])
        other_text = self.note(msg=NOTE.replace("d292e189f3", "0123456789"))
        self.assertEqual(mod.filter_auto_notes("agent-x", [other_text]), [other_text])   # another watch: news
        self.assertEqual(len(mod.filter_auto_notes("agent-y", [self.note()])), 1)        # another sender: news
        self.clock.now += 901
        self.assertEqual(len(mod.filter_auto_notes("agent-x", [self.note()])), 1)        # again after the window
        self.assertEqual(mod.filter_auto_notes("agent-x", [self.note()]), [])

    def test_standard_lane_agents_and_every_other_message_pass(self):
        mod.note_lane_agent("lane-agent")
        for _ in range(3):
            for notice in (self.note(to="std-agent"),                                       # never seen on the lane
                           self.note(msg="Hi, V5 goes live within the hour."),             # a real message
                           self.note(tool="chat_send", to="general"),                      # a channel post
                           self.note(msg=NOTE + " STOP: do not restart the trainer.")):    # names a stop
                given = [notice]
                self.assertIs(mod.filter_auto_notes("agent-x", given), given, notice)
        self.clock.now += mod.LANE_AGENT_SEC + 1                                            # no lane reply for a day
        for _ in range(2):
            given = [self.note()]
            self.assertIs(mod.filter_auto_notes("agent-x", given), given)

    def test_unverified_guard_switch_and_bad_input_pass_everything(self):
        mod.note_lane_agent("lane-agent")
        mod.filter_auto_notes("agent-x", [self.note()])
        mod.GUARD_DIR = Path(self.tmp.name, "missing")
        mod.guard_status(force=True)
        given = [self.note()]
        self.assertIs(mod.filter_auto_notes("agent-x", given), given)
        mod.GUARD_DIR = Path(make_bundle(os.path.join(self.tmp.name, "guard2")))
        mod.guard_status(force=True)
        mod.DM_REPEAT_SEC = 0
        self.assertIs(mod.filter_auto_notes("agent-x", given), given)
        mod.DM_REPEAT_SEC = 900
        for bad in (None, [], "x", [None, 5, {"to": 1, "msg": 2}]):
            self.assertIs(mod.filter_auto_notes("agent-x", bad), bad)


class GatewayAndLaneTests(unittest.TestCase):
    def test_only_the_lane_finish_calls_the_module(self):
        source = Path(ROOT, "unified_mcp_v5.py").read_text(encoding="utf-8")
        if "_lane_slim" not in source:
            self.skipTest("gateway hook not installed in this tree")
        tree = ast.parse(source)
        callers, users = [], []
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for inner in ast.walk(node):
                    if isinstance(inner, ast.Call):
                        func = inner.func
                        if isinstance(func, ast.Name) and func.id == "_claude_lane_slim_bodies":
                            callers.append(node.name)
                        if (isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name)
                                and func.value.id == "_lane_slim"):
                            users.append(node.name)
        self.assertEqual(callers, ["_claude_lane_finish"])
        self.assertEqual(sorted(set(users)), ["_claude_lane_slim_bodies"])
        self.assertEqual(source.count("_lane_slim.slim_block("), 1)
        self.assertEqual(source.count("_lane_slim.filter_auto_notes("), 0)
        self.assertEqual(source.count("_lane_note_delivery.submit_auto_notes("), 1)

    def test_quiet_remote_exec_default(self):
        if not hasattr(lane, "QUIET_DEFAULTS"):
            self.skipTest("lane module without SG_LANE_FEWER_CALLS_V1")
        args, note = lane.default_args("remote_exec", {"server": "mcp", "command": "true"})
        self.assertEqual((args["delay"], note), (20, ""))
        for explicit in (0, 5, 20):
            given = {"server": "mcp", "command": "true", "delay": explicit}
            args, note = lane.default_args("remote_exec", given)
            self.assertIs(args, given)
            self.assertEqual(note, "")
        for tool in ("shell", "vast_ssh_exec", "remote_read", "memory_read"):
            given = {"x": 1}
            self.assertEqual(lane.default_args(tool, given), (given, ""))
        args, note = lane.default_args("mcp_status", {})
        self.assertEqual((args, note), ({"compact": True}, "compact=true"))


if __name__ == "__main__":
    unittest.main()

