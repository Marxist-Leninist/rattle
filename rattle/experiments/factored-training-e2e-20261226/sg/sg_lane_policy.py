"""Exact static-policy caching admitted by a checked Rattle predicate.

Known values are a reviewed allowlist, not a heuristic classification of prose.
Any change to those values loses the exception. First use, anonymous callers,
active alerts, errors, expiry, verbose mode and missing proof bundles retain it.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path

BUNDLE = Path(os.environ.get("SG_LANE_POLICY_GUARD_DIR") or "/opt/goddess/rattle_policy_guard_v1")
STATIC_DIGESTS = {'chat_roster:agent_lifecycle_policy': '102b955967147a79c7e13cd2221df44bf6ba3419ffa502ff2c371e1435790dd6', 'chat_roster:policy': 'a15fe22e5d5688d42d721fb1a259961cd8204b352466c2212e565595b489bda4', 'chat_roster:more': 'd3ebe3050d7da13d3a53f6b0a920d80eafb373952f68231383bedd0e992ea38d', 'chat_roster:collision_hint': 'dec631fd4d996adc01d6f33a786975d6038a1ac8f65079e4460538ab1dda543c', 'chat_roster:termination_handoffs': 'db587fa0eb3acf5c67cd61ce6743a72e218c470b8e1b2b8a0ba1e92eb2b3c574', 'chat_roster:peer_liveness.clock_policy': 'd5d53dcb02985a43cbadb7ceda186b734d27ba16dd077128f2999bfb5fb098fc', 'chat_roster:peer_liveness.rule': 'c1dd0a990201bedd92716b2182ab6eeb9e8f645b43207d53ed87844bc853589c', 'chat_roster:activity.coordination_semantics': '26e1c5e722eeabf5ddefb05e3b60a781682104311eba704bf374ac426c3de2ee', 'chat_roster:activity.source': 'ac6d055123535b1658e835cbb53790e435259f8526147daf7313b120a700fe18', 'chat_roster:observed_contacts.semantics': '731b72231e0a8c6d08af21bb53f5fb8ab40fec5128c0cb52b7e013beec660397', 'chat_coord_topics:policy': 'a15fe22e5d5688d42d721fb1a259961cd8204b352466c2212e565595b489bda4', 'chat_coord_topics:termination_handoffs': 'db587fa0eb3acf5c67cd61ce6743a72e218c470b8e1b2b8a0ba1e92eb2b3c574'}
_lock = threading.Lock()
_cache = {"until": 0.0, "table": "", "status": {"verified": False}}


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def status(force=False):
    now = time.monotonic()
    with _lock:
        if not force and now < _cache["until"]:
            return dict(_cache["status"])
        table = ""
        try:
            receipt = json.loads((BUNDLE / "policy_receipt.json").read_text())
            hashes = receipt["sha256"]
            files = ("policy_guard.theorem", "policy_guard.typing", "policy_guard.so", "policy_tables.json")
            verified = (receipt.get("all_verified") is True
                        and receipt.get("native_boolean_cases") == 256
                        and "policy_hold_admit" in receipt.get("proved_functions", [])
                        and all(_sha(BUNDLE / file) == hashes[file] for file in files))
            candidate = json.loads((BUNDLE / "policy_tables.json").read_text()).get("policy_hold_admit")
            verified = verified and isinstance(candidate, str) and len(candidate) == 256 and set(candidate) <= {"0", "1"}
            if verified:
                table = candidate
            result = {"verified": bool(verified), "bundle": str(BUNDLE), "schema": receipt.get("schema"),
                      "predicate": "policy_hold_admit", "native_sha256": hashes.get("policy_guard.so")}
        except Exception as exc:
            result = {"verified": False, "bundle": str(BUNDLE), "reason": type(exc).__name__}
        _cache.update(until=now+30, table=table, status=result)
        return dict(result)


def admit(*flags):
    try:
        if len(flags) != 8 or not status()["verified"]:
            return False
        with _lock:
            table = _cache["table"]
        index = 0
        for flag in flags:
            index = (index << 1) | bool(flag)
        return table[index] == "1"
    except Exception:
        return False


def known_static(tool, path, text):
    expected = STATIC_DIGESTS.get(str(tool)+":"+str(path))
    return bool(expected and hashlib.sha256(text.encode("utf-8")).hexdigest() == expected)


def active_alert(obj, tool, is_blocking=None):
    """Conservative current-event signal; exact static policies are not events."""
    def visit(value, path=""):
        canonical = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        if known_static(tool, path, canonical):
            return False
        if isinstance(value, dict):
            for key, item in value.items():
                lower = str(key).lower()
                if lower in {"urgent", "critical", "blocking", "blocked", "stop", "hold", "active_pause"} and item:
                    return True
                if lower in {"error", "errors", "alerts", "directives", "active_pauses"} and item and type(item) is not int:
                    return True
                if visit(item, path+"."+str(key) if path else str(key)):
                    return True
        elif isinstance(value, list):
            return any(visit(item, path+"[]") for item in value)
        elif isinstance(value, str) and callable(is_blocking):
            return bool(is_blocking(value))
        return False
    try:
        return visit(obj)
    except Exception:
        return True
