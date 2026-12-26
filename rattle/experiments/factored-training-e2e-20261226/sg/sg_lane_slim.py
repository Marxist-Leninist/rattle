"""SG_LANE_SLIM_V1 (2026-12-21, claude-fable-sg-tokcalls-1221): smaller reply bodies for Claude-lane clients.

Owner, 2026-12-21 (third request that day): SG MCP should cost a Claude client fewer tokens and fewer tool calls.
The Claude lane (sg_claude_lane.py) cut the banners and the exec envelopes.  This module does the bodies of the
status and coordination tools, which the lane only minified.  Measured on live replies before it (cl100k_base):
memory_read of 10 slots 6,355 tokens (every slot body twice), chat_roster detail=brief 5,064, agillm_status 3,904,
coord_edit_read of 30 lines 2,518 (1,100 of them the same recent_edits list on every read).

sg_reply_slim.py (claude-desktop-sg-token-eff) is a separate module behind the lane's shape hook: it drops the
memory_read duplicate and slims command_history_search rows.  When it has already removed slots{} this module finds
nothing to do there; without it this module removes the duplicate itself.

It is called from the last step of the outermost dispatch of a Claude-lane request (unified_mcp_v5.py
_claude_lane_finish) and from nowhere else: the standard lane, nested dispatches, mcp_batch rows and every internal
consumer keep the reply as it is.  What it does to the JSON body of a listed tool:

  dup     a value that is byte-identical to another field of the same reply becomes a reference to it or is left
          out (memory_read batch: slots{} repeats items[].content; a collision's full_target equals its target;
          a policy object listed twice in one reply)
  common  a field that every record of a list has, with one value in at least half of them, is written once in a
          "<list>_common" object before the list and left out of the records that carry exactly that value; a
          record with another value keeps its own (collision records repeat ten constant fields, peer records
          nine).  Lossless: a record's missing field is the shared one.
  hold    standing text (policy and how-to blocks with the same words on every call; coord_edit_read's
          recent_edits of an unchanged file; the "[resources]" digest line) is given to a caller once, again
          whenever it changes and at least every HOLD_SEC; in between "_held" names what was left out.
          Text that names a stop, hold, block or refusal is never held.
  legacy  agillm_status: the fields of the stopped 1.1B monitor (the reply's own legacy_note calls them that),
          when the live 512B section is present and healthy and the legacy fields show no running trainer.
          Its state and every error it carries stay, word for word, in "legacy_1_1b".
  notes   automatic "[resource-note] X plans to touch your watch W" notifications repeating one sender and one
          text are shown once with "repeats" and "last_ts".  At the source (filter_auto_notes, called where the
          gateway queues such a note): the identical note from the same sender to an agent that uses the Claude
          lane is not queued again for DM_REPEAT_SEC.  Agents on the standard lane get every note as before.

Every one of these decisions is read from a truth table that the build dumped out of the compiled, proved Rattle
functions of token guard v2.3 (GUARD_DIR: theorem and typing receipts, rejected mutants, native binary, tables).
Python only measures the facts (is the copy byte-equal, was the text shown, is this an error reply) and looks the
decision up.  A missing bundle, a hash that does not match the receipt, or a table of the wrong size: nothing is
dropped.  An error reply, a body over 1 MiB, a shape this module does not know, SG_MCP_VERBOSE_OUTPUT=1: unchanged.
A slimmed body is used only when it is shorter than the original.  "_lane" in the body says what was done.

Switches (read at import; a change needs a gateway restart):
  SG_LANE_SLIM=off              everything off
  SG_LANE_SLIM_OFF=tool,tool    off for these tools
  SG_LANE_SLIM_HOLD_SEC=900     repeat held standing text at least this often (30..86400)
  SG_LANE_SLIM_GUARD_DIR        the guard bundle (default /opt/goddess/rattle_token_guard_v23)
  SG_LANE_SLIM_DM_REPEAT_SEC=900  how long an identical automatic note to a lane agent is not queued again (0 = off)
"""
from __future__ import annotations

import collections
import copy
import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path

try:
    import sg_lane_policy as _lane_policy
except Exception:
    _lane_policy = None

VERSION = "1.0.0"
MAX_CHARS = 1048576
MIN_CHARS = 300


def _env_bool(name, default):
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    return str(raw).strip().lower() not in ("0", "false", "off", "no")


def _env_int(name, default, low, high):
    try:
        return max(low, min(high, int(str(os.environ.get(name, default)).strip())))
    except (TypeError, ValueError):
        return default


ENABLED = _env_bool("SG_LANE_SLIM", True)
OFF_TOOLS = frozenset(part.strip().lower() for part in (os.environ.get("SG_LANE_SLIM_OFF") or "").split(",")
                      if part.strip())
HOLD_SEC = _env_int("SG_LANE_SLIM_HOLD_SEC", 900, 30, 86400)
GUARD_DIR = Path(os.environ.get("SG_LANE_SLIM_GUARD_DIR") or "/opt/goddess/rattle_token_guard_v23")
DM_REPEAT_SEC = _env_int("SG_LANE_SLIM_DM_REPEAT_SEC", 900, 0, 86400)
LANE_AGENT_SEC = 86400      # an agent counts as a lane agent this long after its last Claude-lane reply
GUARD_RECHECK_SEC = 30.0

# The proved functions this module asks, with the order of their 0/1 arguments.  A table row is 2**n characters;
# the first argument is the most significant bit of the index (rattle-mcp-token-guard dump-tables).
GUARD_FUNCS = {
    "dup_field_drop_admit": ("has_primary", "exact_equal", "is_error", "verbose"),
    "common_field_hoist_admit": ("in_every_record", "equals_shared", "two_or_more_records", "is_error",
                                 "verbose"),
    "standing_text_hold_admit": ("shown_before", "same_text", "within_window", "is_blocking", "is_error",
                                 "verbose"),
    "legacy_section_drop_admit": ("live_present", "live_ok", "legacy_alert", "asked_legacy", "is_error",
                                  "verbose"),
    "auto_note_collapse_admit": ("is_auto_note", "same_key", "is_blocking", "is_error", "verbose"),
}

_stats = collections.Counter()
_guard_lock = threading.Lock()
_guard = {"until": 0.0, "key": None, "status": None, "tables": {}}


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def guard_status(force=False):
    """Verify the guard bundle against its receipt and load the admit tables.  Never raises.

    Verified means: the receipt says all_verified, the native binary and the table file have the receipt's
    sha256, and every function this module asks is listed as proved with a table of exactly 2**n characters."""
    receipt_path = GUARD_DIR / "receipt.json"
    tables_path = GUARD_DIR / "admit_tables.json"
    binary_path = GUARD_DIR / "rattle-mcp-token-guard"
    now = time.monotonic()
    with _guard_lock:
        if not force and _guard["status"] is not None and now < _guard["until"]:
            return _guard["status"]
    try:
        key = tuple((p.stat().st_mtime_ns, p.stat().st_size) for p in (receipt_path, tables_path, binary_path))
    except OSError:
        status = {"verified": False, "reason": "bundle_missing", "bundle_dir": str(GUARD_DIR)}
        with _guard_lock:
            _guard.update(until=now + GUARD_RECHECK_SEC, key=None, status=status, tables={})
        return status
    with _guard_lock:
        if not force and _guard["key"] == key and _guard["status"] is not None:
            _guard["until"] = now + GUARD_RECHECK_SEC
            return _guard["status"]
    tables = {}
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        raw = tables_path.read_bytes()
        loaded = json.loads(raw.decode("utf-8"))
        tables_sha = hashlib.sha256(raw).hexdigest()
        binary_sha = _sha256_file(binary_path)
        proved = set(receipt.get("proved_functions") or ())
        ok = (receipt.get("all_verified") is True and isinstance(loaded, dict)
              and tables_sha == receipt.get("admit_tables_sha256")
              and binary_sha == receipt.get("binary_sha256"))
        if ok:
            for name, flags in GUARD_FUNCS.items():
                row = loaded.get(name)
                if not (name in proved and isinstance(row, str) and len(row) == 1 << len(flags)
                        and set(row) <= {"0", "1"}):
                    ok = False
                    break
                tables[name] = row
        status = {"verified": bool(ok), "version": VERSION, "bundle_dir": str(GUARD_DIR),
                  "schema": receipt.get("schema"), "crate": receipt.get("crate"),
                  "binary_sha256": binary_sha, "admit_tables_sha256": tables_sha,
                  "theorem_sha256": receipt.get("theorem_sha256"), "typing_sha256": receipt.get("typing_sha256"),
                  "functions": sorted(tables) if ok else []}
        if not ok:
            status["reason"] = "receipt_hash_or_table_mismatch"
            tables = {}
    except Exception as exc:
        status = {"verified": False, "reason": type(exc).__name__, "bundle_dir": str(GUARD_DIR)}
        tables = {}
    with _guard_lock:
        _guard.update(until=now + GUARD_RECHECK_SEC, key=key, status=status, tables=tables)
    return status


def admit(name, *flags):
    """The proved function `name` on these 0/1 facts, read from its dumped truth table.  False (keep everything)
    when the bundle is not verified, the function is unknown, or the number of facts is not the function's."""
    try:
        guard_status()
        table = _guard["tables"].get(name)
        if table is None or len(table) != 1 << len(flags):
            _stats["guard_unavailable"] += 1
            return False
        index = 0
        for flag in flags:
            index = (index << 1) | (1 if flag else 0)
        hit = table[index] == "1"
        _stats[("admit:" if hit else "keep:") + name] += 1
        return hit
    except Exception:
        _stats["errors"] += 1
        return False


def verbose_output():
    return str(os.environ.get("SG_MCP_VERBOSE_OUTPUT", "")).strip().lower() in ("1", "true", "yes", "on")


# ------------------------------------------------------------------------------------------- what was shown

class Holds:
    """What standing text each caller was last given, and when.  In memory, bounded, hashed keys.  A caller the
    gateway cannot tell apart (empty scope) is never treated as having been shown anything."""

    def __init__(self, seconds, max_keys=16384, clock=time.monotonic):
        self.seconds = float(seconds)
        self.max_keys = int(max_keys)
        self.clock = clock
        self._state = collections.OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def _h(text):
        return hashlib.sha256(str(text).encode("utf-8", "replace")).hexdigest()[:24]

    def check(self, scope, key, text):
        """(shown_before, same_text, within_window) of `text` under `key` for this caller.  Changes nothing."""
        if not scope:
            return False, False, False
        with self._lock:
            state = self._state.get(self._h(str(scope) + "\0" + str(key)))
        if state is None:
            return False, False, False
        elapsed = self.clock() - state[1]
        return True, state[0] == self._h(text), 0 <= elapsed < self.seconds

    def mark(self, scope, key, text):
        if not scope:
            return
        hashed = self._h(str(scope) + "\0" + str(key))
        with self._lock:
            self._state[hashed] = (self._h(text), self.clock())
            self._state.move_to_end(hashed)
            while len(self._state) > self.max_keys:
                self._state.popitem(last=False)

    def size(self):
        return len(self._state)


HOLDS = Holds(HOLD_SEC)

# Standing text that names any of these is never held back, whatever else is true of it.
_BLOCKING_RE = re.compile(
    r"\b(?:STOP|STOPPED|HOLD|HALT|BLOCK|BLOCKED|BLOCKING|REFUSED|DENIED|FORBIDDEN|CRITICAL|EMERGENCY|URGENT|"
    r"STAND-DOWN|DO NOT)\b|\b(?:directive|handoff|objection)/|\"(?:blocking|exclusive|stop|hold)\":true"
    r"|\"error\":(?!null|\"\"|false)", re.IGNORECASE)


def is_blocking(text):
    try:
        return bool(_BLOCKING_RE.search(str(text)))
    except Exception:
        return True


def is_error_body(obj):
    """Does this JSON body report an error?  (The MCP isError flag is passed in separately.)"""
    if not isinstance(obj, dict):
        return False
    if obj.get("ok") is False or obj.get("isError") is True or obj.get("success") is False:
        return True
    if obj.get("error") not in (None, "", False):
        return True
    return str(obj.get("status") or "").lower() in ("error", "failed", "refused", "denied")


# --------------------------------------------------------------------------------------------------- passes

def _dumps(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _canon(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _same(a, b):
    """Byte-equal as JSON: 1, 1.0 and true are three different values."""
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    return _canon(a) == _canon(b)


def _get(obj, path):
    """(parent dict, key, value) of a dotted path of dict keys, or None."""
    parent, key, value = None, None, obj
    for part in path.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        parent, key, value = value, part, value[part]
    return parent, key, value


class _Ctx:
    __slots__ = ("tool", "scope", "is_error", "verbose", "used", "held", "marks", "pairs", "urgent")

    def __init__(self, tool, scope, is_error, verbose):
        self.tool, self.scope, self.is_error, self.verbose = tool, scope, bool(is_error), bool(verbose)
        self.used, self.held, self.marks, self.pairs = set(), [], [], {}
        self.urgent = False


def _common_fields(records, ctx, depth=0):
    """(common, records) for a list of dict records.  A field that every record has, whose most frequent value is
    in at least half of the records (and in two or more), goes to `common`; each record that carries exactly that
    value loses the field, every other record keeps its own.  A field whose values are all non-empty dicts is
    looked into one level deep.  An object or a list is shared whole only when it is identical in every record.
    Reading rule: a record's missing field is the shared one; objects merge one level deep."""
    count = len(records)
    common, nested = {}, {}
    for key in list(records[0].keys()):
        if not all(key in record for record in records):
            continue
        values = [record[key] for record in records]
        tally = collections.Counter(_canon(value) for value in values)
        text, times = tally.most_common(1)[0]
        shared = next(value for value in values if _canon(value) == text)
        # an object or a list is shared whole only when every record has exactly it: a reader merges objects one
        # level deep, so a record must never keep a different object under a key that is shared whole
        if times >= 2 and (times == count or (times * 2 >= count and not isinstance(shared, (dict, list)))):
            common[key] = shared
        elif depth < 1 and all(isinstance(value, dict) and value for value in values):
            sub_common, sub_records = _common_fields(values, ctx, depth + 1)
            if sub_common:
                nested[key] = (sub_common, sub_records)
    if not common and not nested:
        return {}, records
    out, left = [], 0
    for index, record in enumerate(records):
        slim = {}
        for key, value in record.items():
            if key in nested:
                if nested[key][1][index]:
                    slim[key] = nested[key][1][index]
            elif key in common and admit("common_field_hoist_admit", True, _same(value, common[key]), count >= 2,
                                         ctx.is_error, ctx.verbose):
                left += 1
            else:
                slim[key] = value
        out.append(slim)
    if not left and not nested:
        return {}, records
    for key, (sub_common, _) in nested.items():
        common[key] = sub_common
    return common, out


def _hoist_at(obj, path, ctx, keyed=False):
    """common: the records at `path` (a list of dicts; keyed=True: a dict of dicts) lose the fields they share
    (_common_fields); the shared values go to '<name>_common' right before the list."""
    found = _get(obj, path)
    if not found:
        return
    parent, key, value = found
    if keyed:
        if not (isinstance(value, dict) and len(value) >= 2 and all(isinstance(v, dict) and v for v in value.values())):
            return
        names, records = list(value.keys()), list(value.values())
    else:
        if not (isinstance(value, list) and len(value) >= 2 and all(isinstance(v, dict) and v for v in value)):
            return
        names, records = None, value
    if key + "_common" in parent:
        return
    common, stripped = _common_fields(records, ctx)
    if not common:
        return
    new_value = dict(zip(names, stripped)) if keyed else stripped
    if len(_dumps(new_value)) + len(_dumps(common)) + len(key) + 12 >= len(_dumps(value)):
        return
    rebuilt = {}
    for k, v in parent.items():
        if k == key:
            rebuilt[key + "_common"] = common
            rebuilt[key] = new_value
        else:
            rebuilt[k] = v
    parent.clear()
    parent.update(rebuilt)
    ctx.used.add("common")


def _drop_pair(records, primary, dup, ctx):
    """dup: in each record, `dup` is left out when it is byte-equal to `primary` of the same record."""
    dropped = 0
    for record in records if isinstance(records, list) else ():
        if isinstance(record, dict) and dup in record:
            has = primary in record
            equal = has and _same(record[dup], record[primary])
            if admit("dup_field_drop_admit", has, equal, ctx.is_error, ctx.verbose):
                del record[dup]
                dropped += 1
    if dropped:
        ctx.pairs[dup] = primary
        ctx.used.add("pair")


def _ref_same(obj, primary_path, dup_path, ctx, min_chars=40):
    """dup: the value at dup_path becomes '=$.primary_path' when it is byte-equal to the value there."""
    primary, dup = _get(obj, primary_path), _get(obj, dup_path)
    has = primary is not None
    if dup is None:
        return
    equal = has and _same(primary[2], dup[2]) and len(_dumps(dup[2])) >= min_chars
    if admit("dup_field_drop_admit", has, equal, ctx.is_error, ctx.verbose):
        dup[0][dup[1]] = "=$." + primary_path
        ctx.used.add("ref")


def _hold_at(obj, path, ctx, extra="", min_chars=40):
    """hold: the standing text at `path` is left out when this caller was given the same text less than HOLD_SEC
    ago and it names no stop, hold or refusal; otherwise it stays and is recorded as shown."""
    found = _get(obj, path)
    if not found:
        return
    parent, key, value = found
    text = _canon(value)
    if len(text) < min_chars:
        return
    gate_key = ctx.tool + ":" + path + ("|" + extra if extra else "")
    shown, same, within = HOLDS.check(ctx.scope, gate_key, text)
    known_static = _lane_policy is not None and _lane_policy.known_static(ctx.tool, path, text)
    if known_static:
        hold = _lane_policy.admit(True, bool(ctx.scope), shown, same, within, ctx.urgent, ctx.is_error, ctx.verbose)
    else:
        hold = admit("standing_text_hold_admit", shown, same, within, is_blocking(text), ctx.is_error, ctx.verbose)
    if hold:
        del parent[key]
        ctx.held.append(path)
        ctx.used.add("held")
    else:
        ctx.marks.append((gate_key, text))


_AUTO_NOTE_RE = re.compile(
    r"\[resource-note\] (\S+) (?:plans to touch|touched) your watch ([0-9a-f]{6,40}) on (\S+) via (\S+)")


def _collapse_notes(messages, ctx):
    """notes: automatic resource-note notifications with one sender and one text are shown once, with 'repeats'
    and 'last_ts'.  Returns the new list, or None when nothing was collapsed."""
    if not isinstance(messages, list) or len(messages) < 2:
        return None
    kept, first, changed = [], {}, False
    for message in messages:
        text = message.get("msg") if isinstance(message, dict) else None
        auto = isinstance(text, str) and bool(_AUTO_NOTE_RE.match(text))
        key = (str(message.get("from")), str(message.get("type")), text) if auto else None
        same = key is not None and key in first
        if admit("auto_note_collapse_admit", auto, same, auto and is_blocking(text), ctx.is_error, ctx.verbose):
            head = first[key]
            head["repeats"] = int(head.get("repeats", 1)) + 1
            if message.get("ts") is not None:
                head["last_ts"] = message.get("ts")
            changed = True
            continue
        if key is not None and key not in first:
            message = dict(message)
            first[key] = message
        kept.append(message)
    if not changed:
        return None
    ctx.used.add("notes")
    return kept


# ------------------------------------------------------------------ automatic notes to lane agents, at the source

_now = time.monotonic
_agents_lock = threading.Lock()
_lane_agents = collections.OrderedDict()   # resource-note actor name -> when it last received a Claude-lane reply
DM_SENT = Holds(max(1, DM_REPEAT_SEC))


def note_lane_agent(agent_id):
    """Remember that this agent reads its replies on the Claude lane (it has just been sent one).  Never raises."""
    try:
        name = str(agent_id or "").strip()
        if not name:
            return
        with _agents_lock:
            _lane_agents[name] = _now()
            _lane_agents.move_to_end(name)
            while len(_lane_agents) > 4096:
                _lane_agents.popitem(last=False)
    except Exception:
        pass


def is_lane_agent(agent_id):
    try:
        with _agents_lock:
            seen = _lane_agents.get(str(agent_id or "").strip())
        return seen is not None and 0 <= (_now() - seen) < LANE_AGENT_SEC
    except Exception:
        return False


def filter_auto_notes(sender, notices):
    """The notices the gateway is about to queue as messages ([{"to", "msg", ...}]) without identical automatic
    repeats to Claude-lane agents.

    An automatic resource-note intent ("[resource-note] X plans to touch your watch W on H via T ...") addressed to
    an agent that uses the Claude lane is left out when the same sender queued that agent the same text less than
    DM_REPEAT_SEC ago (measured 2026-12-21: one watch drew twelve identical notes in eight minutes; they buried the
    one real message of the thread).  The first note, a note whose text differs in any way, a note to an agent on
    the standard lane, a channel post, any other message and any text naming a stop are passed through.  The
    decision is the guard's auto_note_collapse_admit.  Returns the list itself when nothing is left out; never
    raises."""
    try:
        if not ENABLED or not DM_REPEAT_SEC or not isinstance(notices, list) or not notices:
            return notices
        kept, dropped, verbose = [], 0, verbose_output()
        for notice in notices:
            text = notice.get("msg") if isinstance(notice, dict) else None
            to = notice.get("to") if isinstance(notice, dict) else None
            auto = (isinstance(text, str) and isinstance(to, str) and notice.get("tool", "chat_dm") == "chat_dm"
                    and bool(_AUTO_NOTE_RE.match(text)) and is_lane_agent(to))
            if auto:
                key = "dm:" + str(sender) + ":" + hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:20]
                shown, same, within = DM_SENT.check(to, key, text)
                if admit("auto_note_collapse_admit", True, shown and same and within, is_blocking(text), False,
                         verbose):
                    dropped += 1
                    continue
                DM_SENT.mark(to, key, text)
            kept.append(notice)
        if not dropped:
            return notices
        _stats["auto_notes_not_requeued"] += dropped
        return kept
    except Exception:
        _stats["errors"] += 1
        return notices


# ---------------------------------------------------------------------------------------------- tool shapes

def _is_memory_batch(obj):
    # batch, compressed and preview_<N> replies all carry slots{} next to items[] (each drop is still checked equal)
    mode = obj.get("mode")
    return ((mode in ("batch", "compressed") or (isinstance(mode, str) and mode.startswith("preview_")))
            and isinstance(obj.get("items"), list) and isinstance(obj.get("slots"), dict) and "count" in obj)


def _slim_memory_read(obj, ctx):
    """memory_read batch: slots{} holds every body a second time; items[] (ordered, with 'empty') stays."""
    if not _is_memory_batch(obj):
        return
    by_slot = {}
    for item in obj["items"]:
        if isinstance(item, dict) and "slot" in item and isinstance(item.get("content"), str):
            by_slot.setdefault(str(item["slot"]), item["content"])
    kept, dropped = {}, 0
    for key, value in obj["slots"].items():
        has = str(key) in by_slot
        equal = has and isinstance(value, str) and value == by_slot[str(key)]
        if admit("dup_field_drop_admit", has, equal, ctx.is_error, ctx.verbose):
            dropped += 1
        else:
            kept[key] = value
    if not dropped:
        return
    if kept:
        obj["slots"] = kept
        obj["slots_omitted"] = "%d entries byte-equal to items[].content of the same slot" % dropped
    else:
        obj["slots"] = "=items[].content"
    ctx.used.add("slots")


_AGILLM_LEGACY_KEYS = ("legacy_note", "health", "instance", "latest_checkpoint", "step", "seen_tok", "loss",
                       "polled_at", "recent_log", "recent_log_meta", "training_run_state")
_AGILLM_HEALTH_KEYS = ("ok", "ready", "warming", "busy", "load_error", "error", "status", "reason")
_AGILLM_META_KEYS = ("last_error", "last_error_at", "degraded", "stale", "available")
_AGILLM_STOPPED = (None, "", "stopped", "retired", "idle")
# How a caller gets back what a pass leaves out, besides X-SG-Lane: standard: chat_roster detail=full is never
# slimmed; agillm_health and agillm_training_log show the 1.1B monitor; coord_edit_history lists a file's edits;
# memory_read items[] carries every slot body; held standing text returns by itself after HOLD_SEC.
_AGILLM_HOLDS = ("agillm512b.estimates_note", "agillm512b.serving.runtime_revision", "agillm512b.serving.limits",
                 "agillm512b.trainer.legacy_int8")


def _is_agillm_status(obj):
    return isinstance(obj.get("agillm512b"), dict) and isinstance(obj.get("legacy_note"), str)


def _slim_agillm_status(obj, ctx):
    """agillm_status: the bulk of the stopped 1.1B monitor goes; its state and every error it carries stay."""
    if not _is_agillm_status(obj):
        return
    _ref_same(obj, "summary", "agillm512b.summary", ctx)
    for path in _AGILLM_HOLDS:
        _hold_at(obj, path, ctx)
    live = obj["agillm512b"]
    trainer, serving = live.get("trainer"), live.get("serving")
    live_present = isinstance(trainer, dict) and isinstance(serving, dict)
    live_ok = live_present and trainer.get("ok") is True and serving.get("ok") is True
    health = obj.get("health") if isinstance(obj.get("health"), dict) else {}
    run = obj.get("training_run_state") if isinstance(obj.get("training_run_state"), dict) else {}
    meta = obj.get("recent_log_meta") if isinstance(obj.get("recent_log_meta"), dict) else {}
    # an alert here = the "legacy" trainer is not stopped after all; then every field stays
    legacy_alert = bool(run.get("live_trainer")) or run.get("state") not in _AGILLM_STOPPED
    if not admit("legacy_section_drop_admit", live_present, live_ok, legacy_alert,
                 "agillm_status_legacy" in OFF_TOOLS, ctx.is_error, ctx.verbose):
        return
    digest = {"omitted": "details of the stopped 1.1B monitor (health, recent_log, counters): agillm_health and "
                         "agillm_training_log show them, or X-SG-Lane: standard"}
    if run.get("state"):
        digest["state"] = run["state"]
    kept = {key: health[key] for key in _AGILLM_HEALTH_KEYS if key in health}
    if kept:
        digest["health"] = kept
    for key in _AGILLM_META_KEYS:
        if meta.get(key) is not None:
            digest[key] = meta[key]
    for key in ("error", "last_error"):
        if run.get(key) not in (None, ""):
            digest["run_" + key] = run[key]
    rebuilt, placed = {}, False
    for key, value in obj.items():
        if key in _AGILLM_LEGACY_KEYS:
            if not placed:
                rebuilt["legacy_1_1b"] = digest
                placed = True
            continue
        rebuilt[key] = value
    obj.clear()
    obj.update(rebuilt)
    ctx.used.add("legacy")


_ROSTER_LISTS = ("live", "suspect", "peer_liveness.peers", "activity.agents", "collisions", "topics",
                 "recovery_topics", "coordination_topics.topics", "coordination_topics.contributors",
                 "coordination_topics.recovery_topics", "observed_contacts.one_shot_clients")
_ROSTER_HOLDS = ("agent_lifecycle_policy", "termination_handoffs", "collision_hint", "policy", "more",
                 "client_compatibility", "coordination_policy", "static_connector_gateway",
                 "coordination_health.hints", "coordination_topics.lifecycle",
                 "coordination_topics.coordination_policy", "peer_liveness.clock_policy", "peer_liveness.help",
                 "peer_liveness.rule", "activity.coordination_semantics", "activity.source",
                 "observed_contacts.semantics")


def _is_roster(obj):
    return ("peer_liveness" in obj and "agent_lifecycle_policy" in obj
            and ("live" in obj or "live_agents" in obj))


def _slim_chat_roster(obj, ctx):
    """chat_roster detail=brief|summary.  detail=full is the caller asking for the raw checkpoints: left alone."""
    if not _is_roster(obj) or obj.get("detail") == "full":
        return
    _drop_pair(obj.get("collisions"), "target", "full_target", ctx)
    _ref_same(obj, "coordination_policy", "coordination_topics.coordination_policy", ctx)
    for path in _ROSTER_HOLDS:
        _hold_at(obj, path, ctx)
    for path in _ROSTER_LISTS:
        _hoist_at(obj, path, ctx)
    _hoist_at(obj, "live_agents", ctx, keyed=True)


def _is_catchup(obj):
    return "channels" in obj and "cursor_advanced" in obj and "notification_count" in obj


def _slim_chat_catchup(obj, ctx):
    if not _is_catchup(obj):
        return
    for path in ("termination_handoffs", "author_contact.note", "notifications_note"):
        _hold_at(obj, path, ctx)
    new = _collapse_notes(obj.get("notifications"), ctx)
    if new is not None:
        obj["notifications"] = new
    threads = obj.get("dms")
    for thread in threads.values() if isinstance(threads, dict) else ():
        if isinstance(thread, dict):
            new = _collapse_notes(thread.get("messages"), ctx)
            if new is not None:
                thread["messages"] = new


def _is_inbox(obj):
    return isinstance(obj.get("notifications"), list) and "total_pending" in obj


def _slim_chat_inbox(obj, ctx):
    if not _is_inbox(obj):
        return
    new = _collapse_notes(obj["notifications"], ctx)
    if new is not None:
        obj["notifications"] = new


def _is_edit_read(obj):
    return "revision" in obj and "path" in obj and ("content" in obj or "symbols" in obj) and "total_lines" in obj


def _slim_coord_edit_read(obj, ctx):
    """coord_edit_read: recent_edits is the same list on every ranged read of an unchanged file.  revision and
    current_revision both stay as they are: an agent copies them into coord_edit_apply."""
    if not _is_edit_read(obj):
        return
    _hold_at(obj, "recent_edits", ctx, extra=str(obj.get("path") or ""))
    _hold_at(obj, "workflow", ctx)
    _drop_pair(obj.get("recent_edits"), "base_revision", "before_revision", ctx)
    _hoist_at(obj, "recent_edits", ctx)


def _is_coord_topics(obj):
    return ("schema_version" in obj and "topics" in obj
            and (("contributors" in obj and "topic_coverage_counts" in obj)
                 or (obj.get("detail") in ("brief", "summary") and "counts" in obj and "termination_handoffs" in obj)))


def _slim_chat_coord_topics(obj, ctx):
    if not _is_coord_topics(obj) or obj.get("detail") == "full":
        return
    for path in ("lifecycle", "coordination_policy", "policy", "termination_handoffs"):
        _hold_at(obj, path, ctx)
    for path in ("topics", "contributors", "recovery_topics"):
        _hoist_at(obj, path, ctx)


def _is_experiment_list(obj):
    return isinstance(obj.get("experiments"), list) and "count" in obj and "verdict" not in obj


def _slim_experiment(obj, ctx):
    if _is_experiment_list(obj):
        _hoist_at(obj, "experiments", ctx)


def _is_resource_check(obj):
    return "verdict" in obj and "matches" in obj and "calls" in obj and "advisory_only" in obj


def _slim_resource_check(obj, ctx):
    if not _is_resource_check(obj):
        return
    _hold_at(obj, "hint", ctx)
    for path in ("calls", "matches", "experiments"):
        _hoist_at(obj, path, ctx)


# tool -> (shape test, slimmer).  A direct call must carry the tool's name AND pass the shape test; a call wrapped
# in sg_mcp / backend_call / overlord is recognised by the shape test alone.
SPECS = {
    "memory_read": (_is_memory_batch, _slim_memory_read),
    "agillm_status": (_is_agillm_status, _slim_agillm_status),
    "chat_roster": (_is_roster, _slim_chat_roster),
    "chat_catchup": (_is_catchup, _slim_chat_catchup),
    "chat_inbox": (_is_inbox, _slim_chat_inbox),
    "coord_edit_read": (_is_edit_read, _slim_coord_edit_read),
    "chat_coord_topics": (_is_coord_topics, _slim_chat_coord_topics),
    "experiment": (_is_experiment_list, _slim_experiment),
    "resource_check": (_is_resource_check, _slim_resource_check),
}
WRAPPERS = frozenset({"sg_mcp", "backend_call", "overlord"})

_RESOURCES_LINE_RE = re.compile(r"\n\[resources\] [^\n]*")
_RESOURCES_HELD = "\n[resources] unchanged since last shown to you (resource_check lists all)"
_RESOURCES_AGES_RE = re.compile(r"\b\d+(?=[smhd]\b)|(?<=\+)\d+(?= more)")
_JSON_LINE_RE = re.compile(r"(?m)^\{")
_DECODER = json.JSONDecoder()


def _gate_resources(suffix, ctx):
    """hold: the '[resources]' digest line right after the JSON body (ages do not count as a change)."""
    found = _RESOURCES_LINE_RE.match(suffix)
    if not found:
        return suffix
    line = found.group(0)[1:]
    norm = _RESOURCES_AGES_RE.sub("#", line)
    shown, same, within = HOLDS.check(ctx.scope, "resources-line", norm)
    if admit("standing_text_hold_admit", shown, same, within, is_blocking(line), ctx.is_error, ctx.verbose):
        ctx.used.add("resources")
        return _RESOURCES_HELD + suffix[found.end():]
    ctx.marks.append(("resources-line", norm))
    return suffix


def _legend(ctx):
    parts = []
    if "common" in ctx.used:
        parts.append("X_common = shared fields of the X records (a record's own field wins; objects merge one level)")
    if "slots" in ctx.used:
        parts.append("slots = byte-equal to items[].content of the same slot")
    if "ref" in ctx.used:
        parts.append('"=$.p" = same value as field p')
    for dup, primary in ctx.pairs.items():
        parts.append("%s left out where equal to %s" % (dup, primary))
    if "held" in ctx.used:
        parts.append("_held = unchanged standing text shown to you earlier (again on change or in %d min)"
                     % max(1, HOLD_SEC // 60))
    if "notes" in ctx.used:
        parts.append("repeats = identical automatic notes shown once")
    return "; ".join(parts) + "; full reply: X-SG-Lane: standard" if parts else ""


def slim_obj(tool, obj, scope="", is_error=False, wrapped=False):
    """(new object, ctx) for one parsed reply body, or (None, ctx) when nothing applies.  obj is not changed."""
    name = str(tool or "").strip().lower()
    ctx = _Ctx(name, scope, bool(is_error) or is_error_body(obj), verbose_output())
    if not isinstance(obj, dict) or "_lane" in obj:
        return None, ctx
    spec = None
    if wrapped:
        for candidate, (test, fn) in SPECS.items():
            if candidate not in OFF_TOOLS and test(obj):
                spec, ctx.tool = (test, fn), candidate
                break
    elif name in SPECS and name not in OFF_TOOLS and SPECS[name][0](obj):
        spec = SPECS[name]
    if spec is None:
        return None, ctx
    if _lane_policy is not None:
        ctx.urgent = _lane_policy.active_alert(obj, ctx.tool, is_blocking)
    work = copy.deepcopy(obj)
    spec[1](work, ctx)
    if not ctx.used:
        return None, ctx
    if ctx.held:
        work["_held"] = ctx.held
    legend = _legend(ctx)
    if legend:
        work["_lane"] = legend
    return work, ctx


def slim_block(tool, text, scope="", is_error=False):
    """One text block of a Claude-lane reply with its JSON body slimmed, or None to leave the block as it is.

    The block may start with stamp and banner lines and may end with annotation lines; they are kept byte for
    byte (the '[resources]' digest line follows the hold rule).  Never raises."""
    try:
        if not ENABLED or not isinstance(text, str) or not (MIN_CHARS <= len(text) <= MAX_CHARS):
            return None
        name = str(tool or "").strip().lower()
        wrapped = name in WRAPPERS
        if (name not in SPECS and not wrapped) or name in OFF_TOOLS:
            return None
        found = _JSON_LINE_RE.search(text)
        if not found:
            return None
        start = found.start()
        try:
            obj, end = _DECODER.raw_decode(text, start)
        except ValueError:
            return None
        if not isinstance(obj, dict):
            return None
        _stats["seen"] += 1
        new_obj, ctx = slim_obj(name, obj, scope=scope, is_error=is_error, wrapped=wrapped)
        suffix = text[end:]
        new_suffix = _gate_resources(suffix, ctx) if (new_obj is not None or name in SPECS) else suffix
        out = None
        if new_obj is not None or new_suffix != suffix:
            body = _dumps(new_obj) if new_obj is not None else text[start:end]
            candidate = text[:start] + body + new_suffix
            candidate.encode("utf-8")  # a lone surrogate would not survive the transport: keep the block
            if len(candidate) < len(text):
                out = candidate
        for key, shown in ctx.marks:  # whatever went out in full is now "shown" (also when nothing was slimmed)
            HOLDS.mark(ctx.scope, key, shown)
        if out is None:
            return None
        _stats["slimmed"] += 1
        _stats["chars_before"] += len(text)
        _stats["chars_after"] += len(out)
        return out
    except Exception:
        _stats["errors"] += 1
        return None


def stats():
    try:
        status = dict(guard_status())
    except Exception:
        status = {"verified": False}
    return {"version": VERSION, "enabled": ENABLED, "hold_seconds": HOLD_SEC, "off_tools": sorted(OFF_TOOLS),
            "tools": sorted(SPECS), "guard": status, "holds": HOLDS.size(), "lane_agents": len(_lane_agents),
            "dm_repeat_seconds": DM_REPEAT_SEC,
            "counters": {str(key): int(value) for key, value in sorted(_stats.items())}}

