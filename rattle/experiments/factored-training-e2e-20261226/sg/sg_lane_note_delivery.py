"""Rattle-admitted automatic note repeats, committed after durable enqueue.

The Rattle guard decides whether an exact automatic note may be coalesced.
Python supplies measured facts and serializes overlapping enqueue attempts.
This module claims queue acceptance only, never delivery or a peer read.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import threading
import weakref
from contextlib import asynccontextmanager


class NoteDeliveryGate:
    """Bounded, event-loop-local locks; unrelated note identities stay parallel.

    The lock covers a single durable enqueue, not peer delivery. A busy or full
    lock registry falls through to the existing durable outbox, which retains
    its own idempotence. Failures never become evidence that a note was queued.
    """

    def __init__(self, max_keys=4096, wait_seconds=0.15):
        self.max_keys = max(1, int(max_keys))
        self.wait_seconds = max(0.0, float(wait_seconds))
        self._loops = weakref.WeakKeyDictionary()
        self._registry_lock = threading.Lock()

    @asynccontextmanager
    async def _ordered_locks(self, keys):
        loop = asyncio.get_running_loop()
        keys = sorted(set(keys))
        entries, acquired = [], []
        with self._registry_lock:
            registry = self._loops.setdefault(loop, {})
            missing = sum(key not in registry for key in keys)
            if len(registry) + missing <= self.max_keys:
                for key in keys:
                    entry = registry.setdefault(key, [asyncio.Lock(), 0])
                    entry[1] += 1
                    entries.append((key, entry))
        if len(entries) != len(keys):
            yield False
            return
        locked = False
        try:
            deadline = loop.time() + self.wait_seconds
            for _, entry in entries:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    break
                try:
                    await asyncio.wait_for(entry[0].acquire(), remaining)
                except asyncio.TimeoutError:
                    break
                acquired.append(entry[0])
            locked = len(acquired) == len(entries)
            yield locked
        finally:
            for lock in reversed(acquired):
                lock.release()
            with self._registry_lock:
                for key, entry in entries:
                    entry[1] -= 1
                    if entry[1] == 0 and registry.get(key) is entry:
                        del registry[key]

    def pending_keys(self):
        with self._registry_lock:
            return sum(len(registry) for registry in self._loops.values())

    @staticmethod
    def _identity(sender, notice, lane):
        if not isinstance(notice, dict):
            return None
        text, to = notice.get("msg"), notice.get("to")
        if not (isinstance(text, str) and isinstance(to, str) and to.strip()
                and notice.get("tool", "chat_dm") == "chat_dm"
                and lane._AUTO_NOTE_RE.match(text) and lane.is_lane_agent(to)):
            return None
        # Keep the existing cache namespace compatible with prior observations.
        key = "dm:" + str(sender) + ":" + hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:20]
        lock_key = hashlib.sha256(json.dumps([str(sender), to, text], ensure_ascii=True).encode()).hexdigest()
        return to, key, text, lock_key

    @staticmethod
    def _complete_acceptance(result, count):
        """Aggregate receipts cannot identify partial failures: mark none of those."""
        if not isinstance(result, dict) or not count:
            return False
        if (result.get("error") not in (None, "", False) or result.get("ok") is False
                or result.get("capacity_shed", 0) or result.get("capacity_superseded", 0)):
            return False
        accepted, coalesced = result.get("accepted", 0), result.get("coalesced", 0)
        return (type(accepted) is int and type(coalesced) is int
                and accepted >= 0 and coalesced >= 0 and accepted + coalesced == count)

    async def submit(self, sender, notices, submit, lane):
        submitted = False
        async def submit_once(actual_sender, actual_notices):
            nonlocal submitted
            submitted = True
            return await submit(actual_sender, actual_notices)
        try:
            return await self._submit(sender, notices, submit_once, lane)
        except Exception:
            if submitted:
                raise
            return await submit_once(sender, notices)

    async def _submit(self, sender, notices, submit, lane):
        # All fall-through paths call the underlying submit at most once.
        if not (lane.ENABLED and lane.DM_REPEAT_SEC and isinstance(notices, list) and notices):
            return await submit(sender, notices)
        try:
            identities = [self._identity(sender, notice, lane) for notice in notices]
            keys = [identity[3] for identity in identities if identity is not None]
            verbose = lane.verbose_output()
        except Exception:
            return await submit(sender, notices)
        if not keys:
            return await submit(sender, notices)
        async with self._ordered_locks(keys) as locked:
            if not locked:
                return await submit(sender, notices)
            kept, remember, in_batch, dropped = [], [], set(), 0
            for notice, identity in zip(notices, identities):
                if identity is not None:
                    to, key, text, lock_key = identity
                    shown, same, within = lane.DM_SENT.check(to, key, text)
                    prior = (shown and same and within) or lock_key in in_batch
                    if lane.admit("auto_note_collapse_admit", True, prior, lane.is_blocking(text), False, verbose):
                        dropped += 1
                        continue
                    remember.append((to, key, text))
                    in_batch.add(lock_key)
                kept.append(notice)
            if not kept:
                lane._stats["auto_notes_not_requeued"] += dropped
                return {"accepted": 0, "coalesced": 0, "lane_repeat": True,
                        "lane_repeat_count": dropped, "execution_blocked": False}
            # Cancellation, exceptions, incomplete receipts and capacity shedding
            # all leave the confirmed cache untouched. No automatic retry here.
            result = await submit(sender, kept)
            if self._complete_acceptance(result, len(kept)):
                for to, key, text in remember:
                    lane.DM_SENT.mark(to, key, text)
            if dropped and isinstance(result, dict):
                lane._stats["auto_notes_not_requeued"] += dropped
                result = {**result, "lane_repeat_count": dropped}
            return result


GATE = NoteDeliveryGate()


async def submit_auto_notes(sender, notices, submit, lane=None):
    if lane is None:
        import sg_lane_slim as lane
    return await GATE.submit(sender, notices, submit, lane)
