#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Opt-in Python ctypes driver for zero-axiom proved `librattle_dblock_idle_v1_proved.so`.

Provides exact C-ABI wrappers for:
  - `decide(...)`       -> 0 (IDLE_WAIT), 1 (RUN_LOCAL_DBLOCK), 2 (RUN_BRIDGE_REPLAY)
  - `credit(...)`       -> strict separation of unique new tokens vs replayed tokens
  - `edm_params(...)`   -> proved EDM c_skip in [0,1] and clamped loss weight
  - `trust_region(...)` -> proved cosine-drift gate + norm cap multiplier in [0,1]
  - `mem_budget_ok(...)`-> proved 4 GB VRAM headroom gate
"""
from __future__ import annotations

import ctypes
from pathlib import Path

ACTION_IDLE_WAIT = 0
ACTION_LOCAL_DBLOCK = 1
ACTION_BRIDGE_REPLAY = 2


class RattleDBlockIdleGovernor:
    def __init__(self, so_path: str | Path):
        self.so_path = Path(so_path)
        lib = ctypes.CDLL(str(self.so_path))
        u64 = ctypes.c_uint64
        lib.rattle_dblock_idle_decide.argtypes = [u64] * 16
        lib.rattle_dblock_idle_decide.restype = u64
        lib.rattle_dblock_credit_unique.argtypes = [u64, u64, u64]
        lib.rattle_dblock_credit_unique.restype = u64
        lib.rattle_dblock_credit_total.argtypes = [u64, u64, u64]
        lib.rattle_dblock_credit_total.restype = u64
        lib.rattle_dblock_edm_cskip_q16.argtypes = [u64, u64]
        lib.rattle_dblock_edm_cskip_q16.restype = u64
        lib.rattle_dblock_edm_loss_weight_q16.argtypes = [u64, u64, u64]
        lib.rattle_dblock_edm_loss_weight_q16.restype = u64
        lib.rattle_dblock_trust_region_q16.argtypes = [u64, u64, u64, u64, u64]
        lib.rattle_dblock_trust_region_q16.restype = u64
        lib.rattle_dblock_mem_budget_ok.argtypes = [u64, u64, u64, u64, u64]
        lib.rattle_dblock_mem_budget_ok.restype = u64
        self._lib = lib

    def decide(
        self,
        *,
        connected: bool,
        session_ok: bool,
        base_ok: bool,
        pending_fresh: bool,
        pending_sync: bool,
        delta_sent_for_base: bool,
        age_ms: int,
        idle_ms: int,
        bridge_replays_used: int,
        fresh_bridge_steps: int,
        replay_steps: int,
        local_shard_ready: bool,
        local_dblock_steps: int,
        local_step_cap: int,
        prelude_age_steps: int,
        max_prelude_age: int,
    ) -> int:
        return int(
            self._lib.rattle_dblock_idle_decide(
                int(bool(connected)), int(bool(session_ok)), int(bool(base_ok)),
                int(bool(pending_fresh)), int(bool(pending_sync)), int(bool(delta_sent_for_base)),
                max(0, int(age_ms)), max(0, int(idle_ms)),
                max(0, int(bridge_replays_used)), max(0, int(fresh_bridge_steps)), max(0, int(replay_steps)),
                int(bool(local_shard_ready)), max(0, int(local_dblock_steps)), max(0, int(local_step_cap)),
                max(0, int(prelude_age_steps)), max(0, int(max_prelude_age)),
            )
        )

    def credit(self, hub_fresh_tok: int, local_dblock_tok: int, replay_tok: int) -> dict[str, int]:
        uniq = int(self._lib.rattle_dblock_credit_unique(hub_fresh_tok, local_dblock_tok, replay_tok))
        tot = int(self._lib.rattle_dblock_credit_total(hub_fresh_tok, local_dblock_tok, replay_tok))
        return {
            "hub_fresh_tokens": int(hub_fresh_tok),
            "local_dblock_tokens": int(local_dblock_tok),
            "replay_tokens": int(replay_tok),
            "unique_new_tokens": uniq,
            "total_processed_tokens": tot,
        }

    def edm_params(self, sigma: float, sigma_data: float = 1.0, max_weight: float = 4.0) -> tuple[float, float]:
        sq = max(1310, min(524288, int(round(sigma * 65536.0))))
        dq = max(16384, min(131072, int(round(sigma_data * 65536.0))))
        mq = max(65536, min(524288, int(round(max_weight * 65536.0))))
        c_skip = self._lib.rattle_dblock_edm_cskip_q16(sq, dq) / 65536.0
        loss_w = self._lib.rattle_dblock_edm_loss_weight_q16(sq, dq, mq) / 65536.0
        return c_skip, loss_w

    def trust_region(self, idle_norm: float, hub_norm: float, max_ratio: float, cos_val: float, min_cos: float = 0.0) -> float:
        in_q = max(0, min(100000000, int(round(idle_norm * 65536.0))))
        hn_q = max(0, min(100000000, int(round(hub_norm * 65536.0))))
        mr_q = max(0, min(65536, int(round(max_ratio * 65536.0))))
        cs = max(0, min(20000, int(round((cos_val + 1.0) * 10000.0))))
        ms = max(0, min(20000, int(round((min_cos + 1.0) * 10000.0))))
        return self._lib.rattle_dblock_trust_region_q16(in_q, hn_q, mr_q, cs, ms) / 65536.0

    def mem_budget_ok(self, bridge_slots: int, slot_bytes: int, prelude_bytes: int, shard_bytes: int, free_budget_bytes: int) -> bool:
        return bool(self._lib.rattle_dblock_mem_budget_ok(bridge_slots, slot_bytes, prelude_bytes, shard_bytes, free_budget_bytes))
