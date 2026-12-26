"""Opt-in public catchup on coordination registration, through the existing API.

No private inbox access, cursor advancement, message acknowledgement or new
identity derivation occurs here. Successful registration is retained if the
read fails; its error is visible in coord_sync, with the existing next call.
"""
from __future__ import annotations
import asyncio
import copy
import json


def _body(block):
    if not isinstance(block, dict) or block.get("type") != "text":
        return None
    text = block.get("text")
    if not isinstance(text, str):
        return None
    decoder = json.JSONDecoder()
    for start in (0, text.find("\n{")+1):
        if start < 0 or start >= len(text) or text[start] != "{":
            continue
        try:
            value, end = decoder.raw_decode(text, start)
            if isinstance(value, dict):
                return text, start, end, value
        except ValueError:
            pass
    return None


async def attach(response, args, fetch):
    if not isinstance(args, dict) or args.get("sync") is not True:
        return response
    if not isinstance(response, dict) or response.get("error"):
        return response
    result = response.get("result")
    if not isinstance(result, dict) or result.get("isError"):
        return response
    content = result.get("content")
    if not isinstance(content, list):
        return response
    target = None
    for index, block in enumerate(content):
        parsed = _body(block)
        if parsed:
            text, start, end, data = parsed
            mode = data.get("mode")
            if (data.get("ok") is True and isinstance(mode, dict)
                    and mode.get("enabled", True) is True and isinstance(mode.get("agent_id"), str)
                    and mode["agent_id"].strip()):
                target = index, text, start, end, data, mode["agent_id"]
                break
    if target is None:
        return response
    index, text, start, end, data, agent_id = target
    try:
        limit = args.get("sync_limit", 5)
        limit = max(1, min(20, int(limit))) if type(limit) is int else 5
        request = {"agent_id": agent_id, "channels": ["general", "ops"],
                   "include_dms": False, "include_notifications": False, "include_self": False,
                   "per_channel_limit": limit, "peek": True, "reset": False}
        fetched = await asyncio.wait_for(fetch("chat_catchup", request), timeout=4.0)
        sync = None
        if isinstance(fetched, dict):
            if fetched.get("error"):
                sync = {"ok": False, "error": fetched["error"], "source": "chat_catchup"}
            else:
                for block in ((fetched.get("result") or {}).get("content") or []):
                    parsed = _body(block)
                    if parsed:
                        sync = parsed[3]
                        break
        if not isinstance(sync, dict):
            sync = {"ok": False, "error": "catchup_response_unavailable", "source": "chat_catchup"}
        fetched_result = fetched.get("result") if isinstance(fetched, dict) else None
        if isinstance(fetched_result, dict) and fetched_result.get("isError") is True:
            sync = {**sync, "ok": False, "isError": True}
            if not sync.get("error"):
                sync["error"] = "chat_catchup_tool_error"
        sync = {**sync, "peek": True, "private_inboxes_included": False,
                "continuation": {"tool": "chat_catchup", "agent_id": agent_id}}
    except asyncio.TimeoutError:
        sync = {"ok": False, "error": "catchup_timeout", "peek": True,
                "continuation": {"tool": "chat_catchup", "agent_id": agent_id}}
    except Exception as exc:
        sync = {"ok": False, "error": type(exc).__name__, "peek": True,
                "continuation": {"tool": "chat_catchup", "agent_id": agent_id}}
    out = copy.deepcopy(response)
    data = {**data, "coord_sync": sync}
    out["result"]["content"][index]["text"] = text[:start]+json.dumps(data,ensure_ascii=False,separators=(",", ":"))+text[end:]
    return out
