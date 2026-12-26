"""Build the reviewed canary correction as a separate, revision-bound patch."""
import ast, difflib, hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

HELPER = '''def _claude_lane_body_scope(coord, tool_name, tool_args):
    """Display-cache identity only; never authorizes a tool or selects a private mailbox.

    A transparent wrapper's explicitly declared nested caller is known at outer entry.
    Normalize it exactly as other declared callers. Anonymous sessions never get a body
    hold key. Malformed or over-deep wrappers retain all standing text.
    """
    try:
        name, args = str(tool_name or ""), tool_args
        # Captured and normalized from this call before _coord_prepare_context
        # strips metadata. A session-derived registered identity is not explicit.
        declared = _coord_named_agent(_current_status_explicit_agent.get())
        for _ in range(5):
            if not isinstance(args, dict):
                return ""
            own = _coord_named_agent(args.get("coord_agent_id"))
            if own:
                declared = own
            if name == "overlord" and str(args.get("mode") or "list").strip().lower() == "call":
                nested = args.get("args") or {}
            elif name == "sg_mcp" and str(args.get("action") or "status").strip().lower() == "call":
                nested = args.get("arguments")
                if nested is None:
                    nested = args.get("args") or {}
            elif name in {"backend_call", "sg_device_call"}:
                nested = args.get("arguments") or {}
            else:
                break
            target = args.get("tool")
            if not isinstance(target, str) or not target.strip() or not isinstance(nested, dict):
                return ""
            name, args = target.strip(), nested
        else:
            return ""
        if not declared:
            return ""
        sid = (coord.get("session") if isinstance(coord, dict) else "") or _current_session_id.get() or ""
        key = _notice_scope({"agent_id": declared, "identity": "declared", "session": sid})
        return "k:" + key if isinstance(key, str) and key.startswith("n:") else ""
    except Exception:
        return ""


'''

EDITS = [
    {'old': 'def _notice_request_begin(coord, tool_name, tool_args):\n',
     'new': HELPER + 'def _notice_request_begin(coord, tool_name, tool_args):\n'},
    {'old': '            memo["claude_lane_actor"] = _claude_lane_actor(coord)  # SG_CLAUDE_LANE_V5 (never raises)\n',
     'new': '            memo["claude_lane_actor"] = _claude_lane_actor(coord)  # SG_CLAUDE_LANE_V5 (never raises)\n'
            '            memo["claude_lane_body_scope"] = _claude_lane_body_scope(coord, tool_name, tool_args)\n'},
    {'old': '        is_error = isinstance(result, dict) and result.get("isError") is True\n        for block in content[:4]:\n',
     'new': '        is_error = isinstance(result, dict) and result.get("isError") is True\n'
            '        body_scope = str(memo.get("claude_lane_body_scope") or "") if isinstance(memo, dict) else ""\n'
            '        if not body_scope.startswith("k:n:"):\n'
            '            body_scope = ""  # named bodies only; a session is not an agent\n'
            '        for block in content[:4]:\n'},
    {'old': '                slimmed = _lane_slim.slim_block(tool_name, text0, scope=scope, is_error=is_error)\n',
     'new': '                slimmed = _lane_slim.slim_block(tool_name, text0, scope=body_scope, is_error=is_error)\n'},
    {'old': '            memo["key"] = _notice_scope({"agent_id": name, "identity": "declared",\n'
            '                                         "session": memo.get("fastpath_session") or str(_current_session_id.get() or "")})\n',
     'new': '            coord = {"agent_id": name, "identity": "declared",\n'
            '                     "session": memo.get("fastpath_session") or str(_current_session_id.get() or "")}\n'
            '            memo["key"] = _notice_scope(coord)\n'
            '            memo["claude_lane_body_scope"] = _claude_lane_body_scope(coord, "", args)\n'},
]

def main():
    path = ROOT / 'unified_mcp_v5.py'
    backup = ROOT / 'unified_mcp_v5.canary_v1.py'
    before = backup.read_text() if backup.exists() else path.read_text()
    expected = 'b0ade9eb6182961c9f4da373eababbe8aa466671125fe26cb90e70ce90862989'
    assert hashlib.sha256(before.encode()).hexdigest() == expected, 'Canary source revision changed'
    current = hashlib.sha256(path.read_bytes()).hexdigest()
    assert current in {expected, '76185f99ab9686f3ee0770af8422e6c7f9a9a50194cb0f683487602d62e532fc'}, 'Stage changed'
    after = before
    for edit in EDITS:
        assert after.count(edit['old']) == 1, 'Context mismatch'
        after = after.replace(edit['old'], edit['new'])
    ast.parse(after)
    if not backup.exists(): backup.write_text(before)
    path.write_text(after)
    delta = ''.join(difflib.unified_diff(before.splitlines(True), after.splitlines(True),
                                      fromfile='a/unified_mcp_v5.py', tofile='b/unified_mcp_v5.py'))
    (ROOT / 'gateway-identity.patch').write_text(delta)
    (ROOT / 'gateway_identity_edits.json').write_text(json.dumps(EDITS, indent=2) + '\n')
    edits_file = ROOT / 'gateway_edits.json'
    all_edits = json.loads(edits_file.read_text())
    assert not any('def _claude_lane_body_scope' in e['new'] for e in all_edits), 'Combined edits already updated'
    edits_file.write_text(json.dumps(all_edits + EDITS, indent=2) + '\n')
    base = (ROOT / 'unified_mcp_v5.original.py').read_text()
    combined = ''.join(difflib.unified_diff(base.splitlines(True), after.splitlines(True),
                                         fromfile='a/unified_mcp_v5.py', tofile='b/unified_mcp_v5.py'))
    (ROOT / 'gateway.patch').write_text(combined)
    receipt = {'base_revision': expected, 'candidate_revision': hashlib.sha256(after.encode()).hexdigest(),
               'delta_sha256': hashlib.sha256(delta.encode()).hexdigest(),
               'combined_patch_sha256': hashlib.sha256(combined.encode()).hexdigest(),
               'production_modified': False}
    (ROOT / 'identity-stage-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt))

if __name__ == '__main__':
    main()
