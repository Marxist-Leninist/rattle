"""Stage a hash-bound patch, never modify production."""
import ast, difflib, hashlib, json
from pathlib import Path
root=Path(__file__).resolve().parent
live=Path('/opt/goddess/unified_mcp_v5.py')
before=live.read_text()
expected='d688e02be08ecd393d98eb887d7a97ec3237a24290ebae1541461d3bb577279c'
assert hashlib.sha256(before.encode()).hexdigest()==expected, 'Revision changed; rebase before staging.'
after=before
for edit in json.loads((root/'gateway_edits.json').read_text()):
    assert after.count(edit['old'])==1, 'Patch context mismatch'
    after=after.replace(edit['old'],edit['new'])
ast.parse(after)
dest=root/'unified_mcp_v5.py'
assert not dest.exists(), 'Stage exists; inspect before replacement'
dest.write_text(after)
(root/'unified_mcp_v5.original.py').write_text(before)
patch=''.join(difflib.unified_diff(before.splitlines(True),after.splitlines(True),fromfile='a/unified_mcp_v5.py',tofile='b/unified_mcp_v5.py'))
(root/'gateway.patch').write_text(patch)
receipt={'base_revision':expected,'candidate_revision':hashlib.sha256(after.encode()).hexdigest(),'production_modified':False,'patch_sha256':hashlib.sha256(patch.encode()).hexdigest()}
(root/'gateway-stage-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
