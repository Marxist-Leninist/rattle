"""Fail closed on non-matched actual trainer receipts; does not run training."""
import argparse, json
from pathlib import Path
from curriculum import audit_receipts
p=argparse.ArgumentParser()
p.add_argument("mixed",type=Path)
p.add_argument("long_first",type=Path)
a=p.parse_args()
print(json.dumps(audit_receipts(json.loads(a.mixed.read_text()),json.loads(a.long_first.read_text())),sort_keys=True))
