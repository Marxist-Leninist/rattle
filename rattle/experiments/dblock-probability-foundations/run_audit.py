#!/usr/bin/env python3
import argparse,pathlib,json
from audit import *
ap=argparse.ArgumentParser()
sub=ap.add_subparsers(dest='command',required=True)
p=sub.add_parser('source');p.add_argument('--source',required=True);p.add_argument('--class-name',required=True);p.add_argument('--base',required=True);p.add_argument('--trainer');p.add_argument('--out',required=True)
p=sub.add_parser('runtime');p.add_argument('--observations',required=True);p.add_argument('--policy',required=True);p.add_argument('--out',required=True)
a=ap.parse_args()
try:
 if a.command=='source':
  base=pathlib.Path(a.base).read_text();r=profile(pathlib.Path(a.source).read_text(),a.class_name,base,pathlib.Path(a.trainer).read_text() if a.trainer else None)
  r['source_mask']=mask_audit(base)
 else:r=runtime_review(json.loads(pathlib.Path(a.observations).read_text()),json.loads(pathlib.Path(a.policy).read_text()))
except (ValueError,KeyError,TypeError,SyntaxError,AttributeError,IndexError) as e:r=dict(launch_gate='HOLD_UNSUPPORTED',error=str(e)[:250])
pathlib.Path(a.out).write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
print('wrote structured audit; no trainer mutation')
