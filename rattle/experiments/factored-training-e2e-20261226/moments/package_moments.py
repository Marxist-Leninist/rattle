#!/usr/bin/env python3
"""Preserve an already completed moments verification; do not rerun it."""
from pathlib import Path
import hashlib,json,re,shutil,zipfile
B=Path(__file__).resolve().parent
SRC=Path('/mnt/geth-vol1/astra-moments-independent-20261226')
PERM=Path('/opt/sg-private/rattle-moments-independent-20261226')
D=B/'deliverable'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def cp(src,dst):dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
assert not D.exists() and not PERM.exists()
qualified=json.loads((SRC/'qualified-copy.json').read_text());upstream=SRC/'upstream-qualified'
assert len(qualified['files'])==32
for rel,entry in qualified['files'].items():assert sha(upstream/rel)==entry['sha256'],rel
r=json.loads((SRC/'independent-native-v1.json').read_text())
assert r['status']=='pass' and r['native_calls']==1111726 and r['checks']['vector_pairs']==17828
assert r['native_invalid_argument_rejection_tested'] and sum(r['native_invalid_calls_by_function'].values())==20882
assert sha(SRC/'verify_native_moments.py')==r['harness_sha256']=='4d289ef5f46faf14de62c20506010f3ea63dbe50058f48e422604dfccbef0530'
assert sha(upstream/'moments.so')==r['library_sha256']=='7d2a053781579d80979f07c676af298f187bb1a28e1444b1db4187dfcaf9ff76'
assert r['cases_sha256']=='7dd9bd6ede328a2a554b3a439ea3791185bd30f9e4e0e8336f35c7b0bcf6400e'
for f in SRC.rglob('*'):
 if f.is_file():cp(f,D/f.relative_to(SRC))
peer=Path(qualified['source_stage']);original=peer.parent.parent
receipt=json.loads((upstream/'receipt.json').read_text());extra={}
for n in ['moments.rt','Lib.antt']:
 p=original/'native-qualification'/n;assert sha(p)==receipt['inputs'][n]
 rel='upstream-qualified/native-qualification/'+n;cp(p,D/rel);extra[rel]=sha(p)
p=peer/'Lib.antt';assert sha(p)==receipt['inputs']['Lib.antt'];cp(p,D/'upstream-qualified/Lib.antt');extra['upstream-qualified/Lib.antt']=sha(p)
for n,key in [('oracle.py','oracle_py_sha256'),('oracle.json','oracle_json_sha256')]:
 p=original/n;assert sha(p)==receipt['replay'][key]
 rel='upstream-qualified/'+n;cp(p,D/rel);extra[rel]=sha(p)
cp(B/'README.md',D/'README.md');cp(B/'package_moments.py',D/'package_moments.py')
(D/'supplemental_prerequisites.json').write_text(json.dumps({'source_stage_unchanged':True,'files':extra,'shared_toolchain':'/opt/sg-private/rattle-verified-toolchain-20261226','no_test_rerun':True},indent=2)+'\n')
allowed={'.py','.rt','.antt','.json','.md','.txt','.log','.axioms','.c','.h','.inc'};public=[]
for p in sorted(D.rglob('*')):
 if not p.is_file() or p.suffix not in allowed:continue
 text=p.read_text('utf8');assert '\x00' not in text
 assert not re.search(r'(?:hf_|github_pat_|gh[pousr]_)[A-Za-z0-9_]{20,}',text),str(p)
 public.append(p.relative_to(D).as_posix())
public+=['PUBLIC_ALLOWLIST.txt','PACKAGE_MANIFEST.json','retention_receipt.json']
(D/'PUBLIC_ALLOWLIST.txt').write_text('\n'.join(sorted(set(public)))+'\n')
files={p.relative_to(D).as_posix():sha(p) for p in sorted(D.rglob('*')) if p.is_file()}
(D/'PACKAGE_MANIFEST.json').write_text(json.dumps({'files':files},indent=2)+'\n')
(D/'retention_receipt.json').write_text(json.dumps({'permanent_path':str(PERM),'source_snapshot':str(SRC),'peer_stage':str(peer),'all_32_published_artifacts_match':True,'all_retained_files_match':True,'manifest_sha256':sha(D/'PACKAGE_MANIFEST.json'),'no_tests_rerun':True,'public_utf8_files':len(set(public))},indent=2)+'\n')
shutil.copytree(D,PERM)
for rel,pin in files.items():assert sha(PERM/rel)==pin
for n in ['PACKAGE_MANIFEST.json','retention_receipt.json']:assert (PERM/n).read_bytes()==(D/n).read_bytes()
archive=B/'rattle_moments_independent_20261226.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 for p in sorted(D.rglob('*')):
  if p.is_file():z.write(p,p.relative_to(D))
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
out={'permanent_path':str(PERM),'archive_path':str(archive),'archive_sha256':sha(archive),'archive_bytes':archive.stat().st_size,'manifest_sha256':sha(D/'PACKAGE_MANIFEST.json'),'public_utf8_files':len(set(public)),'verified_upstream_artifacts':32,'native_calls':r['native_calls'],'vector_pairs':r['checks']['vector_pairs'],'no_tests_rerun':True}
(B/'package_receipt.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
