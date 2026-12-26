#!/usr/bin/env python3
"""Retain final qualified artifacts and explicitly separate rejected history."""
from pathlib import Path
import hashlib,json,shutil,tarfile,time,zipfile,re,subprocess
B=Path(__file__).resolve().parent;D=B/'deliverable'
TC=Path('/opt/sg-private/rattle-verified-toolchain-20261226')
BYTE=Path('/opt/sg-private/rattle-ai-kernel-bytes-20261226-v2')
PERM=Path('/opt/sg-private/rattle-lastkv-qualified-20261226')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def copy_file(src,dst):dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
def tree(src,dst):
 for f in src.rglob('*'):
  if f.is_file() and not any(v.endswith('.cache') or v=='__pycache__' for v in f.relative_to(src).parts):copy_file(f,dst/f.relative_to(src))
assert not D.exists() and not PERM.exists()
with tarfile.open(B/'final_scripts_docs.tar.gz') as t:t.extractall(B,filter='data')
for rel in ['stage','stage_corrected','original_proofs','inputs','device','repro/core_checked','repro/baseline']:
 tree(B/rel,D/rel)
for kind in ['original','checked','corrected']:
 for f in (B/'out'/kind).iterdir():
  if f.is_file():copy_file(f,D/'out'/kind/f.name)
for folder in ['src','specs','proofs']:
 tree(B/'repro/ai_kernel_bytes'/folder,D/'repro/ai_kernel_bytes'/folder)
for f in (B/'repro/ai_kernel_bytes/build').iterdir():
 if f.is_file() and 'standalone' not in f.name:copy_file(f,D/'repro/ai_kernel_bytes/build'/f.name)
for n in ['README.md','build_checked.py']:
 copy_file(BYTE/n,D/'repro/ai_kernel_bytes'/n)
for n in ['cli_image','cli_image_checked','cli_image_corrected']:
 copy_file(B/'repro'/n,D/'repro'/n)
for rel in ['proof_mutants','proof_mutants_corrected']:
 for f in (B/rel).rglob('*'):
  if f.is_file() and f.name in ['mutant.rt','stdout.txt','stderr.txt']:copy_file(f,D/rel/f.relative_to(B/rel))
for name in ['README.md','prepare_lastkv.py','build_lastkv.py','build_host_image.py','initialize_dependencies.py','verify_lastkv_encoding.py','proof_mutants_lastkv.py','verify_gpu_lastkv.py','package_lastkv.py']:
 copy_file(B/name,D/name)
correct=json.loads((D/'out/corrected/build_receipt.json').read_text())
gpu=json.loads((D/'device/corrected_passed/out/gpu_results.json').read_text())
mutants=json.loads((D/'out/corrected/proof_mutants.json').read_text())
assert all(s['returncode']==0 for s in correct['steps']) and mutants['all_rejected'] and mutants['count']==4
assert gpu['source_sha256']==correct['source_sha256'] and gpu['emitter_sha256']==correct['emitter_sha256']
assert gpu['loaded_cubin_sha256']['4']==correct['cubin_hashes']['4']=='e7bf2d251cf4696a7b612fae096b02d8da005a4a78ef62ac9ca7947328c10150'
assert sha(TC/'SHA256SUMS')=='a786a3448838e7c2995b8b5325793fed41adfdf1add9f5b3eda54a67f58cbef1'
retained=json.loads((TC/'retention_receipt.json').read_text());total=0
for rel,pin in retained['files'].items():
 p=TC/rel;assert sha(p)==pin,rel;total+=p.stat().st_size
assert sha(BYTE/'PACKAGE_MANIFEST.json')=='4190045b3233b707b9b6afc78ab791096a8fc95bdb745c4d17f8f7744ce0c02a'
pins={}
for base,names in [('repro/core_checked',['core.rti','core.rtc','core.contracts','core.contracts.layouts','core.contracts.records','core.contracts.below','core.theorem','core.typing','core.rtb','core.rto','core.rt','Lib.antt']),('repro/ai_kernel_bytes/build',['ai_kernel_bytes.rti','ai_kernel_bytes.rtc','ai_kernel_bytes.rte','ai_kernel_bytes.contracts','ai_kernel_bytes.contracts.layouts','ai_kernel_bytes.contracts.records','ai_kernel_bytes.contracts.below','bytes.theorem','bytes.typing','bytes.rto'])]:
 for n in names:pins[base+'/'+n]=sha(D/base/n)
for mode in range(4):pins[f'repro/baseline/mode{mode}.cubin']=sha(D/'repro/baseline'/f'mode{mode}.cubin')
(D/'prerequisite_pins.json').write_text(json.dumps({'files':pins},indent=2)+'\n')
ref=D/'toolchain_ref';ref.mkdir()
copy_file(TC/'compiler_source_pin.json',ref/'compiler_source_pin.json')
copy_file(TC/'logic_profile.json',ref/'logic_profile.json')
copy_file(TC/'verdict.hashes',ref/'verdict.hashes')
(ref/'shared_verification.json').write_text(json.dumps({'shared_root':str(TC),'shared_manifest_sha256':sha(TC/'SHA256SUMS'),'verified_file_count':len(retained['files']),'verified_bytes':total,'all_pins_match':True,'byte_library_root':str(BYTE),'byte_library_manifest_sha256':sha(BYTE/'PACKAGE_MANIFEST.json'),'checked_logic_not_duplicated':True},indent=2)+'\n')
summary={'status':'QUALIFIED_CORRECTED_NATIVE_LASTKV','corrected':{k:v for k,v in correct.items() if k!='steps'},'physical':{'cases':gpu['correctness']['cases'],'values':gpu['correctness']['values'],'attention_cases':gpu['attention']['cases'],'attention_values':gpu['attention']['output_values'],'attention_dispatch':gpu['attention']['dispatch'],'max_attention_absolute_error':gpu['attention']['max_abs_full_attention_error']},'combined_ranking':gpu['performance']['combined_ranking'],'proof_mutants_rejected':4,'original_candidate_status':'REJECTED_PHYSICAL_ARITHMETIC_OUTPUT','original_failure_receipt':'device/original_rejected/out/original_failure_receipt.json','gpu_lease':{'id':'L3c8ab75688','released_utc':'2026-12-26T09:43:27Z','idle_after':True,'new_rental':False,'new_spend':False}}
(D/'QUALIFICATION.json').write_text(json.dumps(summary,indent=2)+'\n')
for cmd in [['python3','initialize_dependencies.py'],['python3','verify_lastkv_encoding.py','corrected']]:
 r=subprocess.run(cmd,cwd=D,text=True,capture_output=True);assert r.returncode==0,r.stderr;print(r.stdout.strip())
allowed={'.py','.rt','.antt','.json','.md','.txt','.sha256','.axioms','.stdout','.stderr','.hashes'}
pub=[]
for p in sorted(D.rglob('*')):
 if not p.is_file() or p.suffix not in allowed:continue
 text=p.read_text('utf8');assert '\x00' not in text
 assert not re.search(r'(?:hf_|github_pat_|gh[pousr]_)[A-Za-z0-9_]{20,}',text),str(p)
 pub.append(p.relative_to(D).as_posix())
pub+=['PUBLIC_ALLOWLIST.txt','PACKAGE_MANIFEST.json','retention_receipt.json']
(D/'PUBLIC_ALLOWLIST.txt').write_text('\n'.join(sorted(set(pub)))+'\n')
files={p.relative_to(D).as_posix():sha(p) for p in sorted(D.rglob('*')) if p.is_file()}
(D/'PACKAGE_MANIFEST.json').write_text(json.dumps({'files':files},indent=2)+'\n')
(D/'retention_receipt.json').write_text(json.dumps({'permanent_path':str(PERM),'package_manifest_sha256':sha(D/'PACKAGE_MANIFEST.json'),'all_manifest_files_verified':True,'public_utf8_files':len(set(pub)),'shared_toolchain':str(TC),'proof_cache_excluded':True},indent=2)+'\n')
shutil.copytree(D,PERM)
for rel,pin in files.items():assert sha(PERM/rel)==pin
assert (PERM/'PACKAGE_MANIFEST.json').read_bytes()==(D/'PACKAGE_MANIFEST.json').read_bytes()
assert (PERM/'retention_receipt.json').read_bytes()==(D/'retention_receipt.json').read_bytes()
archive=B/'rattle_lastkv_native_sm75_20261226.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 for f in sorted(D.rglob('*')):
  if f.is_file():z.write(f,f.relative_to(D))
receipt={'permanent_path':str(PERM),'local_bundle_source':str(D),'archive_path':str(archive),'archive_sha256':sha(archive),'archive_bytes':archive.stat().st_size,'public_utf8_files':len(set(pub)),'manifest_sha256':sha(D/'PACKAGE_MANIFEST.json'),'qualified_cubin_sha256':correct['cubin_hashes']['4']}
(B/'package_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt,indent=2))
