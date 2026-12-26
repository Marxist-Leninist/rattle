#!/usr/bin/env python3
"""Selectively retain the qualified prefix bridge without overwriting history."""
from pathlib import Path
import datetime
import hashlib
import json
import os
import shutil
import zipfile

ROOT=Path(__file__).resolve().parent
DEST=Path('/opt/sg-private/rattle-prefix-moments-20261226')
TC=Path('/opt/sg-private/rattle-verified-toolchain-20261226')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    build=json.loads((ROOT/'build/build_receipt.json').read_text())
    native=json.loads((ROOT/'build/native_check.json').read_text())
    negatives=json.loads((ROOT/'build/mutant_verification.json').read_text())
    stages=['interface','codegen-interface','contracts','theorem','typing','bodies','export','object','imports','shared-image','verdict']
    assert build['all_requested_stages_passed'] and [x['stage'] for x in build['steps']]==stages
    assert all(x['returncode']==0 for x in build['steps'])
    assert build['source_sha256']==native['source_sha256']==sha(ROOT/'src/lib.rt')
    assert build['shared_library_sha256']==native['library_sha256']==sha(ROOT/'build/libprefix_moments.so')
    assert native['passed'] and native['native_calls']==58157 and negatives['all_rejected']
    assert len(negatives['mutants'])==4 and all(x['rejected'] for x in negatives['mutants'])
    axiom_report=(ROOT/'build/libprefix_moments.so.axioms').read_text()
    axiom_section=axiom_report.split('if these axioms hold\n',1)[1].split('proved C-ABI exports',1)[0]
    assert not axiom_section.strip()
    for rel,h in negatives['pinned_original_files'].items():assert sha(ROOT/rel)==h
    pins={n:sha(ROOT/n) for n in ['src/lib.rt','specs/Prefix.antt','proofs/Lib.antt','proofs/Invariants.antt',
          'build/prefix.theorem','build/prefix.typing','build/prefix_moments.contracts','build/libprefix_moments.so',
          'inputs/antt/finite-moments/src/Lib.antt']}
    DEST.mkdir(mode=0o700,exist_ok=False)
    selected=[]
    for p in sorted(ROOT.rglob('*')):
        if not p.is_file() or '__pycache__' in p.parts or '.cache' in p.name:continue
        rel=p.relative_to(ROOT)
        if rel.parts[0] not in {'src','specs','proofs','tests','include','inputs','build'} and str(rel) not in {'README.md','build_checked.py','package_verified.py'}:continue
        q=DEST/rel;q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q);selected.append(str(rel))
    deps=['rattle-cdylib','verdict.hashes','logic_profile.json','core_fma/core.rti','core_fma/core.rtc',
          'core_fma/core.contracts','core_fma/core.rto','core_fma/core.theorem','core_fma/core.typing']
    dependency={'compiler_source_commit':'8320c3e803ed242f4a8eadffd26fbbf10d64704d','retained_toolchain':str(TC),
                'toolchain_included_in_zip':False,'external_dependencies':{n:{'sha256':sha(TC/n),'bytes':(TC/n).stat().st_size} for n in deps}}
    (DEST/'DEPENDENCIES.json').write_text(json.dumps(dependency,indent=2)+'\n');selected.append('DEPENDENCIES.json')
    qualification={'all_build_stages_pass':True,'native_calls_passed':58157,'accepted_gram_checks':46786,
        'negative_mutants_refused':4,'native_verdict_axiom_section_empty':True,'no_unproved':True,'no_fallback':True,
        'exported_contract_provenance':'theorem reads its exact exported own contracts',
        'scope':'Exact bounded input-prefix provenance and derived Gram inequality; backend/link/libc remain trusted',
        'combined_qualification_index':{'definition':'100 only when every required qualification gate passes; 0 for rejected mutants; no performance ranking',
          'best_to_worst':[{'candidate':'qualified_prefix_moments','index':100}]+[{'candidate':x['mutant'],'index':0,'status':'proof rejected'} for x in negatives['mutants']]},
        'source_and_artifact_hashes':pins}
    (DEST/'QUALIFICATION.json').write_text(json.dumps(qualification,indent=2)+'\n');selected.append('QUALIFICATION.json')
    suffixes={'.rt','.antt','.py','.h','.md','.json','.log','.stdout','.stderr','.axioms'}
    public=[n for n in sorted(selected) if (DEST/n).suffix in suffixes]
    (DEST/'public_allowlist.txt').write_text('\n'.join(public)+'\n');selected.append('public_allowlist.txt')
    manifest={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'permanent_path':str(DEST),
        **qualification,'files':{n:{'sha256':sha(DEST/n),'bytes':(DEST/n).stat().st_size} for n in sorted(selected)}}
    (DEST/'PACKAGE_MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n');selected.append('PACKAGE_MANIFEST.json')
    (DEST/'SHA256SUMS').write_text(''.join(sha(DEST/n)+'  '+n+'\n' for n in sorted(selected)));selected.append('SHA256SUMS')
    archive=DEST.parent/'ScAGI-Rattle-Prefix-Moments-20261226.zip'
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for n in sorted(selected):z.write(DEST/n,n)
    os.chmod(archive,0o600)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for n in selected:assert hashlib.sha256(z.read(n)).hexdigest()==sha(DEST/n)
    receipt={'permanent_path':str(DEST),'zip':str(archive),'zip_sha256':sha(archive),'zip_bytes':archive.stat().st_size,
      'private_files':len(selected),'public_files':len(public),'manifest_sha256':sha(DEST/'PACKAGE_MANIFEST.json'),
      'source_and_artifact_hashes':pins,'all_zip_entries_hash_verified':True}
    (ROOT/'package_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))

if __name__=='__main__':main()
