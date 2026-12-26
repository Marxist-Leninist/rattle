#!/usr/bin/env python3
"""Selective, no-clobber retention of the checked component and receipts."""
from pathlib import Path
import datetime, hashlib, json, os, shutil, zipfile
ROOT=Path(__file__).resolve().parent
DEST=Path('/opt/sg-private/rattle-ai-kernel-bytes-20261226-v2')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    pins={'src/lib.rt':'89554d36d5257e73eb0ddefc7a51877aa4ebdd15cdac79bf7455501f68c1912e',
          'specs/InstructionBytes.antt':'f64917cce0b4266be478ae43e17cede06195b4212c1716a6e2156699e8b597b1',
          'build/libai_kernel_bytes.so':'b5e6209600ce3ed71bcd14e159c28839ce89ec86d532b7c70f2e4e3a30b397fb'}
    assert all(sha(ROOT/n)==v for n,v in pins.items())
    for f,k in [('build_receipt.json','all_requested_stages_passed'),('native_verification.json','passed'),('mutant_verification.json','all_rejected')]:
        assert json.loads((ROOT/'build'/f).read_text())[k]
    integration=json.loads((ROOT/'build/import_composition.json').read_text())
    assert integration['consumer_verdict_passed']
    assert integration['canonical_bytes_theorem_sha256']==sha(ROOT/'build/bytes.theorem')
    DEST.mkdir(mode=0o700,exist_ok=False)
    selected=[]
    for p in sorted(ROOT.rglob('*')):
        if not p.is_file() or '__pycache__' in p.parts or '.cache' in p.name: continue
        rel=p.relative_to(ROOT)
        if rel.parts[0] not in {'src','specs','proofs','tests','build'} and str(rel) not in {'README.md','INTEGRATION.md','BUILD.bazel','build_checked.py','package_verified.py'}: continue
        dst=DEST/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst);selected.append(str(rel))
    tc=Path('/opt/sg-private/rattle-verified-toolchain-20261226')
    dep_names=['rattle-cdylib','verdict.hashes','logic_profile.json','core_fma/core.rti','core_fma/core.rtc','core_fma/core.contracts','core_fma/core.rto','core_fma/core.theorem','core_fma/core.typing']
    deps={'compiler_source_commit':'8320c3e803ed242f4a8eadffd26fbbf10d64704d','retained_toolchain':str(tc),'toolchain_included_in_zip':False,
          'external_dependencies':{n:{'sha256':sha(tc/n),'bytes':(tc/n).stat().st_size} for n in dep_names}}
    (DEST/'DEPENDENCIES.json').write_text(json.dumps(deps,indent=2)+'\n');selected.append('DEPENDENCIES.json')
    suffixes={'.rt','.antt','.py','.md','.bazel','.json','.log','.stdout','.stderr','.axioms'}
    public=[n for n in sorted(selected) if (DEST/n).suffix in suffixes and 'pre_import_fix' not in n]
    (DEST/'public_allowlist.txt').write_text('\n'.join(public)+'\n');selected.append('public_allowlist.txt')
    manifest={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'permanent_path':str(DEST),'source_and_artifact_hashes':pins,
        'all_build_stages_pass':True,'native_calls_passed':212968,'negative_mutants_refused':4,'new_axioms':False,'no_unproved':True,'no_fallback':True,
        'interface_provenance':'theorem reads its exact exported own contracts; actual importing-crate verdict passed',
        'canonical_theorem_sha256':sha(DEST/'build/bytes.theorem'),
        'supersedes_zip_sha256':'0784e8efd31f359b69df03310c0ee2145b629bbe8a2e5e36e6a2ce8afda50b0e',
        'files':{n:{'sha256':sha(DEST/n),'bytes':(DEST/n).stat().st_size} for n in sorted(selected)}}
    (DEST/'PACKAGE_MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n');selected.append('PACKAGE_MANIFEST.json')
    (DEST/'SHA256SUMS').write_text(''.join(sha(DEST/n)+'  '+n+'\n' for n in sorted(selected)));selected.append('SHA256SUMS')
    archive=DEST.parent/'ScAGI-Rattle-Instruction-Bytes-20261226-v2.zip'
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for n in sorted(selected): z.write(DEST/n,n)
    os.chmod(archive,0o600)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for n in selected: assert hashlib.sha256(z.read(n)).hexdigest()==sha(DEST/n)
    receipt={'permanent_path':str(DEST),'zip':str(archive),'zip_sha256':sha(archive),'zip_bytes':archive.stat().st_size,
        'private_files':len(selected),'public_files':len(public),'manifest_sha256':sha(DEST/'PACKAGE_MANIFEST.json'),'source_and_artifact_hashes':pins,'all_zip_entries_hash_verified':True}
    (ROOT/'package_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt,indent=2))
if __name__=='__main__': main()
