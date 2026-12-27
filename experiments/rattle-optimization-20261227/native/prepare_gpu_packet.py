#!/usr/bin/env python3
"""Pack only admitted runtime inputs; no GPU execution, SSH or credentials."""
import hashlib
import json
from pathlib import Path,PurePosixPath
import tarfile
from rattle_native_gemm import verify_prelaunch

P=Path(__file__).resolve().parent


def main():
    admission=verify_prelaunch(P)
    output=P/'gemm_gpu_packet_v1.tar.gz'
    if output.exists():raise RuntimeError('Fresh packet required; preserve the prior transfer identity')
    names=sorted(set(admission['files'])|{'prelaunch.json'})
    records={}
    with tarfile.open(output,'w:gz') as archive:
        for name in names:
            rel=PurePosixPath(name);path=P/name
            assert not rel.is_absolute() and '..' not in rel.parts and str(rel)==name and not path.is_symlink()
            raw=path.read_bytes()
            records[name]={'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
            archive.add(path,arcname=name,recursive=False)
    receipt={'schema':'gemm-admitted-runtime-packet-v1','gpu_execution':False,'files':records,
             'archive':output.name,'archive_bytes':output.stat().st_size,'archive_sha256':hashlib.sha256(output.read_bytes()).hexdigest(),
             'prelaunch_sha256':records['prelaunch.json']['sha256'],'contains_dataset_or_model_weights':False}
    (P/'gpu_packet_manifest.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({'files':len(records),'archive_bytes':receipt['archive_bytes'],'archive_sha256':receipt['archive_sha256']}))

if __name__=='__main__':main()
