#!/usr/bin/env python3
"""Collect only explicit non-secret experiment artifacts, never credentials."""
import hashlib, io, json, tarfile
from pathlib import Path
BASE=Path('/mnt/geth-vol1/codex-rattle-n8192-candidate-20261227')
OLD=Path('/mnt/geth-vol1/agy-rattle-gpu-fp32-softmax-v2-20261227')
REVIEW=Path('/mnt/geth-vol1/codex-rattle-softmax-v2-review-20261227/release')
selected={}
for name in ['extract_softmax_v2_sass.py','rattle_gpu_fp32_softmax_v2.rt','GpuFp32SoftmaxV2Theory.antt','build_gpu_fp32_softmax_v2.py','extracted_sass_v2_specs.json']:
    selected['base/'+name]=(OLD/name).read_bytes()
for name in ['qualify_softmax_v2_review.py','step4c_gpu_softmax_v2_review_report.json']:
    selected['base/'+name]=(REVIEW/name).read_bytes()
for name in ['assemble_candidate.py','candidate.ptx','bootstrap_candidate.py','candidate_specs.json','assembly_receipt.json','bootstrap_receipt.json','rattle_gpu_fp32_softmax_v2.rt','GpuFp32SoftmaxV2Theory.antt','build_gpu_fp32_softmax_v2.py','extracted_sass_v2_specs.json','emitter_derivation.json','capture_proof_inputs.py','strict_build.py','proof_inputs.json','check_pre_gpu_gate.py','pre_gpu_gate.json','protocol.json','qualify_n8192.py','qualify_n8192_v2.py','fwd_n8192_candidate.sass','ptxas.log','out/build_receipt.json','out/rattle_gpu_fp32_softmax_v2_proved.so','out/rattle_emitted_v2_meta.json']:
    selected['candidate/'+name]=(BASE/name).read_bytes()
for p in sorted((BASE/'out/cubins').glob('*.cubin')):
    selected['candidate/out/cubins/'+p.name]=p.read_bytes()
for p in sorted((BASE/'build').iterdir()):
    if p.suffix in ['.stdout','.stderr']: selected['candidate/build_logs/'+p.name]=p.read_bytes()
with tarfile.open(BASE/'gpu_outputs.tar.gz') as tf:
    for name in ['gpu_report_v2.json','gpu_report.json','gpu_after.json']:
        selected['candidate/'+name]=tf.extractfile(name).read()
artifacts={}
for p in sorted((BASE/'build').iterdir()):
    if p.is_file(): artifacts[p.name]={'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
selected['candidate/build_artifact_hashes.json']=(json.dumps(artifacts,indent=2)+'\n').encode()
out=BASE/'collected_evidence.tar.gz'
assert not out.exists()
with tarfile.open(out,'w:gz') as tf:
    for name,raw in sorted(selected.items()):
        ti=tarfile.TarInfo(name); ti.size=len(raw); ti.mtime=0; ti.mode=0o644
        tf.addfile(ti,io.BytesIO(raw))
print(json.dumps({'files':len(selected),'source_bytes':sum(len(b) for b in selected.values()),'archive_bytes':out.stat().st_size,'archive_sha256':hashlib.sha256(out.read_bytes()).hexdigest()}))
