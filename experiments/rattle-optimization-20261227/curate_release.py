#!/usr/bin/env python3
"""Create one fresh, explicit-file release after physical qualification.

No compiler, GPU, network, credentials or source-tree mutation is performed.
Run only after benchmark_evidence.json and transfer_receipt.json are complete.
The separate publisher performs the coordinated repository updates.
"""
from pathlib import Path
import hashlib
import json
import shutil
import sys

ROOT=Path(__file__).resolve().parent
NATIVE=ROOT/'attempt2'
DEST=ROOT/'evidence'
OLD=ROOT.parent/'rattle_training_evidence/gemm'
sys.dont_write_bytecode=True


def read(path):return json.loads(path.read_text())


def copy(source,relative):
    assert source.is_file() and not source.is_symlink(),source
    dest=DEST/relative;dest.parent.mkdir(parents=True,exist_ok=True)
    assert not dest.exists(),relative
    shutil.copyfile(source,dest)


def main():
    if DEST.exists():raise RuntimeError('Fresh release directory required; preserve existing evidence')
    sys.path.insert(0,str(NATIVE))
    from rattle_native_gemm import verify_prelaunch
    from select_candidate import select,context_from_files
    admission=verify_prelaunch(NATIVE)
    protocol=read(NATIVE/'optimization_protocol.json')
    report=read(NATIVE/'gpu_report.json');selection=read(NATIVE/'selection.json')
    recomputed=select(report,protocol,context_from_files(NATIVE))
    assert recomputed['qualified'] is True
    assert all(selection.get(k)==v for k,v in recomputed.items() if k!='gpu_report_sha256')
    assert selection['gpu_report_sha256']==hashlib.sha256((NATIVE/'gpu_report.json').read_bytes()).hexdigest()
    DEST.mkdir()
    extras={
        'generate_proposals.py','proposals.json','assemble_gemm.py','assembly_receipt.json',
        'gemm128.sass','gemm256.sass','gemm128.ptxas.log','gemm256.ptxas.log',
        'prepare_proof.py','capture_proof_inputs.py','proof_inputs.json','proof_source_receipt.json',
        'coord_build_receipt.json','prepare_gpu_packet.py','gpu_packet_manifest.json',
        'prelaunch.json','gpu_report.json','gpu_report_started.json','selection.json','cleanup_receipt.json',
        'structural_checker_preliminary.json',
        'external_audit/decoding.json','external_audit/selector_review.patch',
        'external_audit/check_selector_patch.py','external_audit/selector_v0_failure_receipt.json',
        'external_audit/proposal/select_candidate.py','external_audit/proposal/optimization_protocol.json',
        'history/select_candidate_v0.py','history/cpu_contract_check_v0.py','history/cpu_contract_receipt_v0.json',
    }
    for name in sorted(set(admission['files'])|extras):copy(NATIVE/name,Path('native')/name)
    for name in ('generate_proposals.py','proposals.json','gemm128.ptx','gemm256.ptx','assemble_gemm.py','assembly_receipt.json','bootstrap_receipt.json'):
        copy(ROOT/name,Path('history/attempt1')/name)
    copy(NATIVE/'bootstrap_receipt.json','history/attempt2_bootstrap_receipt.json')
    copy(OLD/'gpu_result.json','history/original_gemm_gpu_result.json')
    copy(OLD/'gpu_result_protocol.json','history/original_gemm_protocol.json')
    for name in ('README.md','USAGE.md','verify_release.py','curate_release.py','render_report.py','publish_release.py','benchmark_evidence.json','transfer_receipt.json','cost_admission.json','cost_admission_gpu.json','gpu_job_receipt.json','gpu_lease_receipt.json','runtime_identity.json'):
        copy(ROOT/name,name)
    files={}
    for path in sorted(DEST.rglob('*')):
        if not path.is_file():continue
        raw=path.read_bytes();name=path.relative_to(DEST).as_posix()
        assert '__pycache__' not in path.parts and not name.endswith(('.b64','.tar.gz'))
        files[name]={'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
    manifest={'schema':'rattle-native-gemm-release-v1','files':files,
              'selected_method':selection['selected_method'],'protocol_sha256':selection['protocol_sha256'],
              'gpu_report_sha256':selection['gpu_report_sha256'],
              'scope':'Bounded FP32 operator qualification on the recorded sm75 device. No complete GPU FP refinement, optimizer-step, complete Transformer or Dory Q4 claim.',
              'raw_sg_transport_or_inbox_included':False,'active_trainers_or_production_selectors_modified':False}
    (DEST/'RELEASE.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    all_files={**files,'RELEASE.json':{'sha256':hashlib.sha256((DEST/'RELEASE.json').read_bytes()).hexdigest()}}
    (DEST/'SHA256SUMS.txt').write_text(''.join(f"{row['sha256']}  {name}\n" for name,row in sorted(all_files.items())))
    print(json.dumps({'release':str(DEST),'files':len(files),'bytes':sum(x['bytes'] for x in files.values()),'manifest_sha256':hashlib.sha256((DEST/'RELEASE.json').read_bytes()).hexdigest()}))


if __name__=='__main__':main()
