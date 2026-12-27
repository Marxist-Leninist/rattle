#!/usr/bin/env python3
"""Offline integrity and fixed-decision replay. No GPU or compiler execution."""
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent


def read(name):return json.loads((ROOT/name).read_text())


def check():
    manifest=read('RELEASE.json')
    actual={p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*') if p.is_file()}
    assert actual==set(manifest['files'])|{'RELEASE.json','SHA256SUMS.txt'},'Missing or unmanifested files'
    for name,record in manifest['files'].items():
        path=ROOT/name
        assert not path.is_symlink(),name
        assert '__pycache__' not in path.parts and not name.endswith('.b64'),name
        raw=path.read_bytes()
        assert len(raw)==record['bytes'] and hashlib.sha256(raw).hexdigest()==record['sha256'],name
    native=ROOT/'native';sys.path.insert(0,str(native))
    from rattle_native_gemm import verify_prelaunch
    from select_candidate import select,context_from_files
    admission=verify_prelaunch(native)
    assert admission['gpu_launches']==0 and admission['gpu_contexts_created']==0
    protocol=read('native/optimization_protocol.json');report=read('native/gpu_report.json');selection=read('native/selection.json')
    recomputed=select(report,protocol,context_from_files(native))
    assert recomputed['qualified'] is True
    assert selection['gpu_report_sha256']==hashlib.sha256((native/'gpu_report.json').read_bytes()).hexdigest()
    assert all(selection.get(k)==v for k,v in recomputed.items() if k!='gpu_report_sha256'),'Selection mismatch'
    runtime=read('runtime_identity.json')
    assert runtime['selected_threads']==selection['selected_threads']
    assert runtime['source_sha256']==hashlib.sha256((native/'rattle_native_gemm.py').read_bytes()).hexdigest()
    for name,digest in runtime['saved_identity'].items():
        assert hashlib.sha256((native/name).read_bytes()).hexdigest()==digest,name
    assert runtime['native_binary_pins'] and all(admission['files'][name]==pin for name,pin in runtime['native_binary_pins'].items())
    assert protocol['atol']==protocol['rtol']==0.0003
    assert protocol['proposal_order']==[128,256]
    assert protocol['acceptance']['minimum_geometric_speedup_over_incumbent']==1.01
    assert protocol['acceptance']['maximum_any_cell_time_ratio_to_incumbent']==1.05
    old=read('history/original_gemm_gpu_result.json')
    assert old['passed'] is True and old['all_canaries'] is True and old['errors']==[] and old['close_errors']==[]
    old_score=next(r['score'] for r in old['timing']['combined_index']['ranking'] if r['implementation'].startswith('Rattle'))
    assert old_score==2.5501716215073826
    evidence=read('benchmark_evidence.json')
    assert len(evidence['rows'])==3 and all(r['result']['ok'] and not r['result']['errors'] for r in evidence['rows'])
    expected_scores={r['implementation']:r['score'] for r in selection['combined_six_cell_ranking']}
    for row in evidence['rows']:
        method=row['input']['name'].rsplit(': ',1)[-1]
        assert row['input']['metrics']['combined_six_cell_index']==expected_scores.pop(method)
        assert row['result']['normalized']['metrics']==row['input']['metrics']
        assert selection['gpu_report_sha256'] in row['input']['source']
    assert not expected_scores
    transfer=read('transfer_receipt.json')
    assert transfer['gpu_lease_released'] is True and transfer['new_rentals']==0 and transfer['lifecycle_changes']==0
    assert transfer['explicit_payload_bytes']==sum(x['bytes'] for x in transfer['transfers'])
    assert transfer['rate_usd_per_tb']<=25
    cleanup=read('native/cleanup_receipt.json')
    assert cleanup['gpu_idle'] is True and cleanup['compute_apps']=='' and cleanup['driver_close_errors']==[]
    lease=read('gpu_lease_receipt.json')
    assert lease['state']=='released' and lease['lease_id']==transfer['gpu_lease_id']
    assert lease['no_active_lease_at_release'] is True
    assert read('history/attempt1/assembly_receipt.json')['gpu_execution'] is False
    assert read('native/external_audit/selector_v0_failure_receipt.json')['returncode']==0
    return {'passed':True,'files_checked':len(manifest['files']),'selected_threads':selection['selected_threads'],
            'combined_six_cell_ranking':selection['combined_six_cell_ranking'],
            'matched_original_family_ranking':selection['matched_forward_and_gradients_ranking'],
            'historical_original_family_index':old_score,
            'numerical_rows':len(report['cases']),'transpose_rows':len(report['transpose_cases']),'replay_rows':len(report['replay']),
            'timed_seed_cells':len(report['timing']),'active_trainers_modified':False,
            'scope':'Offline integrity/decision replay. Finite operator qualification, not a complete GPU FP proof, optimizer step or Dory Q4 inference measurement.'}


if __name__=='__main__':print(json.dumps(check(),indent=2))
