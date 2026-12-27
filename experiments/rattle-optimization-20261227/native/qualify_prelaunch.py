#!/usr/bin/env python3
"""Recheck strict build, exact emissions, CPU contracts and external audit.

No GPU context or execution occurs. structural_checker.json must be produced
by a separately strict-built versioned checker on the exact emitted bytes, with
code 0 for each image and retained source/build/negative-control provenance.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

P=Path(__file__).resolve().parent


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=P/'prelaunch.json');args=ap.parse_args()
    if args.output.exists():ap.error('Fresh admission receipt required')
    result={'schema':'rattle-gemm-prelaunch-v1','passed':False,'gpu_contexts_created':0,'gpu_launches':0,
            'started_unix':time.time(),'gates':{},'files':{},'errors':[]}
    try:
        build=json.loads((P/'out/build_receipt.json').read_text())
        steps=build['steps']
        assert [s['stage'] for s in steps]==['bodies','object','imports','shared-image','theorem','typing','verdict']
        assert all(s['returncode']==0 for s in steps)
        assert all(build[k] is True for k in ['zero_unproved','zero_fallback','zero_global_axioms'])
        assert build['source_sha256']==sha(P/'rattle_gemm_native.rt')
        assert build['spec_sha256']['GemmNativeTheory.antt']==sha(P/'GemmNativeTheory.antt')
        assert build['proved_so_sha256']==sha(P/'out/rattle_gemm_native_proved.so')
        axioms=(P/'out/rattle_gemm_native_proved.so.axioms').read_text()
        header=axioms.split('proved C-ABI exports',1)[0].strip()
        assert header=="this verdict is conditional: the program's MIR keeps `main`'s contract if these axioms hold"
        assert 'No theorem covers the executable.' in axioms
        result['compiler_trust_boundary']='C-ABI Rattle-body contracts require valid foreign ABI/pointers/slices. Compiler explicitly trusts its backend, linker, libc and other image code; no theorem covers the executable.'
        result['gates']['strict_build']=True
        spec=json.loads((P/'gemm_specs.json').read_text());meta=json.loads((P/'out/rattle_gemm_emitted_meta.json').read_text())
        assert meta['proved_so_sha256']==build['proved_so_sha256']
        assert len(meta['kernels'])==len(spec['kernels'])==2
        image_pins={}
        for expected,emitted in zip(spec['kernels'],meta['kernels']):
            assert expected['id']==emitted['id'] and expected['text_sha256']==emitted['text_sha256']
            path=P/'out/cubins'/emitted['cubin_file'];raw=path.read_bytes()
            assert sha(path)==expected['cubin_sha256']==emitted['cubin_sha256']
            off,size=expected['text_offset'],expected['text_bytes']
            assert hashlib.sha256(raw[off:off+size]).hexdigest()==expected['text_sha256']
            image_pins[expected['name']]=sha(path)
        result['gates']['emission_identity']=True
        cpu=json.loads((P/'cpu_contract_receipt.json').read_text())
        assert cpu['passed'] is True and cpu['gpu_launches']==cpu['cuda_contexts_created']==0
        assert cpu['proved_so_sha256']==build['proved_so_sha256']
        assert cpu['source_sha256']==sha(P/'cpu_contract_check.py')
        assert cpu['protocol_sha256']==sha(P/'optimization_protocol.json')
        assert cpu['adapter_sha256']==sha(P/'rattle_native_gemm.py')
        assert cpu['selector_sha256']==sha(P/'select_candidate.py')
        assert all(x['rejected'] is True for x in cpu['negative_controls']+cpu['selector_controls'])
        result['gates']['cpu_contracts']=True
        external=json.loads((P/'external_audit/ptx.json').read_text())
        assert external['passed'] is True
        assert external['checker_sha256']==sha(P/'external_audit/verify_gemm_ptx.py')
        assert len(external['results'])==2
        for row in external['results']:
            assert row['sha256']==sha(P/('gemm'+str(row['threads'])+'.ptx'))
            assert len(row['unsat'])==24 and len(row['sat_mutants'])==7
        result['gates']['ptx_symbolic_addresses']=True
        structural=json.loads((P/'structural_checker.json').read_text())
        assert structural['passed'] is True and structural['returncode']==0
        assert structural['strict_checker_build_passed'] is True and structural['negative_controls_passed'] is True
        assert structural['image_sha256']==image_pins
        assert len(structural['rows'])==2 and all(x['code']==0 for x in structural['rows'])
        for name,digest in structural['local_evidence_sha256'].items():
            assert sha(P/name)==digest
        result['gates']['cubin_structure']=True
        names=['rattle_gemm_native.rt','GemmNativeTheory.antt','gemm_specs.json','build_gemm_native.py','strict_build.py',
               'rattle_native_gemm.py','optimization_protocol.json','optimize.py','select_candidate.py','test_select_candidate.py',
               'cpu_contract_check.py','cpu_contract_receipt.json','qualify_prelaunch.py','out/build_receipt.json',
               'out/rattle_gemm_native_proved.so.axioms',
               'out/rattle_gemm_native_proved.so','out/rattle_gemm_emitted_meta.json','structural_checker.json',
               'external_audit/ptx.json','external_audit/verify_gemm_ptx.py','baseline/rattle_batched_gemm.py','baseline/train_direct_sass.py',
               'baseline/__init__.py','baseline/cubins/mode0.cubin','baseline/cubins/mode3.cubin','baseline/cubins/mode12.cubin',
               'gemm128.ptx','gemm256.ptx']
        names+=['out/cubins/'+k['cubin_file'] for k in meta['kernels']]
        names+=list(structural['local_evidence_sha256'])
        result['files']={n:sha(P/n) for n in sorted(set(names))}
        assert result['files']['baseline/rattle_batched_gemm.py']=='a9d3470fc95a84e3a73049be450d25bd3721d4bb2b9a6a13e3f27dbc94a70942'
        assert result['files']['baseline/train_direct_sass.py']=='5508627718287f619278b205c9714e4e2de978ef1f4ace8465f74751047d2895'
        result['gates']['pinned_runtime_sources']=True
        result['passed']=True
    except Exception as error:
        result['errors'].append({'type':type(error).__name__,'message':str(error)})
    result['finished_unix']=time.time()
    result['scope']='Strict scalar/index/grid/emitter proof, exact assembly/emission identity, external PTX address obligations and structural cubin checks. No full NVIDIA FP semantics proof; physical numerical qualification still required.'
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'passed':result['passed'],'gates':result['gates'],'errors':result['errors']}))
    return 0 if result['passed'] else 1

if __name__=='__main__':raise SystemExit(main())
