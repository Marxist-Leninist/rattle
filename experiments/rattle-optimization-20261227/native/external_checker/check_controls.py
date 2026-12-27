#!/usr/bin/env python3
"""Strict checker qualification: preserved corpus, faults, and new form controls.

CPU only. Original files remain untouched. Newly planted words are never loaded
by CUDA. All expected failure codes are fixed independently of native output.
"""
from pathlib import Path
import ctypes as C
import hashlib
import importlib.util
import json
import subprocess
import sys
import time

P=Path(__file__).resolve().parent
UPSTREAM=Path('/mnt/geth-vol1/claude-recheck-20261226/tcb')
GEMM=P.parent/'attempt2'
OUT=P/'build_v1'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    output=P/'control_receipt.json';assert not output.exists(),'Preserve earlier control outcome'
    spec=importlib.util.spec_from_file_location('extended_cubin_oracle',P/'candidate_v1/oracle/oracle.py')
    oracle=importlib.util.module_from_spec(spec);spec.loader.exec_module(oracle)
    receipt={'schema':'gemm-checker-controls-v1','passed':False,'gpu_contexts_created':0,'gpu_launches':0,
             'started_unix':time.time(),'original_corpus':[],'original_faults':[],'original_positive_controls':[],
             'new_negative_controls':[],'new_positive_controls':[],'images':[],'errors':[],
             'checker_sha256':sha(OUT/'cubincheck.so'),'driver_sha256':sha(OUT/'driver'),
             'oracle_sha256':sha(P/'candidate_v1/oracle/oracle.py'),'source_sha256':sha(P/'candidate_v1/rattle/cubincheck.rt'),
             'spec_sha256':sha(P/'candidate_v1/spec/SPEC.md'),'runner_sha256':sha(Path(__file__)),
             'strict_build_receipt_sha256':sha(OUT/'build_receipt.json')}
    try:
        build=json.loads((OUT/'build_receipt.json').read_text())
        assert build['complete'] is True
        assert [r['stage'] for r in build['commands']]==['theorem','typing','verdict','execute','bodies','object','imports','base','shared']
        assert all(r['rc']==0 for r in build['commands'])
        assert build['axioms_check']['ok'] is True and build['axioms_check']['axioms_listed']==0
        assert build['sha256']['outputs']['cubincheck.so']==receipt['checker_sha256']
        assert build['sha256']['inputs']['src:cubincheck.rt']==receipt['source_sha256']
        wrapper=json.loads((P/'build_wrapper_receipt.json').read_text())
        assert wrapper['strict_returncode']==0 and wrapper['driver_returncode']==0 and wrapper['inputs_unchanged_before_after'] is True
        library=C.CDLL(str(OUT/'cubincheck.so'))
        library.cubin_check.argtypes=[C.POINTER(C.c_uint8),C.c_int64];library.cubin_check.restype=C.c_int64
        library.cubin_fact.argtypes=[C.POINTER(C.c_uint8),C.c_int64,C.c_int64];library.cubin_fact.restype=C.c_int64
        def native(raw):
            array=(C.c_uint8*65536).from_buffer_copy(raw[:65536].ljust(65536,b'\x00'))
            return int(library.cubin_check(array,len(raw)))
        def check(raw,wanted,name,where):
            py=oracle.check(raw)[0];code=native(raw)
            row={'name':name,'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest(),'expected_code':wanted,
                 'oracle_code':py,'native_code':code,'passed':py==code==wanted}
            receipt[where].append(row);assert row['passed'],row
        expected=json.loads((P/'upstream/spec/facts_expected.json').read_text())['results']
        manifest=json.loads((UPSTREAM/'corpus/manifest.json').read_text())
        byname={row['file']:row for row in manifest}
        assert len(expected)==len(manifest)==78
        for row in expected:
            path=UPSTREAM/row['file'];raw=path.read_bytes();old=byname[path.name]
            assert hashlib.sha256(raw).hexdigest()==old['sha256']
            check(raw,row['code'],row['file'],'original_corpus')
        faults=json.loads((UPSTREAM/'mutants/manifest.json').read_text());assert len(faults)==375
        receipt['original_fault_manifest_sha256']=sha(UPSTREAM/'mutants/manifest.json')
        for row in faults:
            raw=(UPSTREAM/'mutants'/row['file']).read_bytes()
            assert len(raw)==row['bytes'] and hashlib.sha256(raw).hexdigest()==row['sha256']
            assert row['check_id_expected']!=0
            check(raw,row['check_id_expected'],row['file'],'original_faults')
        for manifest_name in ('controls.json','derived_bases.json'):
            values=json.loads((UPSTREAM/'mutants'/manifest_name).read_text());assert len(values)==5
            for row in values:
                raw=(UPSTREAM/'mutants'/row['file']).read_bytes()
                assert len(raw)==row['bytes'] and hashlib.sha256(raw).hexdigest()==row['sha256']
                check(raw,0,row['file'],'original_positive_controls')
        preparation=json.loads((P/'preparation_receipt.json').read_text())
        specs=json.loads((GEMM/'gemm_specs.json').read_text());kernels={x['name']:x for x in specs['kernels']}
        for kernel in specs['kernels']:
            path=GEMM/'out/cubins'/('rattle_gemm_'+kernel['name']+'.cubin');raw=path.read_bytes()
            assert sha(path)==kernel['cubin_sha256']
            check(raw,0,kernel['name'],'images')
        for added in preparation['additional_forms']:
            example=added['examples'][0];kernel=kernels[example['image']]
            raw=(GEMM/'out/cubins'/('rattle_gemm_'+example['image']+'.cubin')).read_bytes()
            offset=kernel['text_offset']+example['offset'];word=int.from_bytes(raw[offset:offset+16],'little')
            op=word&0xfff;layout={f[0]:f for f in oracle.LAYOUTS[op]}
            def planted(name,word2,wanted,positive=False):
                mutant=bytearray(raw);mutant[offset:offset+16]=word2.to_bytes(16,'little')
                check(bytes(mutant),wanted,f'form{added["id"]}_{name}',
                      'new_positive_controls' if positive else 'new_negative_controls')
                receipt['new_positive_controls' if positive else 'new_negative_controls'][-1].update(form_id=added['id'],text_offset=example['offset'])
            def setfield(name,value):
                _,kind,pos,width=layout[name];assert 0<=value<(1<<width)
                return (word&~(((1<<width)-1)<<pos))|(value<<pos)
            lm,hm=oracle.field_masks(op)
            assert ((lm|(hm<<64))>>100)&1==0
            planted('fixed_bit100',word^(1<<100),705)
            field=next(n for n,k,pos,width in oracle.LAYOUTS[op] if k=='R' and n in oracle.FREE[op])
            planted('register254',setfield(field,254),708)
            planted('valid_register0',setfield(field,0),0,True)
            planted('guard_not_PT',setfield('G',15),706 if 'G' in oracle.FREE[op] else 705)
            if 'Coff' in layout:
                planted('bank1',setfield('Cbank',1),705)
                planted('constant_offset_beyond_bank',setfield('Coff',(1<<14)-1),711 if 'Coff' in oracle.FREE[op] else 705)
        assert len(receipt['new_negative_controls'])==26 and len(receipt['new_positive_controls'])==6
        paths=[str(GEMM/'out/cubins'/('rattle_gemm_'+k['name']+'.cubin')) for k in specs['kernels']]
        result=subprocess.run([str(OUT/'driver'),str(OUT/'cubincheck.so'),*paths],capture_output=True,text=True,check=True)
        rows=[json.loads(s) for s in result.stdout.splitlines()]
        assert len(rows)==2 and all(row['code']==0 for row in rows)
        for row in rows:
            expected=oracle.report(row['file'])
            assert row['facts']==expected['facts']
            assert row['facts']['fact_index']['13']==124
        receipt['exact_image_native_rows']=rows
        receipt['strict_checker_build_passed']=True;receipt['negative_controls_passed']=True;receipt['passed']=True
    except Exception as error:
        receipt['errors'].append({'type':type(error).__name__,'message':str(error)})
    receipt['finished_unix']=time.time()
    receipt['counts']={n:len(receipt[n]) for n in ('original_corpus','original_faults','original_positive_controls','new_negative_controls','new_positive_controls','images')}
    receipt['scope']='CPU structural binary checks and finite negative controls. Strict Rattle contracts do not establish NVIDIA instruction semantics or GPU numerical correctness.'
    output.write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'passed':receipt['passed'],'counts':receipt['counts'],'errors':receipt['errors']}),flush=True)
    return 0 if receipt['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
