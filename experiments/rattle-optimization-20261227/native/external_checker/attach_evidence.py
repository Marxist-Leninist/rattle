#!/usr/bin/env python3
"""Attach successful, separately built checker evidence to GEMM prelaunch.

No GPU execution. Refuses failed controls, changed compiled bytes or an existing
attachment. Full raw SG envelopes and unrelated coordination are not copied.
"""
from pathlib import Path
import hashlib,json,shutil

P=Path(__file__).resolve().parent
GEMM=P.parent/'attempt2'
DEST=GEMM/'external_checker'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    controls=json.loads((P/'control_receipt.json').read_text())
    assert controls['passed'] is True and controls['errors']==[]
    assert controls['strict_checker_build_passed'] is True and controls['negative_controls_passed'] is True
    assert controls['checker_sha256']==sha(P/'build_v1/cubincheck.so')
    assert controls['source_sha256']==sha(P/'candidate_v1/rattle/cubincheck.rt')
    assert controls['runner_sha256']==sha(P/'check_controls.py')
    assert controls['counts']=={'original_corpus':78,'original_faults':375,'original_positive_controls':10,
                                'new_negative_controls':26,'new_positive_controls':6,'images':2}
    assert not DEST.exists() and not (GEMM/'structural_checker.json').exists()
    DEST.mkdir()
    names=['prepare_extension.py','capture_build_inputs.py','build_once.py','check_controls.py','attach_evidence.py',
           'build_inputs.json','preparation_receipt.json','build_wrapper_receipt.json','control_receipt.json','coord_build_receipt.json',
           'build_v1/cubincheck.so','build_v1/cubincheck.so.axioms','build_v1/driver','build_v1/build_receipt.json']
    for root in ('candidate_v1','upstream'):
        names += [p.relative_to(P).as_posix() for p in (P/root).rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    for name in sorted(set(names)):
        source=P/name;assert source.is_file() and not source.is_symlink()
        out=DEST/name;out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,out)
    pins={p.relative_to(GEMM).as_posix():sha(p) for p in DEST.rglob('*') if p.is_file()}
    specs=json.loads((GEMM/'gemm_specs.json').read_text())
    image_pins={k['name']:sha(GEMM/'out/cubins'/('rattle_gemm_'+k['name']+'.cubin')) for k in specs['kernels']}
    assert all(image_pins[k['name']]==k['cubin_sha256'] for k in specs['kernels'])
    report={'schema':'gemm-versioned-cubin-structure-v1','passed':True,'returncode':0,
            'strict_checker_build_passed':True,'negative_controls_passed':True,
            'image_sha256':image_pins,'rows':controls['exact_image_native_rows'],'local_evidence_sha256':pins,
            'checker_version':'isolated six-form extension of pinned118-form upstream;124total',
            'upstream_spec_sha256':'612bab5d062cf613ae4ac54e7efa1024807f994656f2655b9d08abd9fdf0bd47',
            'shared_build_id':'6f0a6e916f33f3e4c262715bcfbb0ebd70f7a958a246873256ea7f95f4d5816d',
            'provenance':'Upstream checker and strict recipe reused unchanged except six appended signatures, two new layouts and corresponding form-count constants. Existing118 forms and FREE masks preserved. Independent NVIDIA disassembly listings reused; extension and its controls prepared in this experiment.',
            'scope':'Bounded structural cubin checks and finite CPU controls; no full instruction semantics or GPU floating-point refinement theorem.',
            'gpu_launches':0,'raw_sg_transport_or_inbox_included':False}
    (GEMM/'structural_checker.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'attached':True,'files':len(pins),'bytes':sum((GEMM/n).stat().st_size for n in pins),
                      'checker_sha256':controls['checker_sha256'],'codes':[r['code'] for r in report['rows']]}))


if __name__=='__main__':main()
