#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Ask the genuine checker to refuse one selected, deliberately mutated proof term."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True
WORK_ROOT = Path('/run/rattle-native-antt-20261220')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--proof-receipt',type=Path,required=True)
    p.add_argument('--proof-receipt-sha256',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--case',choices=('wrong_sign_extension','wrong_modrm_source'),required=True)
    a=p.parse_args()
    work=a.output.resolve()
    require(work.parent==WORK_ROOT and not work.exists(),'Use a fresh direct child of the work root')
    require(sha(a.proof_receipt)==a.proof_receipt_sha256,'Positive receipt differs')
    positive=json.loads(a.proof_receipt.read_text())
    require(positive['status']=='passed' and positive['lemma_checked'] is True,
            'The positive lemma has not passed')
    self_path=Path(__file__).resolve()
    runner=self_path.parent/'check_lemma.py'
    before={str(x):sha(x) for x in [self_path,runner,a.proof_receipt]}
    require(before[str(runner)]==positive['runner_sha256'],'Positive checker runner differs')
    source=a.proof_receipt.parent/'lemma'
    require({name:sha(source/name) for name in positive['lemma_files']}==positive['lemma_files'],
            'Positive source snapshot differs')
    work.mkdir(mode=0o700)
    mutant=work/'source'
    shutil.copytree(source,mutant)
    if a.case=='wrong_sign_extension':
        lib=mutant/'Lib.antt'
        old=lib.read_text()
        target='Bits.zext 64 (Bits.sext 64 (Bits.zext 32 (Table.get r.gpr src)))'
        require(old.count(target)==1,'The intended signed-extension statement changed')
        lib.write_text(old.replace(target,
            'Bits.zext 64 (Bits.zext 64 (Bits.zext 32 (Table.get r.gpr src)))'))
    else:
        decode=mutant/'Decode.antt'
        old=decode.read_text()
        target='rdi_bytes = [ 0x48 # 8, 0x63 # 8, 0xff # 8 ]'
        require(old.count(target)==1,'The intended concrete byte vector changed')
        decode.write_text(old.replace(target,'rdi_bytes = [ 0x48 # 8, 0x63 # 8, 0xfe # 8 ]'))
    mutant_sha256={name:sha(mutant/name) for name in positive['lemma_files']}
    checked=WORK_ROOT/(work.name+'-check')
    require(not checked.exists(),'Negative checker output already exists')
    command=[sys.executable,str(runner),'--model-receipt',positive['model_receipt'],
             '--model-receipt-sha256',positive['model_receipt_sha256'],
             '--lemma-dir',str(mutant),'--output',str(checked)]
    with (work/'driver.log').open('w') as log:
        result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=280)
    negative=json.loads((checked/'receipt.json').read_text())
    diagnostic=(checked/'check.log').read_text()
    body=('in `WaitAdapter`:' in diagnostic and 'Bits.zext' in diagnostic
          and 'Bits.sext' in diagnostic)
    encoding=('in `WaitAdapter.Decode`:' in diagnostic and 'rdi_bytes' in diagnostic)
    require(negative['status']=='failed' and negative['returncode']==1 and
            negative['input_observations_unchanged'] is True,
            'The negative command did not fail as an ordinary checked proof refusal')
    require(before=={path:sha(path) for path in before},'Negative harness input changed')
    require({name:sha(source/name) for name in positive['lemma_files']}==positive['lemma_files'],
            'Positive source snapshot changed')
    selected_refused={'wrong_sign_extension':body,'wrong_modrm_source':encoding}[a.case]
    receipt={'status':'passed' if selected_refused else 'incomplete',
             'scope':'selected_negative_control','selected_control':a.case,
             'mutant_sha256':mutant_sha256,'positive_receipt':str(a.proof_receipt),
             'positive_receipt_sha256':a.proof_receipt_sha256,'command':command,
             'input_sha256':before,'negative_receipt':str(checked/'receipt.json'),
             'negative_receipt_sha256':sha(checked/'receipt.json'),
             'check_log_sha256':sha(checked/'check.log'),
             'selected_proof_term_refused':selected_refused,
             'observed_diagnostic_markers':{'wrong_sign_extension':body,'wrong_modrm_source':encoding},
             'input_observations_unchanged':True,'driver_returncode':result.returncode}
    (work/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))
    require(selected_refused,'The checker did not report the intended selected type error')


if __name__=='__main__':
    main()
