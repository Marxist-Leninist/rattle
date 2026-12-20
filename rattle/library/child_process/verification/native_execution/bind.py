#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Bind reviewed upstream execution/post-fetch theorems to selected ELF bytes.

Trusted orchestration: AnTT checks the proposition; this script checks hashes and
uses the previously reviewed ELF binder. It proves no live mapping or fetch.
"""
import argparse, hashlib, importlib.util, json, subprocess, sys
from pathlib import Path
sys.dont_write_bytecode = True
BASE = Path(__file__).resolve().parent.parent
OLD_BINDER = BASE/'native_antt/bind_image.py'
OLD_BINDER_SHA = 'f156a4318d8ba7b9caa719ff15ccea52fe5a7c000c4279daa409a17e9aef2bd5'
SOURCE_SHA = '4808b4c05c0427f4c69b47205869b4ceba54705e46cda2eaa1fe7bce5217f989'
INTERFACE_SHA = '797909a2656b0384819ab7edcc5967cddf561838b0eca822ee730b452a5825ff'
PRIOR_SHA = 'f0f99720a18e5d9ddfe011057951f98878e8ed425f28b4b7cc2ea7fbe7cc0001'
COMPILER_SHA = '31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a'
RUNNER_SHA = 'a281e6b319e21710bfea987bd42550ec9c880eb3de0573e607ae53c6b9792ea9'
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(x, why):
    if not x: raise RuntimeError(why)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--elf',type=Path,required=True)
    ap.add_argument('--elf-sha256',required=True)
    ap.add_argument('--proof-receipt',type=Path,required=True)
    ap.add_argument('--proof-receipt-sha256',required=True)
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    require(not a.output.exists(),'Output already exists')
    require(sha(a.proof_receipt)==a.proof_receipt_sha256,'Execution proof receipt differs')
    proof=json.loads(a.proof_receipt.read_text())
    require(proof['status']=='passed' and proof['returncode']==0 and
            proof['lemma_checked'] and proof['input_observations_unchanged'],'Execution proof did not pass')
    require(proof['added_axioms']==[] and proof['runner_sha256']==RUNNER_SHA,'Unreviewed checker inputs')
    require(proof['lemma_files']=={'Lib.antt':SOURCE_SHA},'The exact reviewed proposition source is required')
    require(proof['lemma_interface_sha256']==INTERFACE_SHA,'Reviewed interface differs')
    require(proof['compiler_sha256']==COMPILER_SHA,'Compiler differs')
    require(proof['model_receipt_sha256']==PRIOR_SHA,'Prerequisite receipt differs')
    require(sha(OLD_BINDER)==OLD_BINDER_SHA,'Reviewed byte binder differs')
    helper_path=BASE/'rattle_lifecycle/verify.py'
    require(sha(helper_path)==proof['input_helper_sha256'],'Input helper differs')
    spec=importlib.util.spec_from_file_location('x86_exec_bind_inputs',helper_path)
    helper=importlib.util.module_from_spec(spec); spec.loader.exec_module(helper)
    command=proof['command']
    compiler=Path(command[0])
    require(sha(compiler)==COMPILER_SHA and command[1]=='logic','Wrong compiler invocation')
    manifest=Path(command[command.index('--logic-hashes')+1])
    cache=a.proof_receipt.parent/'checked_logic'
    snapshot=a.proof_receipt.parent/'lemma'
    original=Path(proof['lemma_original'])
    prior=Path(proof['model_receipt'])
    require(sha(prior)==PRIOR_SHA,'Prior receipt differs')
    def verify():
        require(sha(manifest)==proof['logic_hashes_sha256'],'Manifest differs')
        helper.require_same('logic inputs',proof['logic_sources'],helper.logic_inputs(command,manifest))
        helper.require_same('compiled cache',proof['checked_logic_output'],helper.tree_fingerprint(cache))
        helper.require_same('snapshot',proof['lemma_source_fingerprint'],helper.tree_fingerprint(snapshot))
        helper.require_same('original',proof['lemma_source_fingerprint'],helper.tree_fingerprint(original))
        require(sha(snapshot/'Lib.antt')==SOURCE_SHA,'Reviewed proposition changed')
        require(sha(cache/'WaitExecution.oantt')==INTERFACE_SHA,'Interface changed')
    verify()
    observed=[Path(__file__).resolve(),OLD_BINDER,helper_path,compiler,a.elf,a.proof_receipt,
              prior,manifest,a.proof_receipt.parent/'check.log',
              a.proof_receipt.parent/'runner-snapshot.py']
    before={str(p):sha(p) for p in observed}
    require(before[str(a.elf)]==a.elf_sha256,'Installed candidate differs')
    require(before[str(a.proof_receipt.parent/'check.log')]==proof['check_log_sha256'],'Proof log differs')
    require(before[str(a.proof_receipt.parent/'runner-snapshot.py')]==RUNNER_SHA,'Runner snapshot differs')
    bytes_receipt=a.output.with_name(a.output.stem+'.decoded-bytes.json')
    require(not bytes_receipt.exists(),'Byte-binding output already exists')
    subprocess.run([sys.executable,str(OLD_BINDER),'--elf',str(a.elf),'--elf-sha256',a.elf_sha256,
        '--proof-receipt',str(prior),'--proof-receipt-sha256',PRIOR_SHA,
        '--output',str(bytes_receipt)],check=True)
    bound=json.loads(bytes_receipt.read_text())
    require(bound['status']=='passed' and bound['selected_instruction_count']==6
            and bound['selected_instruction_bytes']==18,'Unexpected byte binding')
    verify()
    require({str(p):sha(p) for p in observed}==before,'Input changed across binding')
    sites=[]
    for item in bound['sites']:
        register=item['body_instantiation']['destination']
        sites.append({'symbol':item['symbol'],'relative_range':[item['relative_offset'],item['relative_offset']+3],
                      'bytes':item['bytes'],'execution_theorem':'WaitExecution.execute_'+register+'_bytes',
                      'postfetch_theorem':'WaitExecution.postfetch_'+register+'_bytes'})
    result={'status':'passed','scope':'upstream_decoded_execution_and_postfetch_transition',
        'elf':str(a.elf),'elf_sha256':a.elf_sha256,'proof_receipt':str(a.proof_receipt),
        'proof_receipt_sha256':a.proof_receipt_sha256,'reviewed_proposition_sha256':SOURCE_SHA,
        'lemma_interface_sha256':INTERFACE_SHA,'decoded_byte_binding':str(bytes_receipt),
        'decoded_byte_binding_sha256':sha(bytes_receipt),'input_sha256':before,
        'input_observations_unchanged':True,'sites':sites,'selected_instruction_count':6,
        'selected_instruction_bytes':18,'added_unique_byte_coverage_over_previous_binding':0,
        'proof_strengthened_for_previously_bound_sites':True,'added_axioms':[],
        'whole_native_verdict':False,'complete_adapter_proved':False,'foreign_call_proved':False,
        'fetch_proved':False,'whole_instruction_cycle_proved':False,'live_mapping_proved':False,
        'execution_conditions':['starting mode long64','no pending CET ENDBR requirement'],
        'postfetch_profile':['CR0.PE true','EFER.LMA true','CS code64','VM false','TF false',
            'CR4.CET false','DR7 enable bits zero','working RIP supplied as initial RIP plus three'],
        'not_claimed':['instruction fetch or translation','beforeFetch admission','complete cycle or commit',
            'other adapter instructions','foreign call or libc','live register observations',
            'scheduler or kernel composition','whole compiler correctness']}
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'status':'passed','sites':len(sites),'selected_bytes':18,'receipt':str(a.output)}))
if __name__=='__main__': main()
