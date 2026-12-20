#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Bind the checked concrete MOVSXD byte theorems to selected on-disk ELF ranges.

The ELF parser and this small binding program are trusted glue. The AnTT result
proves decoding and instruction-body facts; it does not prove instruction fetch,
a whole machine step, memory accesses, the foreign call, or the whole adapter.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True
PROJECT = Path('/opt/sg-private/rattle-native-composition-20261220/repo/rattle/library/child_process')
REVIEWED_SOURCES = {
    'Lib.antt':'556d3f7e5910775979301d05dbb264a614a71e8afecdbb7ed7a88a2536caf395',
    'Decode.antt':'fe7ef1f445e96cd23bfee21c9228ed18917151e22701b2c2f0455289ae083f5f',
}
EXPECTED_COUNTS = {
    'child_process::rt_child_wait::adapter': {'rdi':1,'rsi':1,'rax':1},
    'child_process::rt_child_wait': {'rdi':0,'rsi':0,'rax':3},
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def module(path, name):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--elf',type=Path,required=True)
    p.add_argument('--elf-sha256',required=True)
    p.add_argument('--proof-receipt',type=Path,required=True)
    p.add_argument('--proof-receipt-sha256',required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    require(not a.output.exists(),'Output already exists')
    self_path=Path(__file__).resolve()
    helper_path=PROJECT/'verification/rattle_lifecycle/verify.py'
    image_path=PROJECT/'verification/abi/image.py'
    objdump=Path(shutil.which('objdump')).resolve()
    before={str(x):sha256(x) for x in [self_path,helper_path,image_path,objdump,a.elf,a.proof_receipt]}
    require(re.fullmatch('[0-9a-f]{64}',a.elf_sha256) is not None,'Expected a SHA-256 pin')
    require(before[str(a.elf)]==a.elf_sha256,'The candidate ELF differs')
    require(before[str(a.proof_receipt)]==a.proof_receipt_sha256,'Proof receipt differs')
    h=module(helper_path,'native_antt_binding_inputs')
    elf=module(image_path,'native_antt_binding_image')
    proof=json.loads(a.proof_receipt.read_text())
    require(proof['status']=='passed' and proof['returncode']==0 and
            proof['lemma_checked'] is True and proof['input_observations_unchanged'] is True,
            'The AnTT lemma prerequisite did not pass')
    require(before[str(helper_path)]==proof['input_helper_sha256'],'Input helper differs')
    require(proof['added_axioms']==[],'Unexpected extra axiom')
    source=a.proof_receipt.parent/'lemma'
    require(proof['lemma_files']==REVIEWED_SOURCES,
            'The checked source set is not the exact reviewed proposition set')
    require({name:sha256(source/name) for name in REVIEWED_SOURCES}==REVIEWED_SOURCES,
            'A reviewed proposition source differs')
    h.require_same('checked lemma snapshot',proof['lemma_source_fingerprint'],
                   h.tree_fingerprint(source))
    h.require_same('current lemma source',proof['lemma_source_fingerprint'],
                   h.tree_fingerprint(Path(proof['lemma_original'])))
    cache=a.proof_receipt.parent/'checked_logic'
    h.require_same('checked lemma cache',proof['checked_logic_output'],h.tree_fingerprint(cache))
    require(sha256(cache/'WaitAdapter.oantt')==proof['lemma_interface_sha256'],
            'Lemma interface differs')
    lemma_interfaces={name:sha256(cache/name) for name in ['WaitAdapter.oantt','WaitAdapter.Decode.oantt']}
    command=proof['command']
    manifest=Path(command[command.index('--logic-hashes')+1])
    h.require_same('checked logic manifest',proof['logic_hashes_sha256'],sha256(manifest))
    h.require_same('checked logic inputs',proof['logic_sources'],h.logic_inputs(command,manifest))
    decode=(source/'Decode.antt').read_text()
    byte_vectors={}
    for name in ['rdi','rsi','rax']:
        pattern=(r'(?m)^abbrev pub '+name+r'_bytes : List Byte\n'+name+r'_bytes = '
                 r'\[ ([^\]\n]+) \]$')
        hit=re.findall(pattern,decode)
        require(len(hit)==1,'Missing or ambiguous byte definition '+name)
        parts=hit[0].split(', ')
        require(all(re.fullmatch(r'0x[0-9a-fA-F]+ # 8',x) for x in parts),
                'Unsupported byte literal syntax')
        vector=bytes(int(x.split()[0],16) for x in parts)
        require(len(vector)==3,'Expected one three-byte MOVSXD')
        byte_vectors[name]=vector
        require(re.search(r'(?m)^pub decode_'+name+r' : ',decode) is not None,
                'Missing checked decoder theorem '+name)
    require(re.search(r'(?m)^pub movsxd32_64 : ',(source/'Lib.antt').read_text()) is not None,
            'Missing universal checked instruction-body theorem')
    image=elf.Image(a.elf.read_bytes())
    sites=[]
    intervals=[]
    disassemblies={}
    for symbol,expected_counts in EXPECTED_COUNTS.items():
        address,code,offset=image.function(symbol)
        listing=subprocess.check_output([str(objdump),'-d','--insn-width=16',
            '--start-address='+hex(address),'--stop-address='+hex(address+len(code)),str(a.elf)],
            text=True,env={'LC_ALL':'C','PATH':'/usr/bin:/bin'})
        rows=[]
        for line in listing.splitlines():
            match=re.match(r'^\s*([0-9a-f]+):\s+((?:[0-9a-f]{2}\s+)+)\s*(.*)$',line)
            if match:
                start=int(match[1],16)
                raw=bytes.fromhex(match[2])
                rows.append((start,raw,match[3].strip()))
        cursor=address
        counts={name:0 for name in byte_vectors}
        for start,raw,assembly in rows:
            require(start==cursor and raw==code[start-address:start-address+len(raw)],
                    'Disassembly does not exactly partition the symbol bytes')
            cursor+=len(raw)
            names=[name for name,value in byte_vectors.items() if value==raw]
            if not names:
                continue
            require(len(names)==1,'Ambiguous proved byte vector')
            register=names[0]
            counts[register]+=1
            relative=start-address
            end=start+len(raw)
            intervals.append((start,end))
            sites.append({'symbol':symbol,'symbol_address':address,'symbol_size':len(code),
                          'relative_offset':relative,'file_offset':offset+relative,
                          'start':start,'end':end,'bytes':raw.hex(),'assembly':assembly,
                          'decode_theorem':'WaitAdapter.Decode.decode_'+register,
                          'body_theorem':'WaitAdapter.movsxd32_64',
                          'body_instantiation':{'destination':register,'source':register}})
        require(cursor==address+len(code),'Disassembly did not cover the entire selected symbol')
        require(counts==expected_counts,'The selected normalization-instruction inventory changed')
        disassemblies[symbol]={'sha256':hashlib.sha256(listing.encode()).hexdigest(),
                              'listing':listing,'symbol_bytes_sha256':hashlib.sha256(code).hexdigest()}
    intervals.sort()
    require(all(intervals[i][1]<=intervals[i+1][0] for i in range(len(intervals)-1)),
            'Selected instruction intervals overlap')
    after={path:sha256(path) for path in before}
    require(before==after,'Binding input changed')
    h.require_same('lemma snapshot after binding',proof['lemma_source_fingerprint'],
                   h.tree_fingerprint(source))
    h.require_same('logic inputs after binding',proof['logic_sources'],h.logic_inputs(command,manifest))
    h.require_same('current lemma source after binding',proof['lemma_source_fingerprint'],
                   h.tree_fingerprint(Path(proof['lemma_original'])))
    h.require_same('lemma cache after binding',proof['checked_logic_output'],h.tree_fingerprint(cache))
    result={'status':'passed','scope':'on_disk_byte_decoding_and_instruction_body_facts',
            'whole_native_verdict':False,'complete_adapter_proved':False,
            'machine_cycle_proved':False,'foreign_call_proved':False,
            'elf':str(a.elf),'elf_sha256':a.elf_sha256,
            'reviewed_proposition_sources':REVIEWED_SOURCES,
            'lemma_interfaces':lemma_interfaces,'objdump':str(objdump),'disassemblies':disassemblies,
            'proof_receipt':str(a.proof_receipt),'proof_receipt_sha256':a.proof_receipt_sha256,
            'input_sha256':before,'input_observations_unchanged':True,
            'checked_byte_vectors':{k:v.hex() for k,v in byte_vectors.items()},
            'sites':sites,'instruction_range_union':intervals,
            'selected_instruction_count':len(sites),
            'selected_instruction_bytes':sum(b-a for a,b in intervals),
            'not_claimed':['instruction fetch','full execution-cycle dispatch and commit',
                           'RIP advancement','memory-save and reload composition',
                           'foreign call behavior','whole adapter execution','live executable mapping']}
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'status':'passed','selected_instructions':len(sites),
                      'selected_bytes':result['selected_instruction_bytes'],
                      'receipt':str(a.output)},indent=2))


if __name__=='__main__':
    main()
