#!/usr/bin/env python3
"""Bind Rattle output bytes to the checked word-list and prior static receipt."""
import hashlib,json,re,struct,sys
from pathlib import Path
B=Path(__file__).resolve().parent
kind=sys.argv[1] if len(sys.argv)>1 else 'corrected';assert kind in ['checked','corrected']
P=B/('stage_corrected' if kind=='corrected' else 'stage')
O=B/'out'/kind;raw=(O/'mode4.cubin').read_bytes()
base0=(O/'mode0.cubin').read_bytes();base2=(O/'mode2.cubin').read_bytes()
spec=(P/'LastKVSm75.antt').read_text().split('body_lastkv =',1)[1].split('abbrev pub lastkv_fp32',1)[0]
found=re.findall(r'\(sm75_(imm_word|const_word|fadd_neg_word) ([\d ]+), sm75_top_word (\d+) (\d+)\)',spec)
assert len(found)==9
words=[]
for encoding,args,control,body in found:
 v=list(map(int,args.split()))
 if encoding=='imm_word':op,rd,rs,arg=v;lo=op+(rd<<16)+(rs<<24)+(arg<<32)
 elif encoding=='const_word':op,rd,rs,arg=v;assert arg%4==0;lo=op+(rd<<16)+(rs<<24)+((arg//4)<<40)
 else:op,rd,rs,rs2,neg=v;lo=op+(rd<<16)+(rs<<24)+(rs2<<32)+(neg<<63)
 words.append((lo,(int(control)<<40)+int(body)))
assert len(raw)==2984
for i,pair in enumerate(words):assert struct.unpack_from('<QQ',raw,1760+16*i)==pair,('word',i)
assert raw[:1664]==base2[:1664] and raw[2048:]==base2[2048:]
assert raw[1664:1760]==base0[1664:1760]
assert raw[1904:2048]==base2[1904:2048]
h=hashlib.sha256(raw).hexdigest()
prior=json.loads((B/'inputs/control/CONTROL-RESULT.json').read_text())
assert prior['candidate_sha256']=='da777ff982bf9093fd645d304b85fe163871743d2e0c435a4172500e967ce8e7'
changes=[]
if kind=='corrected':
 old_path=B/'out/checked/mode4.cubin'
 if old_path.exists():old=old_path.read_bytes()
 else:
  oldbuf=bytearray(raw);hi=struct.unpack_from('<Q',oldbuf,1664+14*16+8)[0]
  struct.pack_into('<Q',oldbuf,1664+14*16+8,(hi&~(15<<41))|(4<<41));old=bytes(oldbuf)
 assert hashlib.sha256(old).hexdigest()==prior['candidate_sha256']
 expected=bytearray(old);lo,hi=struct.unpack_from('<QQ',old,1664+14*16)
 assert hi==0xfc80000000000
 struct.pack_into('<Q',expected,1664+14*16+8,(hi&~(15<<41))|(15<<41))
 assert raw==bytes(expected) and h=='e7bf2d251cf4696a7b612fae096b02d8da005a4a78ef62ac9ca7947328c10150'
 changes=[i for i,(a,b) in enumerate(zip(old,raw)) if a!=b];assert changes==[1901]
else:assert h==prior['candidate_sha256']
assert all(v=='rejected' for v in prior['named_controls'].values())
r={'passed':True,'kind':kind,'checked_body_words':len(words),'cubin_sha256':h,'changed_offsets_from_rejected_original':changes,'original_static_control_receipt_not_a_physical_qualification':True,'prior_control_receipt_sha256':hashlib.sha256((B/'inputs/control/CONTROL-RESULT.json').read_bytes()).hexdigest(),'scope':'Independent executable byte binding of checked word-list to exact Rattle-emitted cubin. Corrected candidate has only final FADD stall4-to15 change. Stdio side effects, pipeline latency, driver and hardware remain external assumptions.'}
(O/'encoding_receipt.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
