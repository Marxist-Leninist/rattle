#!/usr/bin/env python3
"""Independent exact external input/output oracle; no fallback to Rattle/Python implementation."""
import hashlib, json, pathlib, random, struct, subprocess, sys
P=pathlib.Path(__file__).resolve().parent
ELF=pathlib.Path(sys.argv[1]) if len(sys.argv)>1 else P/'runtime.elf'
MAX=(1<<64)-1
def pack(h,p,v):return struct.pack('>BB6Q',h,p,*v)
def expect(packet):
    if len(packet)!=50:return (0,0)
    h,p,*v=struct.unpack('>BB6Q',packet)
    if h>=3 or p>=2:return (0,0)
    # Independent deinterleave instead of direct 2*h+p implementation.
    return (1,(v[::2] if p==0 else v[1::2])[h])
def corpus():
    rng=random.Random(20261226);rows=[]
    boundaries=[
        (0,1,2,3,4,MAX), (MAX,MAX-1,1<<63,(1<<63)-1,1,0),
        (0,)*6,(MAX,)*6,
        (0x0102030405060708,0x8877665544332211,0xFF00000000000000,0x00000000000000FF,0xAA55AA55AA55AA55,0x55AA55AA55AA55AA),
        tuple(1<<i for i in (0,8,16,24,32,63))]
    for v in boundaries:
        for h in range(3):
            for p in range(2):rows.append(('boundary',pack(h,p,v)))
    for _ in range(768):
        rows.append(('random_valid',pack(rng.randrange(3),rng.randrange(2),[rng.getrandbits(64) for _ in range(6)])))
    for _ in range(384):
        h,p=rng.randrange(3),rng.randrange(2)
        if rng.randrange(2):h=rng.randrange(3,256)
        else:p=rng.randrange(2,256)
        rows.append(('random_invalid',pack(h,p,[rng.getrandbits(64) for _ in range(6)])))
    v=[11,22,33,44,55,66]
    for h in range(3):
        for p in range(2):
            for field in range(8):
                if field==0: q=pack(3,p,v);cat='one_field_invalid_half'
                elif field==1:q=pack(h,2,v);cat='one_field_invalid_parity'
                else:
                    a=v[:];a[field-2]^=1<<63
                    q=pack(h,p,a);cat='one_field_selected' if a[field-2]!=v[field-2] and field-2==2*h+p else 'one_field_nonselected'
                rows.append((cat,q))
            rows.append(('one_field_valid_parity_flip',pack(h,1-p,v)))
    full=pack(2,1,(0,1,2,3,4,MAX))
    for k in range(50):rows.append(('truncated',full[:k]))
    for suffix in (b'\x00',b'\xff',b'\x01\x02',bytes(50)):rows.append(('trailing_rejected',full+suffix))
    return rows
def main():
    pin=hashlib.sha256(ELF.read_bytes()).hexdigest()
    assert pin=="44a2da615a53c387c068fb5be56760c7eca93a701796f1384777edf86874b237"
    cases=corpus();categories={};outputs=set();records=[];wrong_plus1=wrong_status=wrong_parity=0
    for cat,p in cases:
        want=expect(p);r=subprocess.run([str(ELF)],input=p,capture_output=True,timeout=2)
        assert r.returncode==0 and len(r.stdout)==9 and not r.stderr,(cat,len(p),r.returncode,r.stderr)
        got=struct.unpack('<BQ',r.stdout);assert got==want,(cat,p.hex(),got,want)
        categories[cat]=categories.get(cat,0)+1;outputs.add(got)
        records.append(dict(category=cat,input_hex=p.hex(),output_hex=r.stdout.hex(),rc=r.returncode))
        wrong_status+=((1-want[0],want[1])!=got)
        if want[0]:
            wrong_plus1+=((1,(want[1]+1)&MAX)!=got)
            h,par,*v=struct.unpack('>BB6Q',p)
            wrong_parity+=((1,(v[::2] if par else v[1::2])[h])!=got)
    assert (1,MAX) in outputs and (0,0) in outputs
    assert categories['truncated']==50 and categories['one_field_selected']==6 and categories['one_field_nonselected']==30
    data=('\n'.join(json.dumps(r,sort_keys=True,separators=(',',':')) for r in records)+'\n').encode()
    (P/'input-output.jsonl').write_bytes(data)
    result=dict(artifact_sha256=pin,cases=len(records),category_counts=categories,unique_output_pairs=len(outputs),mismatches=0,
        valid_max_accepted=True,invalid_zero_distinct=True,wrong_plus_one_mismatches=wrong_plus1,wrong_status_mismatches=wrong_status,
        wrong_parity_mismatches=wrong_parity,input_output_manifest_sha256=hashlib.sha256(data).hexdigest(),
        scope="actual external native stdin bytes and stdout bytes; conditional stdio axioms, no full executable theorem")
    print(json.dumps(result,indent=2,sort_keys=True))
if __name__=='__main__':main()

