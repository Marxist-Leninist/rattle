import json,os,hashlib
T='<retained-toolchain>'
r=json.load(open(T+'/retention_receipt.json'))
tot=0;miss=0;bad=0
for p,hh in r['files'].items():
    fp=os.path.join(T,p)
    if not os.path.exists(fp): miss+=1; continue
    tot+=os.path.getsize(fp)
print('receipt files',len(r['files']),'missing',miss,'actual byte sum',tot,'claimed',r['estimated_bytes'],'diff',tot-r['estimated_bytes'])
on=set()
for root,ds,fs in os.walk(T):
    for f in fs: on.add(os.path.relpath(os.path.join(root,f),T))
print('on disk not in receipt:',sorted(on-set(r['files']))[:10])
for cand in ['<logic-profile>/profile.json', '<authors-work>/repro/logic_profile.json']:
    try: print(cand, hashlib.sha256(open(cand,'rb').read()).hexdigest())
    except Exception as e: print(cand,'ERR',e)
