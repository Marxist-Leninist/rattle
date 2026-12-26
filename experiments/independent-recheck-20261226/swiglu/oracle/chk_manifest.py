import hashlib,os
man={}
for line in open('perm_SHA256SUMS.txt'):
    h,p=line.rstrip('\n').split(None,1); p=p.lstrip('*'); 
    if p.startswith('./'): p=p[2:]
    man[p]=h
pub=[]
for root,ds,fs in os.walk('pub/gpu'):
    for f in fs: pub.append(os.path.relpath(os.path.join(root,f),'pub/gpu'))
pub.sort()
ok=bad=miss=0
for rel in pub:
    h=hashlib.sha256(open(os.path.join('pub/gpu',rel),'rb').read()).hexdigest()
    if rel not in man: miss+=1; print('NOT-IN-MANIFEST',rel)
    elif man[rel]==h: ok+=1
    else: bad+=1; print('HASH-DIFF',rel)
print('published files',len(pub),'match manifest',ok,'diff',bad,'not in manifest',miss)
allow=[l.strip() for l in open('pub/gpu/public_allowlist.txt') if l.strip()]
print('allowlist entries',len(allow))
print('allowlisted but not published:',sorted(set(allow)-set(pub)))
print('published but not allowlisted:',sorted(set(pub)-set(allow)))
# categories of the retained-only files
ret=sorted(set(man)-set(pub))
import collections
c=collections.Counter(p.split('/')[0] if '/' in p else '(top)' for p in ret)
print('retained-only files',len(ret),dict(c))
print([p for p in ret if not p.startswith('build/') and not p.startswith('out/rattle_gpu_swiglu_proved.so.cache')][:60])
