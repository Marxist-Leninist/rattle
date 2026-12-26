import json,hashlib,os
T='<retained-toolchain>'
r=json.load(open(T+'/retention_receipt.json'))
for k,v in r.items():
    if isinstance(v,(dict,list)): print('RR',k,type(v).__name__,len(v))
    else: print('RR',k,'=',str(v)[:200])
# try to find byte accounting
files=r.get('files') or r.get('file_hashes') or {}
if isinstance(files,dict):
    tot=0;n=0
    for p,meta in files.items():
        if isinstance(meta,dict) and 'bytes' in meta: tot+=meta['bytes'];n+=1
    print('receipt files',len(files),'with bytes',n,'sum',tot)
    ks=list(files.items())[:2]; print(str(ks)[:400])
d=json.load(open('pub/gpu/repro/dependency_manifest.json'))
def h(p): return hashlib.sha256(open(p,'rb').read()).hexdigest()
ok=bad=miss=0
for name,hh in d['checked_logic_files'].items():
    p=os.path.join(T,'checked_logic',name)
    if not os.path.exists(p): miss+=1; continue
    if h(p)==hh: ok+=1
    else: bad+=1
print('checked_logic_files: ok',ok,'bad',bad,'missing',miss,'of',len(d['checked_logic_files']))
n_on_disk=sum(len(fs) for _,_,fs in os.walk(os.path.join(T,'checked_logic')))
print('files on disk under checked_logic',n_on_disk)
ok=bad=miss=0
for name,hh in d['core_files'].items():
    p=os.path.join(T,'core_fma',name)
    if not os.path.exists(p): miss+=1; print('core missing',name); continue
    if h(p)==hh: ok+=1
    else: bad+=1; print('core diff',name)
print('core_files ok',ok,'bad',bad,'missing',miss)
print('logic_hashes_sha256',d['logic_hashes_sha256'], h(T+'/verdict.hashes')==d['logic_hashes_sha256'])
print('profile_sha256',d['profile_sha256'],'orig',h(T+'/original_logic_profile.json')==d['profile_sha256'],'remapped',h(T+'/logic_profile.json')==d['profile_sha256'])
print('orig dep manifest == published',h(T+'/original_dependency_manifest.json')==h('pub/gpu/repro/dependency_manifest.json'))
for k in d:
    if k not in('checked_logic_files','core_files'): print('DEP',k,'=',str(d[k])[:120])
