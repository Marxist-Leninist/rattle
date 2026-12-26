import hashlib,sys,os
P='rattle/experiments/factored-training-e2e-20261226/'
ok=bad=0
for line in open('pub_blobs.tsv'):
    path,bsha,size=line.rstrip('\n').split('\t')
    rel=path[len(P):]
    d=open(os.path.join('pub',rel),'rb').read()
    h=hashlib.sha1(b'blob %d\0'%len(d)+d).hexdigest()
    if h==bsha and len(d)==int(size): ok+=1
    else:
        bad+=1; print('MISMATCH',rel,len(d),size,h,bsha)
print('blob sha ok',ok,'bad',bad)
