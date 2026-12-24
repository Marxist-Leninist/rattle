import json,random,pathlib,hashlib
P=(2013265921,1811939329);R=2**32;rng=random.Random(123456)
rows=[]
for p in P:
 np=(-pow(p,-1,R))%R;r2=R*R%p;assert (p*np+1)%R==0
 def mont(a,b):
    t=a*b;m=(t%R*np)%R;assert (t+m*p)%R==0 and t+m*p<2**64
    u=(t+m*p)//R;assert u<2*p;return u-p if u>=p else u
 for a,b in [(0,0),(0,p-1),(1,1),(1,p-1),(p-1,p-1)]+[(rng.randrange(p),rng.randrange(p)) for _ in range(2048)]:
    aa=mont(a,r2);bb=mont(b,r2);z=mont(aa,bb);expected=a*b%p
    assert aa==a*R%p and bb==b*R%p and mont(z,1)==expected
    rows.append(dict(prime=p,a=a,b=b,mont_a=aa,mont_b=bb,mont_product=z,decoded=expected))
out=pathlib.Path('mont-oracle.json');out.write_text(json.dumps(rows,separators=(',',':')))
print('MONT_INDEPENDENT_EXACT',len(rows),hashlib.sha256(out.read_bytes()).hexdigest())
