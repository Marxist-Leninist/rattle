"""Independent FP64 concatenated oracle; candidate emulates FP32 staged CUDA algorithm.
No CUDA execution or formal proof claimed. All data synthetic."""
import hashlib,json,math,random
import numpy as np

def key(namespace,model,tokenizer,tokens,positions,rope,dtype,layout):
    vals=(namespace,model,tokenizer,list(tokens),list(positions),rope,dtype,layout)
    if any(x is None or x=='' for x in vals):raise ValueError('missing identity')
    if len(vals[3])!=len(vals[4]):raise ValueError('position mismatch')
    return hashlib.sha256(json.dumps(vals,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def part(q,k,v,mask):
    if not np.isfinite(q).all():raise ValueError('query nonfinite')
    m=np.float32(-np.inf);z=np.float32(0);o=np.zeros(q.size,np.float32)
    scale=np.float32(1/math.sqrt(q.size))
    for i in range(len(k)):
        if not mask[i]:continue
        if not np.isfinite(k[i]).all() or not np.isfinite(v[i]).all():raise ValueError('kv nonfinite')
        score=np.float32(0)
        for x,y in zip(q,k[i]):score=np.float32(score+np.float32(x*y))
        s=np.float32(score*scale)
        if not np.isfinite(s):raise ValueError('score nonfinite')
        new=max(m,s);a=np.float32(0) if not z else np.exp(np.float32(m-new));b=np.exp(np.float32(s-new))
        z=np.float32(z*a+b);o=o*a+b*v[i];m=new
    return m,z,o

def merge(a,b):
    if not a[1]:return b
    if not b[1]:return a
    m=max(a[0],b[0]);ka=np.exp(np.float32(a[0]-m));kb=np.exp(np.float32(b[0]-m))
    return m,np.float32(a[1]*ka+b[1]*kb),a[2]*ka+b[2]*kb

def answer(s):
    if s[1]<=0:raise ValueError('no permitted key')
    y=s[2]/s[1]
    if not np.isfinite(y).all():raise ValueError('nonfinite output')
    return y

def joint_prefix(q,k,v,mask):
    """One staged K/V token for all rows, FP32 state per independent row."""
    rows,d=q.shape
    m=np.full(rows,-np.inf,np.float32);z=np.zeros(rows,np.float32);o=np.zeros_like(q)
    scale=np.float32(1/math.sqrt(d))
    if not np.isfinite(q).all():raise ValueError('query nonfinite')
    for j in range(len(k)):
        if not mask[j]:continue
        if not np.isfinite(k[j]).all() or not np.isfinite(v[j]).all():raise ValueError('kv nonfinite')
        score=np.zeros(rows,np.float32)
        for col in range(d):score+=q[:,col]*k[j,col]
        score*=scale
        if not np.isfinite(score).all():raise ValueError('score nonfinite')
        nm=np.maximum(m,score);a=np.zeros(rows,np.float32);live=z>0
        a[live]=np.exp(m[live]-nm[live]);w=np.exp(score-nm)
        z=z*a+w;o=o*a[:,None]+w[:,None]*v[j];m=nm
    return [(m[i],z[i],o[i]) for i in range(rows)]

def full(q,k,v,mask):
    k=k[mask].astype(np.float64);v=v[mask].astype(np.float64);q=q.astype(np.float64)
    if not len(k) or not all(np.isfinite(x).all() for x in (q,k,v)):raise ValueError('invalid')
    scores=k@q/math.sqrt(len(q));weights=np.exp(scores-np.max(scores));return weights@v/weights.sum()

def main():
    rng=np.random.default_rng(20261225);rand=random.Random(20261225)
    metrics={'cases':0,'rows':0,'words':0,'joint_prefix_rows':0,'joint_exact':0,'max_abs':0.,'isolation':0,'invalid_rejected':0,'wrong_merge':0,'wrong_tail':0}
    for n in range(100):
        b=(1,2,8,16)[n%4];g=(1,2,4)[n%3];r=(1,2,4)[(n//3)%3];d=(1,8,32,64)[(n//9)%4];p=(0,1,7,17,33)[n%5]
        q=rng.normal(size=(b,g*r,d)).astype('f');pk=rng.normal(size=(g,p,d)).astype('f');pv=rng.normal(size=pk.shape).astype('f')
        tails=[]
        for a in range(b):
            t=rand.randrange(0,8) if p else rand.randrange(1,8)
            tk=rng.normal(size=(g,t,d)).astype('f');tv=rng.normal(size=tk.shape).astype('f');tails.append((tk,tv))
        pm=np.ones(p,bool)
        if n%11==0 and p>1:pm[1]=False
        joint={}
        for start in range(0,b,8):
            for h in range(g):
                ids=[(a,head) for a in range(start,min(start+8,b)) for head in range(h*r,(h+1)*r)]
                states=joint_prefix(np.stack([q[a,head] for a,head in ids]),pk[h],pv[h],pm)
                joint.update(zip(ids,states))
        # Logical mask is all valid positions; extra inactive tail storage deliberately excluded.
        for a in range(b):
          tk,tv=tails[a];t=tk.shape[1]
          for head in range(g*r):
            h=head//r;qr=q[a,head];pm=np.ones(p,bool);tm=np.ones(t,bool)
            # Extra masking tested in oracle only; CUDA candidate accepts length prefixes.
            if n%11==0 and p>1:pm[1]=False
            if n%13==0 and t>1:tm[-1]=False
            sa=part(qr,pk[h],pv[h],pm);sb=part(qr,tk[h],tv[h],tm)
            y=answer(merge(sa,sb));ref=full(qr,np.concatenate((pk[h],tk[h])),np.concatenate((pv[h],tv[h])),np.r_[pm,tm])
            jy=answer(merge(joint[a,head],sb));assert np.allclose(jy,y,atol=2e-5,rtol=2e-5)
            metrics['joint_prefix_rows']+=1;metrics['joint_exact']+=int(np.array_equal(jy,y))
            err=float(np.max(np.abs(y-ref)));metrics['max_abs']=max(metrics['max_abs'],err)
            assert np.allclose(y,ref,atol=2e-5,rtol=2e-5),(n,a,head,err)
            # Chunking changes accumulation order but not the mathematical distribution.
            cut=p//2;ys=answer(merge(merge(part(qr,pk[h,:cut],pv[h,:cut],pm[:cut]),part(qr,pk[h,cut:],pv[h,cut:],pm[cut:])),sb))
            assert np.allclose(ys,ref,atol=2e-5,rtol=2e-5)
            if sa[1] and sb[1]:metrics['wrong_merge']+=int(not np.allclose((answer(sa)+answer(sb))/2,ref,atol=2e-5,rtol=2e-5))
            if b>1:
                uk,uv=tails[(a+1)%b];wrong=merge(sa,part(qr,uk[h],uv[h],np.ones(uk.shape[1],bool)))
                if wrong[1]:metrics['wrong_tail']+=int(not np.allclose(answer(wrong),ref,atol=2e-5,rtol=2e-5))
                # Changing a different ray's tail leaves this row bit-identical.
                assert np.array_equal(y,answer(merge(sa,part(qr,tk[h],tv[h],tm))))
                metrics['isolation']+=1
            metrics['rows']+=1;metrics['words']+=d
        metrics['cases']+=1
    # Extreme logits, empty partitions, all masked, NaN, and inactive poison.
    q=np.array([100.],np.float32);k=np.array([[100.],[-100.]],np.float32);v=np.array([[1.],[9.]],np.float32)
    assert np.array_equal(answer(merge(part(q,k[:1],v[:1],[True]),part(q,k[1:],v[1:],[True]))),np.array([1.],np.float32))
    for bad in (lambda:answer(part(q,k,v,[False,False])),lambda:part(q,np.array([[np.nan]],np.float32),v[:1],[True]),lambda:part(np.array([np.inf],np.float32),k,v,[True,True])):
        try:bad();raise AssertionError('accepted invalid')
        except ValueError:metrics['invalid_rejected']+=1
    assert answer(part(q,np.array([[100.],[np.nan]],np.float32),v,[True,False]))[0]==1
    ident=['tenant-a','model@abc','tok@abc',[1,2],[0,1],'rope-v1','fp32','gqa-v1'];base=key(*ident)
    replacements=['tenant-b','model@def','tok@def',[1,3],[1,2],'rope-v2','fp16','other']
    for i,x in enumerate(replacements):other=ident.copy();other[i]=x;assert key(*other)!=base
    metrics['identity_negative_controls']=len(replacements)
    assert metrics['wrong_merge']>0 and metrics['wrong_tail']>0
    print(json.dumps(metrics,indent=2))

if __name__=='__main__':main()
