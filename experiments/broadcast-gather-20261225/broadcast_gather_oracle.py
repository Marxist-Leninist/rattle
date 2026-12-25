"""Independent NumPy reference scatter vs source-shaped deterministic gather.
No native Rattle/CUDA execution, no Torch parity claim. Synthetic finite inputs.
"""
import itertools,json,math,random,hashlib
import numpy as np

def valid(a,b,o,na,nb,no,op):
    return op in (0,1) and all(len(s)==4 for s in (a,b,o)) and all(1<=d<=32 for s in (a,b,o) for d in s) and all(z==max(x,y) and x in (1,z) and y in (1,z) for x,y,z in zip(a,b,o)) and (na,nb,no)==(math.prod(a),math.prod(b),math.prod(o))

def coords(n,s):
    c=[0]*4
    for k in range(3,-1,-1):n,c[k]=divmod(n,s[k])
    return c

def flat(c,s):return ((c[0]*s[1]+c[1])*s[2]+c[2])*s[3]+c[3]

def gather(other,dy,shape,other_shape,o,op,mutation=None):
    f=tuple(o[k] if shape[k]==1 else 1 for k in range(4));size=math.prod(shape)
    dst=np.zeros(size,np.float32);seen=[]
    assert math.prod(f)*size==math.prod(o)
    for j in range(size):
        c=coords(j,shape);indices=[];total=np.float32(0)
        for z in range(math.prod(f)):
            d=coords(z,f);x=[d[k] if shape[k]==1 else c[k] for k in range(4)];idx=flat(x,o)
            oc=[0 if other_shape[k]==1 else x[k] for k in range(4)]
            assert 0<=idx<math.prod(o) and flat([0 if shape[k]==1 else x[k] for k in range(4)],shape)==j
            indices.append((idx,flat(oc,other_shape)))
        assert all(a[0]<b[0] for a,b in zip(indices,indices[1:]));seen.extend(x[0] for x in indices)
        if mutation=='reverse':indices=indices[::-1]
        if mutation=='omit':indices=indices[1:]
        for idx,oi in indices:
            g=dy[idx]
            if op and mutation=='fma':total=np.float32(float(total)+float(g)*float(other[oi]))
            else:
                term=g if not op else np.float32(g*other[oi]);total=np.float32(total+term)
        dst[j]=total
    assert sorted(seen)==list(range(math.prod(o)))
    return dst

def scatter(a,b,dy,sa,sb,so,op):
    # No mixed-radix helper from candidate. Independent tuple enumeration and
    # NumPy multi-index view; serial flat output order exactly as original.
    aa=a.reshape(sa);bb=b.reshape(sb);g=dy.reshape(so);da=np.zeros(sa,np.float32);db=np.zeros(sb,np.float32)
    for c in np.ndindex(so):
        x=tuple(0 if d==1 else i for d,i in zip(sa,c));y=tuple(0 if d==1 else i for d,i in zip(sb,c))
        d=g[c];ga=d if op==0 else np.float32(d*bb[y]);gb=d if op==0 else np.float32(d*aa[x]);da[x]=np.float32(da[x]+ga);db[y]=np.float32(db[y]+gb)
    return da.ravel(),db.ravel()

def count_changes(a,b):return int(np.count_nonzero(a.view('uint32')!=b.view('uint32')))

def main():
    rng=np.random.default_rng(4181225);r=random.Random(4181225)
    cases=[((1,1,1,1),(4,4,4,4)),((2,1,4,1),(1,3,1,5)),((1,1,1,32),(1,1,1,1)),((1,1,1,1),(1,1,1,2)),((1,1,1,1),(1,1,1,1)),((1,1,32,1),(1,1,1,32))]
    for _ in range(154):
        out=[r.randint(1,5) for _ in range(r.randint(1,4))];a=[];b=[]
        for z in out:
            x,y=r.choice([(z,1),(1,z),(z,z)]);a.append(x);b.append(y)
        cases.append((tuple([1]*(4-len(a))+a),tuple([1]*(4-len(b))+b)))
    result=dict(shapes=0,operation_cases=0,gradient_words=0,terms=0,reverse_changes=0,omit_changes=0,fma_changes=0,malformed_rejected=0,layout_bound_controls=0);digest=hashlib.sha256()
    for n,(sa,sb) in enumerate(cases):
        so=tuple(max(x,y) for x,y in zip(sa,sb));na,nb,no=map(math.prod,(sa,sb,so));assert valid(sa,sb,so,na,nb,no,0)
        a=rng.normal(size=na).astype('f');b=rng.normal(size=nb).astype('f');dy=rng.normal(size=no).astype('f')
        if n%7==0:dy[::3]*=np.float32(2**20);dy[1::3]*=np.float32(2**-20)
        if n%11==0:dy[::3]=np.float32(-0.0)
        if n%13==0:dy[-1]=np.nextafter(np.float32(0),np.float32(1))
        if n==3:a[:]=1;b[:]=[1.,1.-2**-23];dy[:]=[-1.,1.+2**-23]
        for op in (0,1):
            ref=scatter(a,b,dy,sa,sb,so,op)
            for other,s,os,expected in ((b,sa,sb,ref[0]),(a,sb,sa,ref[1])):
                out=gather(other,dy,s,os,so,op);assert count_changes(out,expected)==0
                digest.update(out.tobytes());result['gradient_words']+=out.size;result['terms']+=no
                for mode,key in [('reverse','reverse_changes'),('omit','omit_changes'),('fma','fma_changes')]:result[key]+=count_changes(out,gather(other,dy,s,os,so,op,mode))
            result['operation_cases']+=1
        result['shapes']+=1
    for args in [((0,1,1,2),(1,1,1,2),(1,1,1,2),0,2,2,0),((1,1,1,33),(1,1,1,1),(1,1,1,33),33,1,33,0),((1,1,1,2),(1,1,1,3),(1,1,1,3),2,3,3,0),((1,1,1,1),(1,1,1,1),(1,1,1,2),1,1,2,0),((1,1,1,1),(1,1,1,1),(1,1,1,1),1,1,0,0),((1,1,1,1),(1,1,1,1),(1,1,1,1),1,1,1,2)]:
        assert not valid(*args);result['malformed_rejected']+=1
    # Independent boundary addressing, max1,048,576 output elements.
    for sa in itertools.product((1,32),repeat=4):
        so=(32,)*4;f=tuple(32 if x==1 else 1 for x in sa);n=math.prod(sa);m=math.prod(f);assert n*m==32**4
        for j,z in itertools.product({0,n-1},{0,m-1}):
            c=coords(j,sa);d=coords(z,f);x=tuple(d[k] if sa[k]==1 else c[k] for k in range(4));ix=flat(x,so)
            assert ix==np.ravel_multi_index(x,so) and 0<=ix<32**4;result['layout_bound_controls']+=1
    assert min(result[k] for k in ('reverse_changes','omit_changes','fma_changes'))>0
    result['output_sha256']=digest.hexdigest();print(json.dumps(result,indent=2))

if __name__=='__main__':main()
