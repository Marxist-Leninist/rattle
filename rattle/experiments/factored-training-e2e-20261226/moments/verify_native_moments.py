#!/usr/bin/env python3
"""Independent bounded scalar-FFI oracle with separate host admission checks.
The optional guarded-total mode tests inspected ffi_* wrappers on invalid uint64
domain inputs. These execution checks do not constitute a proof of the host ABI.
"""
import argparse, ctypes, hashlib, itertools, json, random, time
from collections import Counter
from fractions import Fraction
from pathlib import Path

ARITY = {'append_count':1, 'append_sum':2, 'append_square_sum':2,
 'append_product_sum':3, 'merge_count':2, 'merge_sum':2, 'merge_square_sum':2,
 'scatter_nonnegative':3, 'scatter_numerator':3, 'population_denominator':1,
 'sample_denominator':1, 'covariance_magnitude':4, 'covariance_sign':4, 'gram_psd_gate':3}

def admitted(name, a):
    if len(a)!=ARITY[name] or any(type(v) is not int or not 0<=v<2**64 for v in a): return False
    if name=='append_count': return a[0]<=63
    if name=='append_sum': return a[0]<=32256 and a[1]<=512
    if name=='append_square_sum': return a[0]<=16515072 and a[1]<=512
    if name=='append_product_sum': return a[0]<=16515072 and a[1]<=512 and a[2]<=512
    if name.startswith('merge_'): return sum(a)<={'merge_count':64,'merge_sum':32768,'merge_square_sum':16777216}[name]
    if name in ('scatter_nonnegative','scatter_numerator'):
        n,s,q=a
        return n<=64 and s<=32768 and q<=16777216 and (name!='scatter_numerator' or s*s<=n*q)
    if name=='population_denominator': return 1<=a[0]<=64
    if name=='sample_denominator': return 2<=a[0]<=64
    if name in ('covariance_magnitude','covariance_sign'):
        n,sx,sy,p=a
        return n<=64 and sx<=32768 and sy<=32768 and p<=16777216
    if name=='gram_psd_gate': return all(v<=2**30 for v in a)
    raise KeyError(name)

def scalar_reference(name,a):
    if name=='append_count': return a[0]+1
    if name in ('append_sum','merge_count','merge_sum','merge_square_sum'): return sum(a)
    if name=='append_square_sum': return a[0]+a[1]**2
    if name=='append_product_sum': return a[0]+a[1]*a[2]
    if name=='scatter_nonnegative': return int(a[1]**2<=a[0]*a[2])
    if name=='scatter_numerator': return a[0]*a[2]-a[1]**2
    if name=='population_denominator': return a[0]**2
    if name=='sample_denominator': return a[0]*(a[0]-1)
    if name in ('covariance_magnitude','covariance_sign'):
        c=a[0]*a[3]-a[1]*a[2]
        return abs(c) if name=='covariance_magnitude' else (0 if c==0 else 1 if c>0 else 2)
    if name=='gram_psd_gate': return int(a[2]**2<=a[0]*a[1])
    raise KeyError(name)

class Native:
    def __init__(self,path,symbols):
        self.library=ctypes.CDLL(str(path.resolve())); self.functions={}; self.counts=Counter()
        for name,arity in ARITY.items():
            fn=getattr(self.library,symbols[name]); fn.argtypes=[ctypes.c_uint64]*arity; fn.restype=ctypes.c_uint64
            self.functions[name]=fn
    def call(self,name,*args):
        if not admitted(name,args): raise ValueError('Outside source contract: '+name)
        got=int(self.functions[name](*args)); self.counts[name]+=1
        expected=scalar_reference(name,args)
        if got!=expected: raise AssertionError((name,args,expected,got))
        return got

    def check_total_ffi_rejection(self):
        counts=Counter()
        basis=(0,1,64,65,512,513,32768,16777216,2**30,2**64-1)
        for name,arity in ARITY.items():
            for args in itertools.product(basis,repeat=arity):
                if admitted(name,args): continue
                got=int(self.functions[name](*args)); counts[name]+=1
                if got!=2**64-1: raise AssertionError(('invalid-ffi-domain',name,args,got))
        return dict(counts)

def cases():
    for n in range(4):
        vectors=tuple(itertools.product((-256,-1,0,1,256),repeat=n))
        yield from itertools.product(vectors,repeat=2)
    rng=random.Random(20261226)
    for n in range(1,65):
        for _ in range(24):
            yield tuple(rng.randint(-256,256) for _ in range(n)),tuple(rng.randint(-256,256) for _ in range(n))
    for n in (1,2,32,64):
        for x in ((0,)*n,tuple(256 if i%2 else -256 for i in range(n))):
            for y in ((0,)*n,tuple(-v for v in x)): yield x,y

def pairwise(x,y):
    return sum((x[i]-x[j])*(y[i]-y[j]) for i in range(len(x)) for j in range(i))

def raw_moments(x,y):
    xx,yy=[v+256 for v in x],[v+256 for v in y]
    return len(x),sum(xx),sum(yy),sum(v*v for v in xx),sum(v*v for v in yy),sum(a*b for a,b in zip(xx,yy))

def sweep(api):
    checks=Counter(); data_digest=hashlib.sha256()
    for x,y in cases():
        data_digest.update(json.dumps([x,y],separators=(',',':')).encode()+b'\n')
        n=sx=sy=qx=qy=prod=0; prefixes=[(n,sx,sy,qx,qy,prod)]
        for a,b in zip(x,y):
            a,b=a+256,b+256
            n=api.call('append_count',n)
            sx=api.call('append_sum',sx,a); sy=api.call('append_sum',sy,b)
            qx=api.call('append_square_sum',qx,a); qy=api.call('append_square_sum',qy,b)
            prod=api.call('append_product_sum',prod,a,b)
            prefixes.append((n,sx,sy,qx,qy,prod))
        full=n,sx,sy,qx,qy,prod
        assert full==raw_moments(x,y)
        assert api.call('scatter_nonnegative',n,sx,qx)==1
        assert api.call('scatter_nonnegative',n,sy,qy)==1
        dx=api.call('scatter_numerator',n,sx,qx); dy=api.call('scatter_numerator',n,sy,qy)
        cm=api.call('covariance_magnitude',n,sx,sy,prod); cs=api.call('covariance_sign',n,sx,sy,prod)
        c=cm if cs==1 else -cm if cs==2 else 0
        assert (dx,dy,c)==(pairwise(x,x),pairwise(y,y),pairwise(x,y))
        checks['independent_pairwise_identities']+=3
        assert api.call('gram_psd_gate',dx,dy,cm)==1
        assert api.call('gram_psd_gate',dx,dy,dx+dy+1)==0
        checks['valid_gram']+=1; checks['impossible_gram_rejected']+=1
        if n:
            den=api.call('population_denominator',n)
            mx,my=Fraction(sum(x),n),Fraction(sum(y),n)
            vx=sum((v-mx)**2 for v in x)/n
            cov=sum((a-mx)*(b-my) for a,b in zip(x,y))/n
            assert Fraction(dx,den)==vx and Fraction(c,den)==cov
            checks['fraction_population_identities']+=2
            if n>=2:
                sd=api.call('sample_denominator',n)
                assert Fraction(dx,sd)==sum((v-mx)**2 for v in x)/(n-1)
                checks['fraction_sample_identities']+=1
        for split in sorted({0,n,n//2}):
            left,right=prefixes[split],raw_moments(x[split:],y[split:])
            merged=(api.call('merge_count',left[0],right[0]),
                    api.call('merge_sum',left[1],right[1]),api.call('merge_sum',left[2],right[2]),
                    api.call('merge_square_sum',left[3],right[3]),
                    api.call('merge_square_sum',left[4],right[4]),
                    api.call('merge_square_sum',left[5],right[5]))
            assert merged==full; checks['native_merge_tuples']+=1
        checks['vector_pairs']+=1

    for n in (0,1,62,63): api.call('append_count',n)
    for s,x in itertools.product((0,1,32255,32256),(0,1,511,512)): api.call('append_sum',s,x)
    for q,x in itertools.product((0,1,16515071,16515072),(0,1,511,512)): api.call('append_square_sum',q,x)
    for a in itertools.product((0,1,16515071,16515072),(0,1,511,512),(0,1,511,512)): api.call('append_product_sum',*a)
    for name,bound in (('merge_count',64),('merge_sum',32768),('merge_square_sum',16777216)):
        for first in (0,1,bound-1,bound):
            for second in (0,bound-first): api.call(name,first,second)
    checks['scalar_append_merge_boundary_calls']=124
    for n,s,q in itertools.product((0,1,2,32,63,64),(0,1,32767,32768),(0,1,16777215,16777216)):
        ok=api.call('scatter_nonnegative',n,s,q)
        if ok: api.call('scatter_numerator',n,s,q)
        checks['aggregate_boundary_scatter']+=1
    for a in itertools.product((0,1,2,32,63,64),(0,1,32767,32768),(0,1,32767,32768),(0,1,16777215,16777216)):
        api.call('covariance_magnitude',*a); api.call('covariance_sign',*a)
        checks['aggregate_boundary_covariance']+=1
    for a in itertools.product((0,1,2,2**15,2**30-1,2**30),repeat=3):
        api.call('gram_psd_gate',*a); checks['aggregate_boundary_gram']+=1

    before=sum(api.counts.values())
    for name,arity in ARITY.items():
        for bad in (-1,2**64,True):
            try: api.call(name,bad,*((0,)*(arity-1)))
            except ValueError: checks['host_invalid_calls_rejected']+=1
            else: raise AssertionError('Host guard accepted invalid input')
    assert before==sum(api.counts.values())
    assert api.call('scatter_nonnegative',2,1,2)==1
    assert not any(sum(v)==1 and sum(t*t for t in v)==2 for v in itertools.product(range(3),repeat=2))
    checks['nonrealizability_witness']=1
    assert api.call('append_sum',5,3)!=scalar_reference('append_square_sum',(5,3))
    assert api.call('covariance_magnitude',3,6,14,9)!=scalar_reference('covariance_magnitude',(3,6,9,14))
    checks['incorrect_binding_witnesses']=2
    return dict(checks),data_digest.hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--library',type=Path,required=True); p.add_argument('--expected-sha256',required=True)
    p.add_argument('--symbols',type=Path,required=True); p.add_argument('--receipt',type=Path,required=True)
    p.add_argument('--guarded-total-ffi',action='store_true',help='Check the qualified ffi_* total wrappers on invalid uint64 inputs')
    a=p.parse_args(); sha=hashlib.sha256(a.library.read_bytes()).hexdigest()
    if sha!=a.expected_sha256: raise SystemExit('Qualified library hash mismatch')
    symbols=json.loads(a.symbols.read_text())
    if set(symbols)!=set(ARITY): raise SystemExit('Expected exactly fourteen scalar symbol mappings')
    if a.guarded_total_ffi and any(symbols[k]!='ffi_'+k for k in ARITY):
        raise SystemExit('Native rejection tests require the inspected ffi_* wrapper ABI')
    started=time.monotonic(); api=Native(a.library,symbols); checks,case_sha=sweep(api)
    rejected=api.check_total_ffi_rejection() if a.guarded_total_ffi else {}
    assert hashlib.sha256(a.library.read_bytes()).hexdigest()==sha
    result={'schema':'rattle.finite-moments.independent-ffi.v1','status':'pass',
      'library_sha256':sha,'symbols':symbols,'cases_sha256':case_sha,
      'harness_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
      'native_calls':sum(api.counts.values())+sum(rejected.values()),
      'valid_native_calls_by_function':dict(api.counts),'native_invalid_calls_by_function':rejected,'checks':checks,
      'elapsed_seconds_including_python_oracle':time.monotonic()-started,'performance_benchmark':False,
      'native_invalid_argument_rejection_tested':bool(a.guarded_total_ffi),
      'scope':'Bounded scalar FFI and constructed-vector composition. Host admission is separate. No general real-vector, FFI, compiler or kernel proof.'}
    with a.receipt.open('x') as f: json.dump(result,f,indent=2,sort_keys=True); f.write('\n')
    print(json.dumps(result,sort_keys=True))

if __name__=='__main__': main()
