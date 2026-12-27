#!/usr/bin/env python3
"""Independent source-level GEMM address, coverage and iteration proof.
Requires z3-solver. The deliberately small parser rejects other PTX dialects.
"""
import argparse, hashlib, json
from pathlib import Path
import z3 as z
HASH = {128:'d885dd3e9073f7ad80d707abcc2c9629e42ccad57fe5490f84c8e9b3164fa39a',
        256:'4da0d7d95ec23b6fe59b180209cb5bef6e5e75b58db250e4fc6c9e717c62ad09'}
B,M,K,N,T,I,J,R,C,P,X,Y,TA,TB=z.Ints('batch m k n t i q row col bi cta tid ta tb')
AP,BP,CP=z.Ints('p_a p_b p_c')
D=z.And(B>=1,B<=8,M>=1,M<=128,N>=1,N<=128,K>=1,K<=128,TA>=0,TA<=1,TB>=0,TB<=1)
V=z.And(D,P>=0,P<B,R>=0,R<M,C>=0,C<N,T>=0,T<K)
U32=2**32
U64=2**64
class Counterexample(Exception): pass

def require(ok,err):
    if not ok: raise ValueError(err)

def test(records, name, assumptions, conclusion):
    s=z.Solver()
    s.set(timeout=4000, random_seed=17)
    s.add(assumptions,z.Not(conclusion))
    status=s.check()
    if status==z.sat: raise Counterexample(name+' '+str(s.model()))
    require(status==z.unsat,name+' inconclusive '+s.reason_unknown())
    records.append(name)

def check(source,bs):
    # Bind register names to symbolic values. Integer operations are lifted
    # to mathematical integers subject to explicit intermediate range checks.
    regs={'%tid.x':Y,'%ctaid.x':X}
    params=dict(zip(['p_batch','p_m','p_k','p_n','p_ta','p_tb','p_a','p_b','p_c'],
                    [B,M,K,N,TA,TB,AP,BP,CP]))
    def val(s): return int(s) if s.isdigit() else regs[s]
    def operands(rest): return [val(x) for x in rest]
    def un(s): return s[1:-1]
    def addr(op):
        require(op.startswith('[') and op.endswith(']'),'invalid address')
        return val(un(op))
    # Fixed, digest-bound declarations. Only the code after .reg is executed.
    require(f'.reqntid {bs}, 1, 1' in source and f'.entry rattle_bgemm_b{bs}(' in source,'block')
    code=source.split('.reg .pred %bad,%pa,%pb,%end;')[1].strip()
    require(code.endswith('EXIT: ret;\n}'),'exit')
    code=code.split('EXIT: ret;')[0].strip()
    tests=[]; guards=[]; uses={}; writes=[]
    guard, grid, loop_start, loop_end, store = range(5)
    stage=guard
    operations=[]
    for raw in code.rstrip(';').split(';'):
        if raw.strip().startswith('LOOP:'):
            require(stage==loop_start and regs['%t']==0 and regs['%acc']=='zero','loop prologue')
            regs['%t']=T
            regs['%acc']='prev'
            raw=raw.strip()[5:]
            stage=loop_end
        op,tail=raw.strip().split(maxsplit=1)
        parts=tail.split(',')
        dst=parts[0]
        args=parts[1:]
        if op.startswith('ld.param.'):
            require(args[0].startswith('[p_') and args[0].endswith(']'),'parameter reference')
            regs[dst]=params[un(args[0])]
            continue
        if op=='@%bad':
            require(tail=='bra EXIT' and stage in (guard,grid),'unexpected guard')
            if stage==guard: guards.append(regs['%bad'])
            else:
                test(tests,'output guard',D,regs['%bad']==(I>=B*M*N))
                stage=loop_start
            continue
        if op=='@%end':
            require(stage==loop_end and tail=='bra LOOP','unexpected loop')
            test(tests,'loop advance and exit',V,z.And(regs['%t']==T+1,regs['%end']==(T+1<K)))
            stage=store
            continue
        if op.startswith('setp.'):
            left,right=operands(args)
            regs[dst]={'lt':left<right,'gt':left>right,'ge':left>=right,'ne':left!=right}[op.split('.')[1]]
            continue
        if op=='mov.f32':
            require(dst=='%acc' and args==['0f00000000'],'initial value')
            regs[dst]='zero'
            continue
        if op=='ld.global.f32':
            require(stage==loop_end and dst in ('%av','%bv') and dst not in uses,'read')
            uses[dst]=addr(args[0])
            regs[dst]=dst
            continue
        if op=='fma.rn.f32':
            require(stage==loop_end and dst=='%acc' and operands(args)==['%av','%bv','prev'],'fma operands')
            regs[dst]='updated'
            continue
        if op=='st.global.f32':
            require(stage==store and operands(args)==['updated'],'store')
            writes.append(addr(dst))
            continue
        a=operands(args)
        if op=='mov.u32': expr=a[0]
        elif op=='mul.lo.u32' or op=='mul.wide.u32': expr=a[0]*a[1]
        elif op=='mad.lo.u32': expr=a[0]*a[1]+a[2]
        elif op=='add.u32' or op=='add.u64': expr=a[0]+a[1]
        elif op=='selp.u32': expr=z.If(a[2],a[0],a[1])
        elif op in ('div.u32','rem.u32'):
            # The exact quotient identities are discharged below with a
            # generic Euclidean decomposition lemma for positive divisors.
            numerator,divisor,output={'%col':(I,N,C),'%q':(I,N,J),'%row':(J,M,R),'%bi':(J,M,P)}[dst]
            require(a[0].eq(numerator) and a[1].eq(divisor) and (op=='rem.u32')==(dst in ('%col','%row')),'div/mod operands')
            expr=output
        else: raise ValueError('unsupported operation '+op)
        if dst=='%i':
            test(tests,'linear thread ID',z.And(X>=0,Y>=0,Y<bs),expr==X*bs+Y)
            expr=I
            stage=grid
        regs[dst]=expr
        if op not in ('add.u64','mov.u32') and dst!='%i':
            operations.append(expr)
    require(stage==store and len(writes)==1 and len(uses)==2,'incomplete execution')
    raw32=z.And(*[z.And(v>=0,v<U32) for v in [B,M,K,N,TA,TB]])
    test(tests,'unsigned parameter guards',raw32,z.Not(z.Or(guards))==D)
    # Each positive divisor has a unique Euclidean quotient and remainder.
    # Consequently thread IDs and (batch,row,column) are in bijection.
    W,H,F,Q,L=z.Ints('width height flat quotient remainder')
    test(tests,'Euclidean quotient in bounds',z.And(W>=1,H>=1,F>=0,F<H*W,Q>=0,L>=0,L<W,F==Q*W+L), Q<H)
    test(tests,'Euclidean recomposition',z.And(W>=1,H>=1,Q>=0,Q<H,L>=0,L<W),z.And(Q*W+L>=0,Q*W+L<H*W))
    test(tests,'unique Euclidean decomposition',z.And(W>=1,Q>=0,L>=0,L<W,P>=0,T>=0,T<W,Q*W+L==P*W+T),z.And(Q==P,L==T))
    # Distinguish flattened source term identities for both gradients.
    # (M,K,N) are logical input rows, reduction, columns in the forward call.
    def idx(b,i,j,h,w): return (b*h+i)*w+j
    def specialise(expression, m,k,n,ta,tb):
        return z.substitute(expression,(M,m),(K,k),(N,n),(TA,z.IntVal(ta)),(TB,z.IntVal(tb)))
    for name, m,k,n,ta,tb,left,right,dst in [
        ('C',M,K,N,0,0,idx(P,R,T,M,K),idx(P,T,C,K,N),idx(P,R,C,M,N)),
        ('dA',M,N,K,0,1,idx(P,R,T,M,N),idx(P,C,T,K,N),idx(P,R,C,M,K)),
        ('dB',K,M,N,1,0,idx(P,T,R,M,K),idx(P,T,C,M,N),idx(P,R,C,K,N))]:
        test(tests,name+' operand identity',z.And(D,P>=0,P<B,R>=0,R<m,C>=0,C<n,T>=0,T<k,I==dst),
             z.And(specialise(uses['%av'],m,k,n,ta,tb)==AP+4*left,
                   specialise(uses['%bv'],m,k,n,ta,tb)==BP+4*right,writes[0]==CP+4*dst))
    size=B*M*N
    test(tests,'products fit uint32',D,z.And(size>=1,size<=131072,B*M*K<=131072,B*K*N<=131072))
    test(tests,'one thread per output',z.And(F>=1,F<=131072,I>=0,I<F),
         z.And(I/bs<(F+bs-1)/bs,I==bs*(I/bs)+I%bs,I%bs>=0,I%bs<bs))
    test(tests,'no thread overflow',z.And(F>=1,F<=131072,X>=0,X<(F+bs-1)/bs,Y>=0,Y<bs),
         z.And(X*bs+Y<U32,(X*bs+Y)/bs==X,(X*bs+Y)%bs==Y))
    test(tests,'intermediate offsets fit',z.And(V,I>=0,I<131072,J>=0,J<131072),z.And(*[z.And(x>=0,x<U32) for x in operations]))
    test(tests,'output byte index',z.And(I>=0,I<131072),z.And(writes[0]==CP+4*I,4*I<U32))
    test(tests,'output address range',z.And(D,CP>=0,CP+4*B*M*N<=U64,I>=0,I<B*M*N),
         z.And(writes[0]>=CP,writes[0]+4<=CP+4*B*M*N))
    for tag,base,ptr,flag,ordinary,transposed,length in [
        ('A',AP,uses['%av'],TA,(P*M+R)*K+T,(P*K+T)*M+R,B*M*K),
        ('B',BP,uses['%bv'],TB,(P*K+T)*N+C,(P*N+C)*K+T,B*K*N)]:
        for tmode,flat in enumerate((ordinary,transposed)):
            v=z.And(V,flag==tmode)
            test(tests,tag+str(tmode)+' index',v,ptr==base+4*flat)
            test(tests,tag+str(tmode)+' range',z.And(v,base>=0,base+4*length<=U64),
                 z.And(ptr>=base,ptr+4<=base+4*length))
    return tests

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    args=parser.parse_args()
    results=[]
    for bs,expected in HASH.items():
        data=(args.folder/f'gemm{bs}.ptx').read_bytes()
        require(hashlib.sha256(data).hexdigest()==expected,'source identity changed')
        src=data.decode('ascii')
        proofs=check(src,bs)
        faults=[]
        for old,new in [(f'%cta,{bs},%ltid',f'%cta,{bs//2},%ltid'),
                        ('%bad,%batch,8','%bad,%batch,9'),
                        ('%bad,%i,%total','%bad,%i,%m'),
                        ('%a1,%t,%m,%row','%a1,%t,%k,%row'),
                        ('%b1,%col,%k,%t','%b1,%col,%n,%t'),
                        ('%t,%t,1','%t,%t,2'),
                        ('%cb,%i,4','%cb,%i,8')]:
            require(src.count(old)==1,'mutant target')
            try: check(src.replace(old,new),bs)
            except Counterexample as e:
                faults.append(dict(change=[old,new],witness=str(e)))
            else: raise RuntimeError('missed mutant')
        results.append(dict(threads=bs,sha256=expected,unsat=proofs,sat_mutants=faults))
    print(json.dumps(dict(z3=z.get_version_string(),checker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),results=results,passed=True),indent=2))

if __name__=='__main__': main()
