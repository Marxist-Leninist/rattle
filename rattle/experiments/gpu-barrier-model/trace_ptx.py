"""Finite symbolic trace of this PTX subset; not an NVIDIA implementation model."""
import collections, pathlib, re, sys
s=pathlib.Path(sys.argv[1]).read_text()
assert '.reqntid 128, 1, 1' in s and 'storage[16]' in s
code=[]; labels={}
for line in s.splitlines():
 line=line.strip()
 if not line or line[0] in '.{}': continue
 if line.endswith(':'):
  labels[line[:-1]]=len(code); continue
 assert line.endswith(';'), line
 code.append(line[:-1])
mem={}; result=[]
def run(lane,state,released=False):
 r,pc=state
 def val(x):
  if x=='%tid.x': return lane
  if x.startswith('%'): return r[x]
  if x=='storage': return 0
  return int(x)
 for _ in range(100):
  line=code[pc]; pc+=1
  if line.startswith('@!'):
   pred,line=line[2:].split(' ',1)
   if r[pred]: continue
  op,_,args=line.partition(' ')
  a=args.split(',')
  d=a[0]
  if op=='bra': pc=labels[d]
  elif op=='bar.sync':
   assert not released and d=='0'
   return 'barrier', (r,pc)
  elif op=='ret': return 'ret', (r,pc)
  elif op in ('mov.u32','mov.u64','cvt.u64.u32'): r[d]=val(a[1])
  elif op=='and.b32': r[d]=val(a[1])&val(a[2])
  elif op=='shr.u32': r[d]=val(a[1])>>val(a[2])
  elif op=='mul.wide.u32': r[d]=val(a[1])*val(a[2])
  elif op=='setp.eq.u32': r[d]=val(a[1])==val(a[2])
  elif op=='ld.param.u64': r[d]={'[inp]':4096,'[out]':8192}[a[1]]
  elif op=='add.u64': r[d]=val(a[1])+val(a[2])
  elif op=='ld.global.u32':
   addr=val(a[1][1:-1])-4096
   assert addr in (0,4,8,12)
   r[d]=collections.Counter({addr//4:1})
  elif op=='st.shared.u32':
   addr=val(d[1:-1]); assert addr not in mem
   mem[addr]=val(a[1])
  elif op=='ld.shared.u32':
   assert released, 'shared read before barrier release'
   match=re.fullmatch(r'\[storage\+(\d+)\]',a[1]); assert match
   r[d]=mem[int(match[1])]
  elif op=='st.global.u64':
   result.append((lane,val(d[1:-1]),val(a[1])))
  else: raise AssertionError(op)
 raise AssertionError('trace exceeds step budget')
states=[run(lane,({},0)) for lane in range(128)]
assert all(kind=='barrier' for kind,_ in states),'not all lanes reached a barrier'
assert len({state[1] for _,state in states})==1,'barriers are divergent'
assert sorted(mem)==[0,4,8,12] and not result
assert all(run(lane,state,True)[0]=='ret' for lane,(_,state) in enumerate(states))
assert result==[(0,8192,collections.Counter({0:1,1:1,2:1,3:1}))], result
print('128 modelled lane traces; 4 pre-barrier stores; one output equals a+b+c+d')
