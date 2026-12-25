"""Fail-closed restricted C AST extraction for exact pinned functions. No general C parser claim."""
import re,json,hashlib,pathlib,sys,random,itertools
P=pathlib.Path;U=2**64
TOKEN=re.compile(r"\s+|/\*.*?\*/|//[^\n]*|0[xX][0-9a-fA-F]+|[0-9]+|[A-Za-z_][A-Za-z_0-9]*|->|&&|\|\||>=|<=|==|!=|<<|[(){};,*+=&><-]",re.S)
def lex(s):
 out=[];p=0
 while p<len(s):
  m=TOKEN.match(s,p);assert m is not None,('unrecognized token',p)
  t=m.group();p=m.end()
  if not(t.isspace() or t.startswith(('/*','//'))):out.append(t)
 return out
class Parse:
 def __init__(self,s):self.ts=lex(s);self.p=0
 def peek(self):return self.ts[self.p] if self.p<len(self.ts) else None
 def take(self,t=None):
  x=self.peek();assert x is not None and (t is None or x==t),(self.p,x,t);self.p+=1;return x
 def words(self,*ts):
  for t in ts:self.take(t)
 def ident(self):
  t=self.take();assert re.fullmatch('[A-Za-z_][A-Za-z_0-9]*',t);return t
 def primary(self):
  t=self.peek()
  if t=='(':
   self.take();e=self.expr();self.take(')');return e
  if t and t[0].isdigit():return ['const',int(self.take(),0)]
  name=self.ident()
  if self.peek()=='->':self.take();return ['field',name,self.ident()]
  if name in ['true','false']:return ['bool',name=='true']
  return ['var',name]
 def expr(self,minimum=0):
  # C subset precedence, no unsupported operators are accepted.
  prec={'||':1,'&&':2,'&':3,'==':4,'!=':4,'>':5,'>=':5,'<':5,'<=':5,'<<':6,'+':7,'-':7}
  a=self.primary()
  while self.peek() in prec and prec[self.peek()]>=minimum:
   op=self.take();a=['bin',op,a,self.expr(prec[op]+1)]
  return a
 def done(self):assert self.peek() is None,('trailing tokens',self.peek())
def vrm(s):
 p=Parse(s);p.words('static','bool','vrm_overlaps','(','struct','vma_remap_struct','*','vrm',')','{')
 out=[]
 while p.peek()!='}':
  t=p.take()
  if t=='unsigned':
   p.take('long');v=p.ident();p.take('=');e=p.expr();p.take(';');out.append(['let_u64',v,e])
  elif t=='if':
   p.take('(');cond=p.expr();p.words(')','return');a=p.expr();p.take(';');out.append(['if_return',cond,a])
  elif t=='return':
   a=p.expr();p.take(';');out.append(['return',a])
  else:raise AssertionError(('unsupported statement',t))
 p.take('}');p.done();return out
def ex(s,kind):
 p=Parse(s);p.words('SYSCALL_DEFINE1','(',kind,',','int',',','error_code',')','{')
 out=[];fn=p.ident();p.take('(');arg=p.expr();p.words(')',';');out.append(['call',fn,arg])
 if p.peek()=='return':p.take();a=p.expr();p.take(';');out.append(['return',a])
 p.take('}');p.done();return out
F=lambda a:['field','vrm',a]
V=lambda a:['var',a]
B=lambda op,a,b:['bin',op,a,b]
I=lambda x:['const',x]
expected=[
 ['let_u64','start_old',F('addr')],['let_u64','start_new',F('new_addr')],
 ['let_u64','end_old',B('+',F('addr'),F('old_len'))],['let_u64','end_new',B('+',F('new_addr'),F('new_len'))],
 ['if_return',B('&&',B('>',V('end_old'),V('start_new')),B('>',V('end_new'),V('start_old'))),['bool',True]],
 ['return',['bool',False]]
]
arg=B('<<',B('&',V('error_code'),I(255)),I(8))
ex_expected={'exit':[['call','do_exit',arg]],'exit_group':[['call','do_group_exit',arg],['return',I(0)]]}
def ev(e,env):
 k=e[0]
 if k=='const' or k=='bool':return e[1]
 if k=='var':return env[e[1]]
 if k=='field':assert e[1]=='vrm';return env['vrm'][e[2]]
 assert k=='bin';op=e[1];a=ev(e[2],env);b=ev(e[3],env)
 if op=='+':return (a+b)%U
 if op=='>':return a>b
 if op=='&&':return a and b # operands here side-effect-free
 if op=='&':return a&b
 if op=='<<':
  assert 0<=a<=255 and b==8
  return a<<b
 raise AssertionError(('unsupported semantic op',op))
def vrm_eval(ast,a,an,b,bn):
 env={'vrm':dict(addr=a,old_len=an,new_addr=b,new_len=bn)}
 for s in ast:
  if s[0]=='let_u64':env[s[1]]=ev(s[2],env)
  elif s[0]=='if_return':
   if ev(s[1],env):return bool(ev(s[2],env))
  elif s[0]=='return':return bool(ev(s[1],env))
  else:raise AssertionError
 raise AssertionError('missing return')
def span(b,a,z):return b''.join(b.splitlines(keepends=True)[a-1:z]).decode()
def main():
 root=P(sys.argv[1]);manifest=json.load(open('SOURCE-BINDINGS.json'));data={}
 for file in ['mm/mremap.c','kernel/exit.c']:
  b=(root/file).read_bytes();assert hashlib.sha256(b).hexdigest()==manifest['files'][file]['file_sha256'];data[file]=b
 # Bind the exact four field declarations and unused flags prefix, not whole struct layout.
 fields=lex(span(data['mm/mremap.c'],50,56))
 assert fields==lex('struct vma_remap_struct { unsigned long addr; unsigned long old_len; unsigned long new_len; const unsigned long flags; unsigned long new_addr;')
 body=span(data['mm/mremap.c'],904,925);exits={'exit':span(data['kernel/exit.c'],1091,1094),'exit_group':span(data['kernel/exit.c'],1135,1140)}
 ast=vrm(body);assert ast==expected
 for k,s in exits.items():assert ex(s,k)==ex_expected[k]
 mutants=[
 ('overlap_touch',vrm,body,'end_old > start_new','end_old >= start_new',ast),
 ('overlap_add',vrm,body,'vrm->addr + vrm->old_len','vrm->addr - vrm->old_len',ast),
 ('overlap_or',vrm,body,'&&','||',ast),
 ('overlap_false',vrm,body,'return false','return true',ast),
 ('extra_statement',vrm,body,'return false;','end_old = 0; return false;',ast),
 ('exit_mask',lambda s:ex(s,'exit'),exits['exit'],'0xff','0x7f',ex_expected['exit']),
 ('exit_shift',lambda s:ex(s,'exit'),exits['exit'],'<<8','<<7',ex_expected['exit']),
 ('exit_group_call',lambda s:ex(s,'exit_group'),exits['exit_group'],'do_group_exit','do_exit',ex_expected['exit_group'])
 ]
 rejected=[]
 for n,parse,s,a,b,ref in mutants:
  assert s.count(a)==1
  try: mutated=parse(s.replace(a,b));assert mutated==ref
  except AssertionError:rejected.append(n);continue
  raise AssertionError('mutant accepted '+n)
 rnd=random.Random(20261225)
 ed=[0,1,2,4096,2**48-1,2**63,U-2,U-1]
 samples=list(itertools.product(ed,repeat=4))+[tuple(rnd.getrandbits(64) for _ in range(4)) for _ in range(4096)]
 bounded=0;wrapped=0
 for a,an,b,bn in samples:
  expected_cmp=(a+an)%U>b and (b+bn)%U>a
  assert vrm_eval(ast,a,an,b,bn)==expected_cmp
  if a+an<U and b+bn<U:
   assert expected_cmp==(a+an>b and b+bn>a);bounded+=1
  else:wrapped+=1
 raw_inputs=[0,1,127,255,256,511,2**31-1,2**31,2**32-1]+[rnd.getrandbits(32) for _ in range(4096)]
 for raw in raw_inputs:
  signed=raw if raw<2**31 else raw-2**32
  for exast in ex_expected.values():assert ev(exast[0][2],{'error_code':signed})==(raw%256)*256
 # Concrete witness: unsigned wrap semantics is not mathematical endpoint arithmetic.
 witness=[U-2,3,U-1,1];assert not vrm_eval(ast,*witness) and (witness[0]+witness[1]>witness[2] and witness[2]+witness[3]>witness[0])
 result={'scope':'exact token span parser + frozen AST gate + independent finite C-subset interpreter, not complete C frontend or formal Rattle theorem yet','asts':{'vrm_overlaps':ast,**ex_expected},'typed_fields_verified':4,'source_mutants_rejected':rejected,'overlap_inputs':len(samples),'no_wrap_inputs':bounded,'wrap_inputs':wrapped,'exit_inputs_each':len(raw_inputs),'wrap_witness':witness}
 print(json.dumps(result,sort_keys=True))
if __name__=='__main__':main()
