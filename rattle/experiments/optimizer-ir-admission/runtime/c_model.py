"""Parse a deliberately restricted C99 FP32 pointwise loop with pycparser.
Reject other loops, alias-unknown pointers, calls other than sqrtf,
array indices other than i, unsupported statements and operators.
No C execution, no claim to modelling arbitrary C or compiler flags."""
import json,re
from pathlib import Path
from pycparser import c_parser,c_ast as A
arr=['p','g','m','v'];scalar=['lr','decay','b1','b2','c1','c2','eps']
op={'+':'add','-':'sub','*':'mul','/':'div'}
source=Path('c-reference.c').read_text()
def lower(src):
 directives=re.findall(r'^\s*#.*$',src,flags=re.M)
 if [d.strip() for d in directives]!=['#include <stdint.h>','#include <math.h>']:raise ValueError('preprocessor')
 text='typedef unsigned long long uint64_t;\nfloat sqrtf(float);\n'+re.sub(r'^\s*#.*$','',src,flags=re.M)
 f=[x for x in c_parser.CParser().parse(text).ext if isinstance(x,A.FuncDef)]
 if len(f)!=1 or f[0].decl.name!='adamw_c':raise ValueError('function')
 f=f[0]
 args=f.decl.type.args.params
 if [x.name for x in args]!=arr+['n']+scalar:raise ValueError('signature')
 def typed(t,kind,quals=()):
  return isinstance(t,A.TypeDecl) and isinstance(t.type,A.IdentifierType) and t.type.names==[kind] and sorted(t.quals or [])==sorted(quals)
 if not typed(f.decl.type.type,'uint64_t') or f.decl.storage or f.decl.funcspec:raise ValueError('return type or storage')
 for x in args[:4]:
  if not isinstance(x.type,A.PtrDecl) or x.type.quals!=['restrict'] or not typed(x.type.type,'float',('const',) if x.name=='g' else ()):raise ValueError('pointer type or alias contract')
 for x in args[4:]:
  if not typed(x.type,'uint64_t' if x.name=='n' else 'float') or x.storage:raise ValueError('scalar type')
 env={k:k for k in scalar};arrays={k:k+'@0' for k in arr}
 ops=[]
 def expr(x):
  if isinstance(x,A.ID) and x.name in env:return env[x.name]
  if isinstance(x,A.Constant) and x.type=='float' and x.value=='1.0f':return 'one'
  if isinstance(x,A.ArrayRef) and isinstance(x.name,A.ID) and x.name.name in arrays and isinstance(x.subscript,A.ID) and x.subscript.name=='i':return arrays[x.name.name]
  if isinstance(x,A.BinaryOp) and x.op in op:
   return [op[x.op],expr(x.left),expr(x.right)]
  if isinstance(x,A.FuncCall) and isinstance(x.name,A.ID) and x.name.name=='sqrtf' and len(x.args.exprs)==1:return ['sqrt',expr(x.args.exprs[0])]
  raise ValueError('expression')
 def stmt(x):
  if isinstance(x,A.Decl) and x.init is not None and x.name not in env:
   if not (typed(x.type,'float') or typed(x.type,'float',('const',))) or x.storage or x.name in arr+['i','n']:raise ValueError('dtype or shadow')
   env[x.name]=expr(x.init)
  elif isinstance(x,A.Assignment) and x.op=='=' and isinstance(x.lvalue,A.ArrayRef) and isinstance(x.lvalue.name,A.ID) and x.lvalue.name.name in ['p','m','v'] and isinstance(x.lvalue.subscript,A.ID) and x.lvalue.subscript.name=='i':
   name=x.lvalue.name.name
   if name in ops:raise ValueError('duplicate store')
   arrays[name]=expr(x.rvalue);ops.append(name)
  else:raise ValueError('statement')
 outer=f.body.block_items
 if len(outer)!=3 or not isinstance(outer[1],A.For) or not isinstance(outer[2],A.Return) or not isinstance(outer[2].expr,A.ID) or outer[2].expr.name!='n':raise ValueError('loop')
 stmt(outer[0]);loop=outer[1]
 if not isinstance(loop.init,A.DeclList) or len(loop.init.decls)!=1:raise ValueError('induction')
 i=loop.init.decls[0]
 if i.name!='i' or not typed(i.type,'uint64_t') or i.storage or not isinstance(i.init,A.Constant) or i.init.value!='0' or not isinstance(loop.cond,A.BinaryOp) or loop.cond.op!='<' or not isinstance(loop.cond.left,A.ID) or loop.cond.left.name!='i' or not isinstance(loop.cond.right,A.ID) or loop.cond.right.name!='n' or not isinstance(loop.next,A.UnaryOp) or loop.next.op not in ['p++','++'] or not isinstance(loop.next.expr,A.ID) or loop.next.expr.name!='i':raise ValueError('induction')
 for x in loop.stmt.block_items:stmt(x)
 if sorted(ops)!=['m','p','v']:raise ValueError('store set')
 return {k:arrays[k] for k in ['m','v','p']}
def expand_numpy():
 j=json.loads(Path('ir.json').read_text());ops={x['id']:x for x in j['graph']}
 def e(x):
  if x not in ops:return x
  q=ops[x];return [q['op'],*[e(z) for z in q['inputs']]]
 return {k:e(v) for k,v in j['outputs'].items()}
