"""Restricted, side-effect-free NumPy FP32 elementwise model.
This is not a full Python or NumPy compiler. Only explicitly typed arrays and
scalar parameters; no eval, imports, views, broadcasting between arrays,
effects, reductions, user dispatch, dynamic indexing, or reassociation."""
import ast, json
P='''m = b1 * m + (one - b1) * g
v = b2 * v + (one - b2) * (g * g)
p = p * (one - lr * decay) - lr * (m / c1) / (sqrt(v / c2) + eps)
'''
arrays=['p','g','m','v']; scalars=['b1','b2','one','lr','decay','c1','c2','eps']
ops={ast.Add:'add',ast.Sub:'sub',ast.Mult:'mul',ast.Div:'div'}
def lower(source):
 env={x:('array',x+'@0') for x in arrays}
 env.update({x:('scalar',x) for x in scalars})
 graph=[];versions={x:0 for x in arrays}
 def walk(x):
  if isinstance(x,ast.Name) and x.id in env:return env[x.id]
  if isinstance(x,ast.BinOp) and type(x.op) in ops:
   ins=[walk(x.left),walk(x.right)];op=ops[type(x.op)]
  elif isinstance(x,ast.Call) and isinstance(x.func,ast.Name) and x.func.id=='sqrt' and len(x.args)==1 and not x.keywords:
   ins=[walk(x.args[0])];op='sqrt'
  else:raise ValueError('unsupported expression')
  typ='array' if any(t=='array' for t,_ in ins) else 'scalar'
  ident='t'+str(len(graph));graph.append({'id':ident,'op':op,'kind':typ,'inputs':[j for _,j in ins],'array_reads':sum(t=='array' for t,_ in ins)})
  return typ,ident
 for stmt in ast.parse(source).body:
  if not isinstance(stmt,ast.Assign) or len(stmt.targets)!=1 or not isinstance(stmt.targets[0],ast.Name) or stmt.targets[0].id not in ['p','m','v']:
   raise ValueError('unsupported statement')
  key=stmt.targets[0].id;v=walk(stmt.value)
  if v[0]!='array':raise ValueError('non-array output')
  versions[key]+=1;env[key]=v
 if versions!={'p':1,'g':0,'m':1,'v':1}:raise ValueError('unexpected update set')
 nodes=[x for x in graph if x['kind']=='array']
 # Logical read/write bytes, counting each array operand and one result;
 # assumes separate materialised array operations, no cache/allocator or physical claims.
 materialized=sum(x['array_reads']+1 for x in nodes)
 # Output assignment copies into existing caller buffers: count only if benchmark uses separate assignment.
 # The basic lower bound excludes those copies and counts three result arrays as already materialised.
 return {'ir_version':1,'inputs':arrays,'scalars':scalars,'graph':graph,'outputs':{k:env[k][1] for k in ['m','v','p']},'array_ops':len(nodes),'materialized_words':materialized,'fused_words':7,'bytes_per_item_materialized':materialized*4,'bytes_per_item_fused':28,
 'requires':['equal length','FP32 contiguous','disjoint owned span','identical per-element evaluation order','same scalar rounding','same FP contraction mode','finite inputs','no observable intermediates']}
if __name__=='__main__':
 result=lower(P);print(json.dumps(result,indent=2))
 for bad in ('p = g.sum()','m = p[0]','m = g; v = g; p = g; print(p)','m = g; v = g; p = np.sqrt(g)','m = g + z; v = g; p = g'):
  try:lower(bad)
  except ValueError:continue
  raise AssertionError('accepted unsupported form')
 assert result['materialized_words']>=result['fused_words']
