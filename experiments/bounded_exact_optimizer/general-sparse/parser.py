"""Strict small sparse LP/MPS parser, exact decimals/rational row normalization.
Native pilot admits n<=5, original rows<=12, |integer row/cost coefficients|<=16,
|RHS|<=32, finite integer bounds [-16,16]. Unsupported inputs fail closed.
"""
from fractions import Fraction as F
from math import lcm,gcd
import re,struct
class ParseError(ValueError):pass
NAME=r'[A-Za-z_][A-Za-z0-9_.]*'
NUM=r'(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?(?:/\d+)?'
def num(s):
 if len(s)>40 or not re.fullmatch(r'[+-]?'+NUM,s):raise ParseError('bad exact number')
 try:x=F(s)
 except (ValueError,ZeroDivisionError):raise ParseError('bad rational')
 if abs(x.numerator)>10**6 or x.denominator>10**6:raise ParseError('number cap')
 return x
def expr(s):
 p=re.compile(r'\s*([+-]?)\s*(?:('+NUM+r')\s*)?('+NAME+r')')
 i=0;out={}
 while i<len(s):
  m=p.match(s,i)
  if not m or (i and not m[1]):raise ParseError('unsupported LP term')
  sign,n,k=m.groups()
  if k in out:raise ParseError('duplicate LP term')
  out[k]=num(n or '1')*(-1 if sign=='-' else 1);i=m.end()
 if not out:raise ParseError('empty expression')
 return out
def parse_lp(text):
 if len(text)>40000:raise ParseError('input length')
 lines=[x.strip() for x in text.splitlines() if x.strip() and not x.lstrip().startswith('\\')]
 if not lines or lines[0].lower() not in ('maximize','minimize') or lines[-1].lower()!='end':raise ParseError('LP header/end')
 sense='min' if lines[0].lower()=='minimize' else 'max'
 sect={};key='objective'
 for l in lines[1:-1]:
  h=l.lower()
  aliases={'subject to':'rows','such that':'rows','st':'rows','bounds':'bounds','binaries':'binary','binary':'binary','generals':'general','general':'general','integers':'general'}
  if h in aliases:
   key=aliases[h]
   if key in sect:raise ParseError('duplicate section')
   sect[key]=[];continue
  sect.setdefault(key,[]).append(l)
 if len(sect.get('objective',[]))!=1 or 'rows' not in sect:raise ParseError('objective/rows')
 obj=sect['objective'][0]
 if ':' in obj:obj=obj.split(':',1)[1].strip()
 c=expr(obj);rows=[];seen=set();names=set(c)
 for line in sect['rows']:
  if ':' not in line:raise ParseError('row label required')
  label,body=line.split(':',1);label=label.strip()
  if label in seen:raise ParseError('duplicate row label')
  seen.add(label)
  m=re.fullmatch(r'(.+?)\s*(<=|>=|=)\s*([+-]?'+NUM+r')',body.strip())
  if not m:raise ParseError('row relation')
  e,op,rhs=m.groups();d=expr(e);names.update(d);b=num(rhs);rows.append((d,op,b))
 binaries=set(' '.join(sect.get('binary',[])).split());generals=set(' '.join(sect.get('general',[])).split())
 if binaries&generals:raise ParseError('integrality overlap')
 names|=binaries|generals
 bound={}
 for l in sect.get('bounds',[]):
  a=re.fullmatch(r'([+-]?'+NUM+r')\s*<=\s*('+NAME+r')\s*<=\s*([+-]?'+NUM+r')',l)
  b=re.fullmatch(r'('+NAME+r')\s*(=|<=|>=)\s*([+-]?'+NUM+r')',l)
  if a:
   lo,k,hi=a.groups();lo,hi=num(lo),num(hi)
   if k in bound:raise ParseError('duplicate bound')
   bound[k]=[lo,hi]
  elif b:
   k,op,t=b.groups();x=num(t);r=bound.setdefault(k,[None,None])
   if op=='=':
    if any(v is not None for v in r):raise ParseError('duplicate bound')
    r[:]=[x,x]
   elif op=='<=':
    if r[1] is not None:raise ParseError('duplicate upper')
    r[1]=x
   else:
    if r[0] is not None:raise ParseError('duplicate lower')
    r[0]=x
  else:raise ParseError('bounds syntax')
  names.add(k)
 return canonical(c,rows,names,bound,binaries,generals,sense)
def parse_mps(text):
 if len(text)>40000:raise ParseError('input length')
 section=None;rows={};obj=None;cols={};rhs={};bounds={};binary=set();general=set();intmode=False;sense='min';rhs_name=None;bound_name=None;seen_sections=set()
 for raw in text.splitlines():
  if not raw.strip() or raw.lstrip().startswith('*'):continue
  if section=='ENDATA':raise ParseError('trailing MPS data')
  z=raw.split();h=z[0].upper()
  if h in ('NAME','OBJSENSE','ROWS','COLUMNS','RHS','BOUNDS','ENDATA','RANGES') and not raw.startswith((' ','\t')):
   if h=='RANGES':raise ParseError('RANGES unsupported')
   if h in seen_sections:raise ParseError('duplicate section')
   seen_sections.add(h);section=h
   if h=='OBJSENSE' and len(z)==2:sense=z[1].lower()[:3]
   if h=='ENDATA':continue
   continue
  if section=='ENDATA':raise ParseError('trailing MPS data')
  if section=='OBJSENSE':
   if len(z)!=1 or z[0].upper() not in ('MAX','MIN','MAXIMIZE','MINIMIZE'):raise ParseError('objective sense')
   sense=z[0].lower()[:3]
  elif section=='ROWS':
   if len(z)!=2 or z[0] not in ('N','L','G','E') or z[1] in rows:raise ParseError('MPS row')
   if z[0]=='N':
    if obj is not None:raise ParseError('multiple objective rows')
    obj=z[1]
   rows[z[1]]=z[0]
  elif section=='COLUMNS':
   if len(z)==3 and z[1].strip("'").upper()=='MARKER':
    k=z[2].strip("'").upper()
    if k=='INTORG' and not intmode:intmode=True
    elif k=='INTEND' and intmode:intmode=False
    else:raise ParseError('marker')
    continue
   if len(z) not in (3,5):raise ParseError('MPS columns')
   var=z[0];d=cols.setdefault(var,{})
   if intmode:general.add(var)
   for i in range(1,len(z),2):
    k=z[i]
    if k not in rows or k in d:raise ParseError('MPS duplicate/unknown column row')
    d[k]=num(z[i+1])
  elif section=='RHS':
   if len(z) not in (3,5):raise ParseError('RHS')
   if rhs_name not in (None,z[0]):raise ParseError('multiple RHS vectors')
   rhs_name=z[0]
   for i in range(1,len(z),2):
    if z[i] not in rows or z[i] in rhs or z[i]==obj:raise ParseError('RHS duplicate/unknown/objective offset')
    rhs[z[i]]=num(z[i+1])
  elif section=='BOUNDS':
   if len(z) not in (3,4):raise ParseError('MPS bound')
   typ,bn,var=z[:3]
   if bound_name not in (None,bn) or var not in cols:raise ParseError('bound vector/variable')
   bound_name=bn;r=bounds.setdefault(var,[None,None])
   if typ=='BV' and len(z)==3:
    if any(t is not None for t in r):raise ParseError('duplicate BV')
    r[:]=[F(0),F(1)];binary.add(var);general.discard(var);continue
   if typ not in ('LO','UP','FX','LI','UI') or len(z)!=4:raise ParseError('unsupported bound')
   x=num(z[3]);i=0 if typ in ('LO','LI') else 1
   if typ=='FX':
    if any(t is not None for t in r):raise ParseError('duplicate FX')
    r[:]=[x,x]
   else:
    if r[i] is not None:raise ParseError('duplicate bound')
    r[i]=x
   if typ in ('LI','UI'):general.add(var)
  else:raise ParseError('data outside section')
 if not {'ROWS','COLUMNS','ENDATA'}.issubset(seen_sections) or obj is None or intmode or sense not in ('min','max'):raise ParseError('incomplete MPS')
 c={v:d.get(obj,F(0)) for v,d in cols.items()};rr=[]
 for k,typ in rows.items():
  if typ=='N':continue
  d={v:z[k] for v,z in cols.items() if k in z};rr.append((d,{'L':'<=','G':'>=','E':'='}[typ],rhs.get(k,F(0))))
 return canonical(c,rr,set(cols),bounds,binary,general,sense)
def canonical(c,rr,names,bounds,binaries,generals,sense):
 names=sorted(names)
 if not 1<=len(names)<=5 or not 0<=len(rr)<=12:raise ParseError('native dimension cap')
 if any(not re.fullmatch(NAME,k) for k in names):raise ParseError('variable name')
 integer=[k in binaries or k in generals for k in names];box=[]
 for k in names:
  lo,hi=bounds.get(k,[None,None])
  if k in binaries:
   if lo is None:lo=F(0)
   if hi is None:hi=F(1)
   if lo<0 or hi>1:raise ParseError('binary bounds')
  else:
   if lo is None:lo=F(0) # explicit documented default
   if hi is None:raise ParseError('finite upper bound required')
  if lo.denominator!=1 or hi.denominator!=1 or not -16<=lo<=hi<=16:raise ParseError('native integer bound cap')
  box.append([int(lo),int(hi)])
 # Scale objective by exact positive denominator, track conversion.
 scale=lcm(*(v.denominator for v in c.values()),1);cc=[int(c.get(k,0)*scale)*(-1 if sense=='min' else 1) for k in names]
 if any(abs(x)>16 for x in cc):raise ParseError('native objective coefficient cap')
 A=[];B=[]
 for row,op,b in rr:
  den=lcm(b.denominator,*(x.denominator for x in row.values()),1)
  z=[int(row.get(k,0)*den) for k in names];rhs=int(b*den)
  g=gcd(abs(rhs),*(abs(x) for x in z),0) or 1
  z=[x//g for x in z];rhs//=g
  if any(abs(x)>16 for x in z) or abs(rhs)>32:raise ParseError('native normalized row cap')
  if op in ('<=','='):A.append(z);B.append(rhs)
  if op in ('>=','='):A.append([-x for x in z]);B.append(-rhs)
 if len(A)>12:raise ParseError('normalized row cap')
 return dict(names=names,c=cc,A=A,b=B,bounds=box,integer=integer,sense=sense,objective_scale=scale)
def pack(m,budget=300):
 if not 0<=budget<=20000:raise ParseError('node budget')
 n=len(m['c']);a=bytearray(struct.pack('<BBH',n,len(m['A']),budget))
 for c,(l,u),i in zip(m['c'],m['bounds'],m['integer']):a+=struct.pack('<bbbB',c,l,u,int(i))
 for row,b in zip(m['A'],m['b']):
  nz=[(i,v) for i,v in enumerate(row) if v]
  a+=struct.pack('<bB',b,len(nz))+b''.join(struct.pack('<Bb',i,v) for i,v in nz)
 return bytes(a)
