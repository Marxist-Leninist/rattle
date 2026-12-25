import parser_large as P,simplex as S,json,pathlib
from fractions import Fraction as F
FIX=json.loads(pathlib.Path('FIXTURES.json').read_text())
def term(r,names):
 chunks=[]
 for i,c in enumerate(r):
  c=F(c)
  if not c:continue
  chunks.append((' - ' if c<0 else ' + ')+str(abs(c))+' '+names[i])
 if not chunks:return '0 '+names[0]
 return ''.join(chunks).lstrip(' +')
def lp(f):
 n=len(f['c']);names=[f'x{i:04d}' for i in range(n)];z=['Maximize',' obj: '+term(f['c'],names),'Subject To']
 for j,(r,b) in enumerate(zip(f['A'],f['b'])):z.append(' r'+str(j)+': '+term(r,names)+' <= '+str(b))
 z.append('Bounds')
 for k,(lo,hi) in zip(names,f['bounds']):z.append(f' {lo} <= {k} <= {hi}')
 if any(f['integer']):z+=['Generals',' '+' '.join(k for k,i in zip(names,f['integer']) if i)]
 z.append('End');return '\n'.join(z)
def mps(f):
 n=len(f['c']);names=[f'x{i:04d}' for i in range(n)];z=['NAME TEST','OBJSENSE',' MAX','ROWS',' N OBJ']
 z+=[' L R'+str(j) for j in range(len(f['A']))];z.append('COLUMNS')
 for i,k in enumerate(names):
  if f['integer'][i]:z.append(f" M{i} 'MARKER' 'INTORG'")
  z.append(f' {k} OBJ {f["c"][i]}')
  for j,r in enumerate(f['A']):
   if F(r[i]):z.append(f' {k} R{j} {r[i]}')
  if f['integer'][i]:z.append(f" E{i} 'MARKER' 'INTEND'")
 z.append('RHS')
 for j,b in enumerate(f['b']):z.append(f' RHS0 R{j} {b}')
 z.append('BOUNDS')
 for k,(lo,hi) in zip(names,f['bounds']):z.extend([f' LO B {k} {lo}',f' UP B {k} {hi}'])
 z.append('ENDATA');return '\n'.join(z)
for f in FIX:
 ref=S.model(f['c'],f['A'],f['b'],f['bounds'],f['integer'])
 for z in [P.parse_lp(lp(f)),P.parse_mps(mps(f))]:
  for k in ['c','A','b','bounds','integer']:assert z[k]==ref[k],(f['family'],k)
# Standard LP decimal/minimization and exact equality normalization
r=P.parse_lp('Minimize\n c: 1.5 x - 2 y\nSubject To\n eq: x + 0.25 y = 3\nBounds\n 0 <= x <= 8\n -2 <= y <= 4\nEnd')
assert r['c']==[F(-3,2),F(2)] and len(r['A'])==2 and r['sense']=='min'
bad=[lp(FIX[0]).replace('End','End\ntrailing'),lp(FIX[0]).replace('Bounds','BORK'),mps(FIX[0])+'\nNAME OTHER',mps(FIX[0]).replace('RHS\n','RANGES\n')]
for i,z in enumerate(bad):
 try:(P.parse_lp if i<2 else P.parse_mps)(z);raise RuntimeError('accepted malformed')
 except P.ParseError:pass
print(len(FIX)*2,'larger exact LP/MPS roundtrips, decimal/equality check,4 malformed controls')
