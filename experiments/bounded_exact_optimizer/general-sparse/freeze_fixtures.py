"""Deterministic independent heldout families; no output examined before freeze."""
import parser as P,random,json,pathlib
from fractions import Fraction as F
fixed=[
 ('production_mix','''Maximize
 p: 9 x + 7 y + 5 z
Subject To
 resource1: 2 x + y + z <= 9
 resource2: x + 3 y + z <= 11
Bounds
 0 <= x <= 5
 0 <= y <= 5
 0 <= z <= 9
Generals
 x
End'''),
 ('facility','''Minimize
 cost: 5 x + 3 y + z
Subject To
 open: x + y >= 1
 cap: z - 2 x - 2 y <= 0
 demand: z >= 1
Bounds
 0 <= z <= 4
Binary
 x y
End'''),
 ('transport','''Minimize
 cost: 2 a + 3 b + 5 c + d
Subject To
 supply1: a + b = 2
 supply2: c + d = 3
 demand1: a + c = 3
Bounds
 0 <= a <= 3
 0 <= b <= 3
 0 <= c <= 3
 0 <= d <= 3
End'''),
 ('knapsack','''Maximize
 profit: 5 a + 9 b + 3 c + 7 d + 8 e
Subject To
 capacity: 2 a + 4 b + c + 3 d + 2 e <= 7
 balance: a + b + c + d + e <= 3
Binary
 a b c d e
End'''),
 ('blending_decimal','''Minimize
 cost: 1.5 a + 2.5 b + c
Subject To
 nutrition: 0.5 a + 1.5 b + c >= 3
 quality: a + b - c >= 1
Bounds
 0 <= a <= 5
 0 <= b <= 5
 0 <= c <= 5
End'''),
 ('setcover','''Minimize
 cost: 3 a + 2 b + 2 c + 4 d
Subject To
 cover1: a + b >= 1
 cover2: a + c >= 1
 cover3: b + d >= 1
 cover4: c + d >= 1
Binary
 a b c d
End'''),
 ('flow','''Maximize
 profit: f
Subject To
 source: a + b - f = 0
 sink: c + d - f = 0
 path1: a - c = 0
 path2: b - d = 0
Bounds
 0 <= a <= 3
 0 <= b <= 4
 0 <= c <= 2
 0 <= d <= 4
 0 <= f <= 8
Generals
 a
End'''),
 ('negative_signed','''Maximize
 profit: - 3 x + y
Subject To
 balance: x + y <= -1
Bounds
 -3 <= x <= 1
 -3 <= y <= 2
Generals
 x
End'''),
 ('infeasible','''Maximize
 z: x + y
Subject To
 low: x + y >= 2
 high: x + y <= 1
Bounds
 0 <= x <= 2
 0 <= y <= 2
Generals
 x
End'''),
 ('zero','''Maximize
 z: 0 x
Subject To
 zero: x <= 2
Bounds
 -2 <= x <= 2
General
 x
End'''),
 ('fractional','''Maximize
 xobj: 3 x + 2 y
Subject To
 cap: 2 x + 3 y <= 5
Bounds
 0 <= x <= 2
 0 <= y <= 3
Generals
 x
End'''),
 ('mps_fixed', '''NAME MPSFIX
OBJSENSE
 MAX
ROWS
 N OBJ
 L CAP
 E EQ
COLUMNS
 MARK0 'MARKER' 'INTORG'
 X OBJ 4 CAP 2
 X EQ 1
 MARK1 'MARKER' 'INTEND'
 Y OBJ 3 CAP 1
 Y EQ -1
RHS
 RHS0 CAP 8 EQ 0
BOUNDS
 LI B X 0
 UI B X 4
 UP B Y 5
ENDATA''')]
# Known MPS syntax includes leading space on data, headers column 0; normalize exact source.
fixed[-1]=(fixed[-1][0],'\n'.join(l if l.split()[0] in ('NAME','OBJSENSE','ROWS','COLUMNS','RHS','BOUNDS','ENDATA') else ' '+l.strip() for l in fixed[-1][1].splitlines()))
def mps(m,name):
 # Export canonical normalized max integer model; semantic comparison is normalized objective.
 n=len(m['names']);a=['NAME '+name,'OBJSENSE',' MAX','ROWS',' N OBJ']
 a+=[' L R'+str(i) for i in range(len(m['A']))];a+=['COLUMNS']
 for i,x in enumerate(m['names']):
  if m['integer'][i]:a.append(f" M{i} 'MARKER' 'INTORG'")
  a.append(f' {x} OBJ {m["c"][i]}')
  for j,row in enumerate(m['A']):
   if row[i]:a.append(f' {x} R{j} {row[i]}')
  if m['integer'][i]:a.append(f" E{i} 'MARKER' 'INTEND'")
 a+=['RHS']+[f' RHS0 R{i} {v}' for i,v in enumerate(m['b'])]+['BOUNDS']
 for i,x in enumerate(m['names']):
  lo,hi=m['bounds'][i];a+=[f' LO B {x} {lo}',f' UP B {x} {hi}']
 return '\n'.join(a+['ENDATA'])+'\n'
rows=[]
for title,text in fixed:
 m=P.parse_mps(text) if title=='mps_fixed' else P.parse_lp(text)
 canon=P.parse_mps(mps(m,title))
 for k in ['names','c','A','b','bounds','integer']:assert canon[k]==m[k],(title,k,canon[k],m[k])
 rows.append(dict(family=title,format='mps' if title=='mps_fixed' else 'lp',text=text,model=m,canonical_mps=mps(m,title)))
R=random.Random(518291)
for i in range(48):
 n=R.randint(2,5);c=[R.randint(-5,6) for _ in range(n)];A=[[R.randint(-3,4) for _ in range(n)] for j in range(R.randint(1,5))];b=[R.randint(-4,10) for _ in A]
 # Normalize row gcd as parser requires via roundtrip.
 names=[f'x{j}' for j in range(n)];bounds=[[-1,2] for _ in range(n)];integer=[bool(R.getrandbits(1)) for _ in range(n)]
 src=dict(names=names,c=c,A=A,b=b,bounds=bounds,integer=integer,sense='max',objective_scale=1)
 text=mps(src,'random'+str(i));m=P.parse_mps(text)
 rows.append(dict(family='random_mixed_'+str(i),format='mps',text=text,model=m))
pathlib.Path('FIXTURES.json').write_text(json.dumps(rows,indent=2));print('frozen',len(rows))
