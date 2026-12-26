#!/usr/bin/env python3
import sys,pathlib,json,hashlib,random
from itertools import product
from fractions import Fraction
from collections import Counter
S=pathlib.Path(sys.argv[1]);D=pathlib.Path(sys.argv[2]);N=int(sys.argv[3])
rng=random.Random(20261226)
small=[tuple(x) for n in range(4) for x in product((-256,-1,0,1,256),repeat=n)]
cases=[(a,b) for a in small for b in small if len(a)==len(b)]
cases += [(tuple(rng.randint(-256,256) for _ in range(n)),tuple(rng.randint(-256,256) for _ in range(n))) for n in range(1,65) for _ in range(24)]
cases += [(a,b) for n in (1,2,32,64) for a in [(0,)*n,tuple(256 if i%2 else -256 for i in range(n))] for b in [(0,)*n,tuple(-x for x in a)]]
assert len(cases)==17828
if N<17828:
    # cover n=0, all tiny and largest boundary blocks, spread across full set.
    cases=[cases[i*(len(cases)-1)//(N-1)] for i in range(N)]
rows=[]
for a,b in cases:
    n=len(a);x=[v+256 for v in a];y=[v+256 for v in b]
    sx=sum(x);sy=sum(y);qx=sum(v*v for v in x);qy=sum(v*v for v in y);p=sum(u*v for u,v in zip(x,y))
    def pairs(x,y):return sum((x[i]-x[j])*(y[i]-y[j]) for i in range(len(x)) for j in range(i))
    dx,dy,c=pairs(a,a),pairs(b,b),pairs(a,b)
    assert dx>=0 and dy>=0 and c*c<=dx*dy
    if n:
        assert Fraction(dx,n*n)==sum((Fraction(v)-Fraction(sum(a),n))**2 for v in a)/n
    z=n//2;sa=sum(x[:z]);sb=sum(x[z:]);qa=sum(v*v for v in x[:z]);qb=sum(v*v for v in x[z:])
    xl=x[-1] if n else 0;yl=y[-1] if n else 0
    rows.append([n,sx,qx,sy,qy,p,dx,dy,abs(c),0 if not c else (1 if c>0 else 2),n*n,n*(n-1) if n else 0,
                 xl,yl,sum(x[:-1]),sum(v*v for v in x[:-1]),sum(u*v for u,v in zip(x[:-1],y[:-1])),z,sa,qa,n-z,sb,qb])
assert len(rows)==N and all(len(r)==23 for r in rows)
src=S.read_text().split('#[total]\nfn main()')[0]
assert len(src)<6000
txt='static ROWS: [[u64; 23]; '+str(N)+'] = [\n'+''.join('['+','.join(str(v) for v in row)+'],\n' for row in rows)+'];\n'
driver='''#[partial]
pub fn main() -> u8 {
 let mut i: usize = 0;
 while i < ROW_COUNT {
   let n=ROWS[i][0]; let sx=ROWS[i][1]; let qx=ROWS[i][2]; let sy=ROWS[i][3]; let qy=ROWS[i][4]; let p=ROWS[i][5];
   let dx=ROWS[i][6]; let dy=ROWS[i][7]; let c=ROWS[i][8]; let sign=ROWS[i][9];
   let pop=ROWS[i][10]; let sam=ROWS[i][11]; let xl=ROWS[i][12]; let yl=ROWS[i][13];
   let sp=ROWS[i][14]; let qp=ROWS[i][15]; let pp=ROWS[i][16];
   let na=ROWS[i][17]; let sa=ROWS[i][18]; let qa=ROWS[i][19]; let nb=ROWS[i][20]; let sb=ROWS[i][21]; let qb=ROWS[i][22];
   if n>64 || sx>32768 || sy>32768 || qx>16777216 || qy>16777216 || p>16777216 {return 2;}
   if sx*sx>n*qx || sy*sy>n*qy {return 3;}
   if scatter_nonnegative(n,sx,qx)!=1 || scatter_nonnegative(n,sy,qy)!=1 {return 4;}
   if scatter_numerator(n,sx,qx)!=dx || scatter_numerator(n,sy,qy)!=dy {return 5;}
   if covariance_magnitude(n,sx,sy,p)!=c || covariance_sign(n,sx,sy,p)!=sign {return 6;}
   if dx>1073741824 || dy>1073741824 || c>1073741824 {return 7;}
   if gram_psd_gate(dx,dy,c)!=1 {return 8;}
   if n>0 {
      if population_denominator(n)!=pop {return 9;}
      if xl>512 || yl>512 || sp>32256 || qp>16515072 || pp>16515072 {return 10;}
      if append_count(n-1)!=n || append_sum(sp,xl)!=sx || append_square_sum(qp,xl)!=qx || append_product_sum(pp,xl,yl)!=p {return 11;}
   }
   if n>1 && sample_denominator(n)!=sam {return 12;}
   if na>64 || nb>64 || sa>32768 || sb>32768 || qa>16777216 || qb>16777216 {return 13;}
   if na+nb>64 || sa+sb>32768 || qa+qb>16777216 {return 14;}
   if merge_count(na,nb)!=n || merge_sum(sa,sb)!=sx || merge_square_sum(qa,qb)!=qx {return 15;}
   i=i+1;
 }
 if i==ROW_COUNT {42} else {16}
}
'''.replace('ROW_COUNT',str(N))
(D/'batch.rt').write_text(src+txt+driver)
(D/'fixture.json').write_text(json.dumps(dict(rows=len(rows),columns=23,source='original deterministic oracle case generation; pairwise integer expected values',rows_sha256=hashlib.sha256(json.dumps(rows,separators=(',',':')).encode()).hexdigest()),indent=2)+'\n')

