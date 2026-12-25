"""Exact integer/rational component checks for reference optimizer."""
import random,math,json
from fractions import Fraction as Q
rng=random.Random(25122540);Y=1<<40;V=1<<80;C=1<<48;ETA=84442493013;EPS=10995
def trunc(a,b):return (abs(a)//b)*(-1 if a<0 else 1)
rows=4000;wrong_decay=wrong_grad=wrong_eps=0
for _ in range(rows):
 w=rng.randrange(-10*Y,10*Y);m=rng.randrange(-Y//10,Y//10);g=rng.randrange(-Y//10,Y//10);v=rng.randrange(0,V//10)
 c1=rng.randrange(C//2,C+1);c2=rng.randrange(C//16,C+1)
 mn=9*m+g;mm=trunc(mn,10);assert abs(Q(mn,10)-mm)<1
 vn=999*v+g*g;vv=vn//1000;assert 0<=Q(vn,1000)-vv<1 and vv<=2**79
 mh=trunc(mm*C,c1);vh=vv*C//c2;assert abs(Q(mm*C,c1)-mh)<1 and 0<=Q(vv*C,c2)-vh<1
 root=math.isqrt(vh);assert root*root<=vh<(root+1)*(root+1)
 step=trunc(mh*ETA*Y,(root+EPS)*C);assert abs(Q(mh*ETA*Y,(root+EPS)*C)-step)<1
 dec=trunc(w*999997,1000000);new=dec-step;assert abs(Q(w*999997,1000000)-dec)<1
 wrong_decay+=int(new!=w-step)
 gm=trunc(9*m,10);gv=999*v//1000;gh=trunc(gm*C,c1);gr=math.isqrt(gv*C//c2);bad=dec-trunc(gh*ETA*Y,(gr+EPS)*C);wrong_grad+=int(new!=bad)
 if root:wrong_eps+=int(new!=dec-trunc(mh*ETA*Y,root*C))
print(json.dumps({'rows':rows,'exact_rational_truncation':True,'wrong_decay':wrong_decay,'wrong_grad':wrong_grad,'wrong_eps':wrong_eps,'scope':'Fixed Q40/Q80/Q48 optimizer certificate components conditional on supplied bias factors and sqrt root; not FP32 bit equivalence or GPU proof.'},indent=2))
