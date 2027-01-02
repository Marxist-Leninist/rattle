import random,pathlib
from fractions import Fraction
rng=random.Random(20270102);p=pathlib.Path(__file__).parent/'src/rank_certificate.rt';passed=failed=pairs=0
def rank(vals):
 u=sorted(set(vals));return [vals.index(x) for x in u],[u.index(x) for x in vals]
def rvec(a):return 'vec!['+','.join(f'parse(b"{x.numerator}/{x.denominator}")' for x in a)+']'
def ivec(a,t):return '['+','.join(str(x)+t for x in a)+']'
with p.open('a') as f:
 f.write('\n#[test]\nfn independent_rectangle_oracle(){\n')
 for n in range(1,9):
  for trial in range(12):
   x=[];y=[]
   for i in range(n):
    a=Fraction(rng.randrange(-9,10),rng.randrange(1,9));b=Fraction(rng.randrange(-9,10),rng.randrange(1,9))
    if trial%4==0:a=Fraction(3*i,7)
    dx=Fraction(rng.randrange(1,5),7);dy=Fraction(rng.randrange(1,5),5)
    if trial%4==0:dx=Fraction(3,7)
    if trial%4==1:a=Fraction(0);b=Fraction(0)
    x += [a,a+dx];y += [b,b+dy]
   good=True
   for i in range(n):
    for j in range(i):
     pairs+=1
     if x[2*i]<x[2*j+1] and x[2*j]<x[2*i+1] and y[2*i]<y[2*j+1] and y[2*j]<y[2*i+1]:good=False
   if good:passed+=1
   else:failed+=1
   xr,xk=rank(x);yr,yk=rank(y)
   f.write(' {let x='+rvec(x)+';let y='+rvec(y)+';\n')
   f.write(' let got=verify_rectangle_cert(&x,&y,&'+ivec(xr,'usize')+',&'+ivec(yr,'usize')+',&'+ivec(xk,'u32')+',&'+ivec(yk,'u32')+');\n')
   f.write(' assert_eq!(got.0,'+str(int(good))+'u8);\n')
   if not good:
    f.write(' let a=got.1 as usize;let b=got.2 as usize;assert!(a!=b && a<'+str(n)+' && b<'+str(n)+');assert!(x[2*a].lt(&x[2*b+1]) && x[2*b].lt(&x[2*a+1]) && y[2*a].lt(&y[2*b+1]) && y[2*b].lt(&y[2*a+1]));\n')
   f.write(' }\n')
 f.write('}\n')
print('positive',passed,'overlap',failed,'pair checks',pairs)
