from fractions import Fraction
import random, pathlib
p=pathlib.Path(__file__).parent/'src/rank_certificate.rt'
rng=random.Random(20270102);checks=0;pairchecks=0
with p.open('a') as f:
 f.write('\n#[test]\nfn independent_fraction_fixtures(){\n')
 for trial in range(28):
  width=[8,32,128,512,4096][trial%5]
  if width==4096:
   n=rng.getrandbits(width);q=rng.getrandbits(width)|1
   data=[Fraction(n,q),Fraction(-n,q),Fraction(n,q),Fraction(0)]
  else:
   data=[Fraction(rng.getrandbits(width)*rng.choice([-1,1]),rng.getrandbits(width)|1) for _ in range(7)]
   data.extend([data[0],data[2],Fraction(0)])
  rng.shuffle(data);unique=sorted(set(data));reps=[data.index(z) for z in unique];ranks=[unique.index(z) for z in data]
  raw=[f'{z.numerator}/{z.denominator}' for z in data]
  f.write(' {let p=vec!['+','.join('parse(b"'+x+'")' for x in raw)+'];\n')
  f.write(' let reps=vec!['+','.join(str(x)+'usize' for x in reps)+'];\n')
  f.write(' let ranks=vec!['+','.join(str(x)+'u32' for x in ranks)+'];\n')
  f.write(' assert!(verify_rank_certificate(&p,&reps,&ranks));\n');checks+=1
  bad=ranks.copy();bad[0]=(bad[0]+1)%len(reps)
  f.write(' assert!(!verify_rank_certificate(&p,&reps,&['+','.join(str(x)+'u32' for x in bad)+']));\n');checks+=1
  f.write(' for a in 0..p.len(){for b in 0..p.len(){assert_eq!(p[a].le(&p[b]),ranks[a]<=ranks[b]);}}}\n');pairchecks+=len(data)**2
 f.write('}\n')
print(checks,pairchecks)
