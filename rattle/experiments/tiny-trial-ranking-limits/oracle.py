"""Independent exact Fraction oracle using chronological histories, not AnTT recursion."""
from fractions import Fraction as F
import random,itertools,json,pathlib
rng=random.Random(2026122620)
def valid(xs,floor):
 return bool(xs) and all(x>=floor for x in xs) and all(a>=b for a,b in zip(xs,xs[1:]))
def extension(xs,x,h):
 return xs+[x]*h
def rpos():
 return F(rng.randint(1,100000),rng.randint(1,999))
def history(a,n):
 vals=[a]
 for _ in range(n-1):vals.append(vals[-1]+(F(0) if rng.randrange(3)==0 else rpos()))
 return list(reversed(vals))
counts=dict(world_pairs=0,individual_continuations=0,prefix_reconstructions=0,exact_horizon_lengths=0,random_converse=0,reachable_interval=0,floor_exception=0,zero_horizon=0,interval_cases=0,interval_pair_comparisons=0,invalid_rejected=0)
def worlds(f,a,b,h,ha,hb):
 assert valid(ha,f) and valid(hb,f) and ha[-1]==a and hb[-1]==b and f<a<b and h>=1
 fs=(extension(ha,a,h),extension(hb,b,h),extension(ha,a,h),extension(hb,f,h))
 assert fs[0][-1]<fs[1][-1] and fs[3][-1]<fs[2][-1]
 counts['world_pairs']+=1
 for out,prefix in zip(fs,(ha,hb,ha,hb)):
  assert valid(out,f) and out[:len(prefix)]==prefix and len(out)==len(prefix)+h
  assert f<=out[-1]<=prefix[-1]
  counts['individual_continuations']+=1;counts['prefix_reconstructions']+=1;counts['exact_horizon_lengths']+=1
for i in range(1000):
 f=F(0) if i%2==0 else F(rng.randint(-100,100),rng.randint(1,31))
 a=f+rpos();b=a+rpos()
 h=rng.choice([1,2,3,4,7,16,64,257])
 ha=history(a,rng.randint(1,64));hb=history(b,rng.randint(1,64))
 worlds(f,a,b,h,ha,hb)
 # Independent nonconstant random later trajectory; exact monotone converse.
 cur=a;extra=[]
 for _ in range(h):
  cur=f+(cur-f)*F(rng.randint(0,16),16);extra.append(cur)
 assert valid(ha+extra,f) and f<=extra[-1]<=a
 counts['random_converse']+=1
 for x in (f,a,(f+a)/2,f+(a-f)*F(rng.randint(0,100),100)):
  out=extension(ha,x,h)
  assert valid(out,f) and out[-1]==x and out[:-h]==ha
  counts['reachable_interval']+=1
 # A at floor cannot be strictly beaten. B can tie or stay worse.
 floor_history=history(f,rng.randint(1,8))
 other=extension(hb,f if i%2 else b,h)
 assert valid(floor_history+[f]*h,f) and valid(other,f) and not other[-1]<f
 counts['floor_exception']+=1
 assert extension(ha,a,0)==ha and extension(hb,f,0)==hb and ha[-1]<hb[-1]
 counts['zero_horizon']+=1
# Large exact rationals and horizon independent of machine word.
f=F(0);a=F(2**4096+1,2**2048+1);b=a+F(1,3)
worlds(f,a,b,1024,[a+1,a],[b+1,b])
# Full finite grid of independent intervals, endpoints included. Test exact iff.
grid=[F(k,3) for k in range(-3,8)]
intervals=[(lo,hi) for lo in grid for hi in grid if lo<=hi]
for (la,ua),(lb,ub) in itertools.product(intervals,repeat=2):
 sa=[x for x in grid if la<=x<=ua];sb=[y for y in grid if lb<=y<=ub]
 result=all(x<y for x,y in itertools.product(sa,sb))
 assert result==(ua<lb)
 counts['interval_cases']+=1;counts['interval_pair_comparisons']+=len(sa)*len(sb)
# Four explicit false theorem counterexamples (distinct from proof diagnostics).
prefix=[F(3),F(2)]; appended=extension(prefix,F(1),1)
assert appended!=prefix and appended[:-1]==prefix # removing zero future observations does not recover prefix
floor,a,b=F(0),F(1),F(2)
assert extension([b],floor,1)[-1]<extension([a],a,1)[-1] and not a<floor
assert F(1)<=F(1) and not F(1)<F(1) # touching intervals permit a tie
assert not F(1)<F(0) # floor competitor can't beat floor
for xs,f in [([],F(0)),([F(0),F(1)],F(0)),([F(1),F(-1)],F(0)),([F(0),F(0)],F(1))]:
 assert not valid(xs,f);counts['invalid_rejected']+=1
counts.update(negative_examples={
 'prefix_length':'prefix [3,2], h=1, appended 1; removing zero future points leaves [3,2,1], not [3,2]',
 'opposite_order':'floor0,A1,B2: reversal world final A1,B0, A<floor false',
 'touching_intervals':'A=[0,1], B=[1,2], A=B=1 allowed',
 'floor_reversal':'A=0,B=1,floor0; B<A false'},scope='Exact Fraction reference only, sampled constructive trials+exhaustive stated finite interval grid, not actual neural training or native rational runtime.')
pathlib.Path('oracle.json').write_text(json.dumps(counts,indent=2)+'\n')
print(json.dumps(counts))
