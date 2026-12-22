"""Exact-integer oracle for read-only BF16 fixture spans."""
import pathlib, random, subprocess, sys
U = (1 << 64) - 1
spot = [0, 1, 2, 3, 7, 8, 15, 16, (1 << 63) - 1, 1 << 63, U - 3, U - 2, U - 1, U]
rows = [(n, a, k) for n in spot for a in spot for k in spot]
rng = random.Random(39517)
for _ in range(24000):
    n = rng.randrange(U+1)
    a = rng.randrange(n+1) & ~1
    k = (n-a)//2
    rows.extend(((n,a,k),(n,a,k+1),(n,a|1,k),(n,rng.randrange(U+1),rng.randrange(U+1))))
exp = [str(a+2*k) if a%2==0 and a+2*k<=n else 'invalid' for n,a,k in rows]
wire = '\n'.join(f'{n} {a} {k}' for n,a,k in rows)+'\n'
p = subprocess.run([str(pathlib.Path(sys.argv[1]).resolve())], input=wire.encode(),
                   capture_output=True, check=True, timeout=90)
actual = p.stdout.decode().splitlines()
assert len(actual) == len(exp), (len(actual),len(exp))
for i,(v,e) in enumerate(zip(actual,exp)):
    assert v == e, (rows[i],v,e)
print(f'{len(rows)} cases matched; {exp.count("invalid")} rejected')
