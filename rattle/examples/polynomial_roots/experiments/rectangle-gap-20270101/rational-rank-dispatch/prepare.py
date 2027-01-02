"""Reconstruct isolated full-solver candidate from the pinned fork contents."""
import pathlib,sys,subprocess,hashlib,shutil
src=pathlib.Path(sys.argv[1]).resolve();out=pathlib.Path(sys.argv[2]).resolve();here=pathlib.Path(__file__).resolve().parent
prior=src/'experiments/rectangle-gap-20270101/rational-rank-runtime'
subprocess.run([sys.executable,str(prior/'prepare.py'),str(src),str(out)],check=True)
pins={'src/main.rt':'3724dde0c9e05405b36211b9c410b3ba58a491e7','src/solver.rt':'c80d459136972865279d8a9b9d4549fc7505cbbe','src/poly.rt':'69757024458af85a262fab060168355af03d7f83','src/json.rt':'0874dac34e8bd5de86a2d88bd52740b743edd557'}
for f,h in pins.items():
 b=(src/f).read_bytes()
 assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==h,(f,h)
 (out/f).write_bytes(b)
shutil.copyfile(here/'rank_builder.rt',out/'src/rank_builder.rt')
subprocess.run(['git','apply','--check',str(here/'dispatch.patch')],cwd=out,check=True)
subprocess.run(['git','apply',str(here/'dispatch.patch')],cwd=out,check=True)
# Extend the immutable prior independent oracle fixtures byte-for-byte.
f=out/'src/rank_certificate.rt'
s=f.read_text()
assert s.count('assert!(verify_rank_certificate(&p,&reps,&ranks));')==28
s=s.replace('assert!(verify_rank_certificate(&p,&reps,&ranks));','assert!(verify_rank_certificate(&p,&reps,&ranks));\n let built=crate::rank_builder::build_rank_certificate(&p).unwrap();assert_eq!(built.0,reps);assert_eq!(built.1,ranks);')
assert s.count('assert_eq!(got.0,')==96
s=s.replace('assert_eq!(got.0,','let auto=crate::rank_builder::automatic_sweep(&x,&y);assert_eq!(auto,got);\n assert_eq!(got.0,')
f.write_text(s)
for f in ['benchmark.py','package-controls.py','build-controls.py']:
 shutil.copyfile(here/f,out/f)
for line in (here/'candidate-source.sha256').read_text().splitlines():
 h,f=line.split('  ',1)
 assert hashlib.sha256((out/f).read_bytes()).hexdigest()==h,(f,h)
print('Exact complete experimental source reconstructed.')
