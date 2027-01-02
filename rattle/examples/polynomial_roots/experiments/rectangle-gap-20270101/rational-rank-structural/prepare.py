"""Reconstruct the isolated candidate with the structurally proved checker."""
import pathlib,sys,subprocess,hashlib,shutil
src=pathlib.Path(sys.argv[1]).resolve();out=pathlib.Path(sys.argv[2]).resolve();here=pathlib.Path(__file__).resolve().parent
prior=src/'experiments/rectangle-gap-20270101/rational-rank-dispatch'
subprocess.run([sys.executable,str(prior/'prepare.py'),str(src),str(out)],check=True)
subprocess.run(['git','apply','--check',str(here/'shape-integration.patch')],cwd=out,check=True)
subprocess.run(['git','apply',str(here/'shape-integration.patch')],cwd=out,check=True)
s=(here/'proof/src/main.rt').read_text()
a=s.index('ghost {');b=s.index('\nfn main()')
f=out/'src/rank_shape.rt';f.write_text(s[a:b]+'\n')
subprocess.run([sys.executable,str(here/'shape_oracle.py'),str(f)],check=True)
for line in (here/'candidate-source.sha256').read_text().splitlines():
 h,p=line.split('  ',1);assert hashlib.sha256((out/p).read_bytes()).hexdigest()==h,p
print('Exact integrated candidate regenerated.')
