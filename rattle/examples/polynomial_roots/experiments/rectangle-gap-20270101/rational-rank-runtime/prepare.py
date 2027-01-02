"""Prepare the exact native runtime test from an existing repository checkout."""
import pathlib,sys,hashlib,subprocess,shutil
src=pathlib.Path(sys.argv[1]).resolve(); out=pathlib.Path(sys.argv[2]).resolve();here=pathlib.Path(__file__).parent
out.mkdir(parents=True,exist_ok=False)
pins={
 'src/bigint.rt':'eac87dc6d61dd428e5dd084d270136f6545d7546',
 'src/proved_core.rt':'de19e1d01a50abdfc09be7fbfc740080ffe9e8dc',
 'specs/Arith.antt':'16ea99f69740787d54d490213a8cca21e321b07f',
 'specs/Lib.antt':'2ec485e79af80772d66b13126fcd3006d19eb433',
 'specs/Json.antt':'3211d20abe3b3f0f9fddc8015224bcbea183663d',
 'specs/Solver.antt':'563c9cc8811442e0b07c4dc96e23d160d0a12c0c',
 'Rattle.json':'d2657b95013474153cc73ea9ebd70ef430199647',
 'experiments/rectangle-gap-20270101/full-sweep-invariant/src/main.rt':'12c0b3329721b3408471b8d1bcb2eb8fec91f16d'}
for f,h in pins.items():
 b=(src/f).read_bytes();assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==h,f
 dst=out/('src/sweep.rt' if f.startswith('experiments/') else f);dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(b)
shutil.copyfile(here/'main.rt',out/'src/main.rt')
f=out/'src/rank_certificate.rt';f.write_bytes((here/'certificate-base.rt').read_bytes())
for script in ('gen_oracle.py','gen_rect_oracle.py'):
 shutil.copyfile(here/script,out/script)
subprocess.run([sys.executable,str(out/'gen_oracle.py')],check=True)
with f.open('ab') as t:t.write((here/'rectangle-wrapper.rt').read_bytes())
subprocess.run([sys.executable,str(out/'gen_rect_oracle.py')],check=True)
assert hashlib.sha256(f.read_bytes()).hexdigest()=='c809a3b0a5341cc8bc084e22c86a29dca90f4312af160cea9af5243d678cdc98'
print('native fixture hash verified',f)
