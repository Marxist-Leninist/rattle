from pathlib import Path
import hashlib,json,re,shutil
P=Path; base=P('../translator-proof').resolve(); here=P('.').resolve()
assert here.name=='host-closure'
up=P('../rattle-logic-pinned').resolve(); host=up/'rattle/logic/linux/host'
orig=(base/'logic.hashes').read_bytes()
assert hashlib.sha256(orig).hexdigest()=='594b7a278027d0b69d339ed250c1ccbd0c09dc88aaf6ab6019e3d89fc8e5963f'
args=(base/'logic.args').read_text(); mounts=dict(s.split('=',1) for s in args.splitlines()[1::2])
project=json.loads((host/'antt-project.json').read_text())
assert project['name']=='RattleLinuxHost' and not set(project['mounts'])-mounts.keys()
paths=sorted((host/'src').glob('*.antt')); refs=set()
for fn in paths: refs.update(re.findall(r'^\s*(?:pub\s+)?from\s+([A-Za-z][\w]*)[.]',fn.read_text(),re.M))
assert len(paths)==10 and not refs-{'RattleLinuxHost','Prim'}-mounts.keys()
blob=b''.join(p.read_bytes()+b'\0' for p in paths)
h=hashlib.sha256(len(blob).to_bytes(8,'little')+blob).hexdigest()
assert h=='996689d165ce6f9887fa7342da641cf7a1fc118630f5ea941d5911a689754a8c'
new=orig+('RattleLinuxHost '+h+' '+' '.join(p.name for p in paths)+'\n').encode()
assert hashlib.sha256(new).hexdigest()=='7687711a4d6877d1e9086934145c6e92cda9b10fcd5c7fcdbdb13c5b9ca1f985'
P('logic.args').write_text(args+'--logic\nRattleLinuxHost='+str(host/'src')+'\n')
P('logic.hashes').write_bytes(new)
for name in ['core.rt','proof.rt','Lib.antt','mutant-add.rt','mutant-sign.rt','mutant-branch.rt','run_proof.sh']:
 shutil.copyfile(base/name,name)
print('42 libraries / 1759 files manifest and exact host source closure verified')
