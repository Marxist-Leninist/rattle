from pathlib import Path
import hashlib
args=Path('logic.args').read_text().splitlines();lines=[];total=0
for opt,entry in zip(args[::2],args[1::2]):
 assert opt=='--logic';name,folder=entry.split('=',1);f=Path(folder);paths=sorted(p.relative_to(f).as_posix() for p in f.rglob('*.antt'));assert 'Lib.antt' in paths;content=b''.join((f/p).read_bytes()+b'\0' for p in paths);sha=hashlib.sha256(len(content).to_bytes(8,'little')+content).hexdigest();lines.append(name+' '+sha+' '+' '.join(paths));total+=len(paths)
Path('logic.hashes').write_text('\n'.join(lines)+'\n');print('logic manifest',len(lines),'libraries',total,'files',hashlib.sha256(Path('logic.hashes').read_bytes()).hexdigest())
