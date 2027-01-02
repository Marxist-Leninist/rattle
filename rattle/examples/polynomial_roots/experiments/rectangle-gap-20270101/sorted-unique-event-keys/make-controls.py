from pathlib import Path
import shutil
p=Path(__file__).resolve().parent
for name,a,b in [
 ('wrong-phase-residue','(1 - (i % 2)) * 4294967296','(i % 2) * 4294967296'),
 ('wrong-duplicate-event','events.push(s);events.push(e);','events.push(s);events.push(s);')]:
 q=p/name
 q.mkdir()
 shutil.copy2(p/'Rattle.json',q/'Rattle.json')
 shutil.copytree(p/'src',q/'src')
 shutil.copytree(p/'proofs',q/'proofs')
 t=q/('proofs/Lib.antt' if 'phase' in name else 'src/main.rt')
 s=t.read_text();assert s.count(a)==1;t.write_text(s.replace(a,b))
q=p/'native-wrong-duplicate'
q.mkdir();shutil.copy2(p/'Rattle.json',q/'Rattle.json');shutil.copytree(p/'native-oracle/src',q/'src')
t=q/'src/main.rt';a='events.push(s);events.push(e);';s=t.read_text();assert s.count(a)==1;t.write_text(s.replace(a,'events.push(s);events.push(s);'))
