"""Generate the two false-contract controls and matching native counterexamples."""
from pathlib import Path
import shutil
for name in ['wrong-self-unique','wrong-start-absent']:
 p=Path(name);p.mkdir();shutil.copytree('src',p/'src');shutil.copytree('proofs',p/'proofs');shutil.copy2('Rattle.json',p/'Rattle.json')
 q=p/'src/main.rt';s=q.read_text()
 if name=='wrong-self-unique':
  old='ensures unique_ids {(j k : ℕ) → j < k';new='ensures unique_ids {(j k : ℕ) → j ≤ k';assert s.count(old)==1;s=s.replace(old,new)
  q2=p/'proofs/BindingFacts.antt';t=q2.read_text();old='→ (a b : ℕ) → a < b → b < length ids → get_or ids a 0 ≡ get_or ids b 0 → ⊥';assert t.count(old)==1;q2.write_text(t.replace(old,old.replace('a < b','a ≤ b')))
 else:
  old='ensures end_absent {result.0.2 ≡ 0';new='ensures end_absent {result.0.2 ≡ 1';assert s.count(old)==1;s=s.replace(old,new)
 q.write_text(s)
 n=Path('native-'+name);(n/'src').mkdir(parents=True);shutil.copy2('Rattle.json',n/'Rattle.json')
 native=Path('native-oracle/src/main.rt').read_text();marker='#[test]\nfn duplicate_start_source_refused_and_release_reinserted()';a=native.index(marker)
 line='fn key_oracle(x:u32,phase:u8,id:u32)->u128 {((x as u128)*2+phase as u128)*4294967296+id as u128}\n'
 control=native[:native.index('// Independent outer-loop oracle.')]+line+native[a:]
 needle='assert_eq!(ok,1);assert_eq!(ids,vec![id as u32]);';assert control.count(needle)==2
 replacement=needle+('assert!(ids[0]!=ids[0]);' if name=='wrong-self-unique' else 'assert!(ids[0]!=id as u32);')
 (n/'src/main.rt').write_text(control.replace(needle,replacement,1))
