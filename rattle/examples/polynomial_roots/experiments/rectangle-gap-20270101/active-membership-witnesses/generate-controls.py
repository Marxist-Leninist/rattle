from pathlib import Path
import shutil
for name,clause,lemma in [('wrong-retired-id-preserved','other_forward','cut_forward'),('wrong-inserted-id-preexists','other_backward','insert_backward')]:
 p=Path(name);p.mkdir();shutil.copytree('src',p/'src');shutil.copytree('proofs',p/'proofs');shutil.copy2('Rattle.json',p/'Rattle.json')
 q=p/'src/main.rt';s=q.read_text();old='ensures '+clause+' {(q : ℕ) → (q ≡ result.0.1 → ⊥)';assert s.count(old)==1;q.write_text(s.replace(old,old.replace('→ ⊥','→ q ≡ result.0.1')))
 q=p/'proofs/MembershipFacts.antt';s=q.read_text();start=s.index('pub '+lemma+' :');end=s.index('\n',start);line=s[start:end];old='(q ≡ id → ⊥)';assert line.count(old)==1;q.write_text(s[:start]+line.replace(old,'(q ≡ id → q ≡ id)')+s[end:])
 n=Path('native-'+name);(n/'src').mkdir(parents=True);shutil.copy2('Rattle.json',n/'Rattle.json');s=Path('native-oracle/src/main.rt').read_text()
 s=s[:s.index('// Independent outer-loop oracle.')]+'''
fn has_id(ids:&Vec<u32>,q:u32)->bool {for j in 0..ids.len(){if ids[j]==q{return true;}}false}
#[test]
fn false_selected_id_should_not_be_preserved(){
 let starts=vec![0];let ends=vec![1];let lo=vec![10];let hi=vec![20];let events=vec![4294967296u128,8589934592u128];
 let (_, (ok,_,s,e,ids))=apply_resolved_membership(vec![],vec![],vec![],&events,&starts,&ends,&lo,&hi,0);
 assert_eq!(ok,1);
'''
 if clause=='other_forward':
  s+=''' let before=has_id(&ids,0);
 let (_, (ok,_,_,_,new_ids))=apply_resolved_membership(s,e,ids,&events,&starts,&ends,&lo,&hi,1);
 assert_eq!(ok,1);assert_eq!(before,has_id(&new_ids,0));
'''
 else:s+=''' assert_eq!(has_id(&vec![],0),has_id(&ids,0));
'''
 (n/'src/main.rt').write_text(s+'}\n')
