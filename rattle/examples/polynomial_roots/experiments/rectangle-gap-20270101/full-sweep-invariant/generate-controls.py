"""Generate three false-implementation/contract controls and matching native counterexamples."""
from pathlib import Path
import shutil

CONTROLS = ['wrong-touch-reject', 'wrong-phase-tie', 'wrong-disjoint-claim']

for name in CONTROLS:
 p = Path(name)
 if p.exists():
  shutil.rmtree(p)
 p.mkdir()
 shutil.copytree('src', p / 'src')
 shutil.copytree('proofs', p / 'proofs')
 shutil.copy2('Rattle.json', p / 'Rattle.json')
 q = p / 'src/main.rt'
 s = q.read_text()
 if name == 'wrong-touch-reject':
  old = 'if i>0 && read_rank(&e,i-1)>lo {return (0,i-1,s,e);}'
  new = 'if i>0 && read_rank(&e,i-1)>=lo {return (0,i-1,s,e);}'
 elif name == 'wrong-phase-tie':
  old = '(encode(x0,1,id),encode(x1,0,id))'
  new = '(encode(x0,0,id),encode(x1,1,id))'
 else:
  old = 'ensures disjoint {result.0 ≡ 1 →'
  new = 'ensures disjoint {result.0 ≤ 1 →'
 assert s.count(old) == 1, f'expected unique needle for {name}'
 s = s.replace(old, new)
 q.write_text(s)

 n = Path('native-' + name)
 if n.exists():
  shutil.rmtree(n)
 (n / 'src').mkdir(parents=True)
 shutil.copy2('Rattle.json', n / 'Rattle.json')
 if name == 'wrong-touch-reject':
  test_code = '''
#[test]
fn counterexample_touching_y_must_be_disjoint() {
 let x0=vec![0,0]; let x1=vec![2,2];
 let y0=vec![0,1]; let y1=vec![1,2];
 let (ok,_,_)=sweep_disjoint(&x0,&x1,&y0,&y1);
 assert_eq!(ok,1);
}
'''
 elif name == 'wrong-phase-tie':
  test_code = '''
#[test]
fn counterexample_touching_x_must_be_disjoint() {
 let x0=vec![0,1]; let x1=vec![1,2];
 let y0=vec![0,0]; let y1=vec![2,2];
 let (ok,_,_)=sweep_disjoint(&x0,&x1,&y0,&y1);
 assert_eq!(ok,1);
}
'''
 else:
  test_code = '''
#[test]
fn counterexample_overlap_contradicts_unconditional_disjoint() {
 let x0=vec![0,1]; let x1=vec![3,4];
 let y0=vec![0,1]; let y1=vec![3,4];
 let (ok,_,_)=sweep_disjoint(&x0,&x1,&y0,&y1);
 assert!(ok<=1);
 assert!(x1[0]<=x0[1] || x1[1]<=x0[0] || y1[0]<=y0[1] || y1[1]<=y0[0]);
}
'''
 (n / 'src/main.rt').write_text(s + test_code)
