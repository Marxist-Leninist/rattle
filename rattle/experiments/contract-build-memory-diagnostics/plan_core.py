"""Generate source-exact compiler argv; never executes compiler or installs packages."""
import pathlib,sys,json,hashlib,subprocess
base=pathlib.Path(sys.argv[1]).resolve()
out=pathlib.Path(sys.argv[2]).resolve()
src=base/'rattle-upstream/rattle/library/core'
repo=base/'rattle-upstream';logic=base/'translator-proof';r=base/'toolchain/rattle'
pin='3237c1496bb7566637d2bacf51c67d8c984d4e56'
assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==pin
assert not subprocess.check_output(['git','-C',str(repo),'status','--short','--untracked-files=no','--','rattle/library/core'],text=True).strip()
assert hashlib.sha256(r.read_bytes()).hexdigest()=='f33002fbf311d44a0c1d4df229dbcbed5bdb06e401a992fb12f615fdc35747e0'
tracked=subprocess.check_output(['git','-C',str(repo),'ls-files','rattle/library/core'],text=True).splitlines()
files=[repo/x for x in tracked if x.endswith(('.rt','.antt'))]
manifest={}
for p in files:
 if not p.is_file():raise ValueError(f'missing {p}')
 if p.is_symlink():assert repo in p.resolve().parents
 manifest[str(p.relative_to(repo))]=hashlib.sha256(p.read_bytes()).hexdigest()
spec=sorted(p for p in files if src/'specs' in p.parents)
proof=sorted(p for p in files if src/'proofs' in p.parents)
impl=[p for p in proof if p.name=='Impls.antt' and p.parent==src/'proofs' or src/'proofs/Impls' in p.parents]
def mappings(ps,kind,folder):
 a=[]
 for p in ps:
  if src/folder in p.parents:n=str(p.relative_to(src/folder))
  else:n='../'+str(p.relative_to(src))
  a.extend([kind,n+'='+str(p)])
 return a
root=str(src/'src/lib.rt')
baseargs=[str(r),'STEP','--threads','1','--crate-name','core','--library-crates','core']
common=['--checked-logic',str(logic/'checked'),'--logic-hashes',str(logic/'logic.hashes')]+(logic/'logic.args').read_text().splitlines()
def cmd(step,args):a=baseargs.copy();a[1]=step;return a+args
def target(s):return str(out/s)
contracts=cmd('contracts',common+['--max-type-depth','2','--untracked','--output',target('core.contracts')]+mappings(spec+impl,'--antt','specs')+[root])
theorem=cmd('theorem',common+['--max-type-depth','2','--sliced','--untracked','--contracts',target('core.contracts'),'--output',target('core.theorem')]+sum([['--unproved-module',x] for x in ('any-outline-unproved','mem-unproved','object-unproved','slice-disjoint-unproved')],[])+mappings(proof,'--antt','proofs')+[root])
cmds={'interface':cmd('interface',['--output',target('core.rti'),'--codegen-output',target('core.rtc'),root]),'contracts':contracts,'theorem_FULL_NOT_ADMITTED':theorem,'typing':cmd('typing',common+['--sliced','--output',target('core.typing'),target('core.theorem')]),'bodies':cmd('bodies',['--output',target('core.rtb'),'--export-output',target('core.rtg'),root]),'object':cmd('object',['-O3','--output',target('core.rto'),target('core.rtb')])}
print(json.dumps({'source_manifest':manifest,'commands':cmds,'no_execution':True,'scope':'full core upstream estimate not admissible; each phase separately gated'},indent=2))
