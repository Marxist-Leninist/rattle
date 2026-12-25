import pathlib,hashlib,json
P=pathlib.Path;up=P('../rattle-logic-pinned').resolve();base=up/'rattle/logic/linux/table';dst=P('table/src');dst.mkdir(parents=True,exist_ok=True);children={}
for line in (base/'model.lock').read_text().splitlines():
 expected,path=line.split('  ',1);text=(up/'x86-model'/path).read_text()
 if text.startswith('-- Copyright '):
  lines=text.split('\n')
  for i,x in enumerate(lines):
   if x.startswith(('-- SPDX-License-Identifier: ','-- Modified by ')):text='\n'.join(lines[i+1:]);break
   if not x.startswith('--'):break
 assert hashlib.sha256(text.encode()).hexdigest()==expected,path
 for old in ['X86','X86User']:
  parts=text.split(old+'.');out=[parts[0]]
  for a,b in zip(parts,parts[1:]):out.extend([('RattleCallTable' if b[:1].isupper() and not (a[-1:].isalnum() or a.endswith('_')) else old)+'.'+b])
  text=''.join(out)
 module=path.split('/',3)[3];p=dst/module;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(text)
 parent=dst
 for part in module.removesuffix('.antt').split('/'):
  children.setdefault(parent,{})['pub mod '+part+'\n']=None;parent=parent/part
for parent,lines in children.items():
 if not P(str(parent)+'.antt').exists():(parent/'Lib.antt').write_text(''.join(lines))
print('Call table source lock verified',len((base/'model.lock').read_text().splitlines()))
paths=[('std','antt/lib/src'),('native','antt/lib/native/src'),('collections','antt/port/collections/src'),('seplogic','antt/port/seplogic/src')]
for n,p in [('RattleIntegers','semantics/integers'),('RattleTrees','semantics/trees'),('RattleIeee','semantics/ieee'),('RattleLanguage','semantics/language'),('RattleTypeCheck','guarantees/typecheck'),('RattleMemory','semantics/memory'),('RattleDenotation','semantics/denotation'),('RattleMachine','semantics/machine'),('RattleGuarantees','guarantees'),('RattleLinuxInputs','linux/inputs'),('RattleAssembly','assembly'),('RattleRoutines','routines')]:paths.append((n,'rattle/logic/'+p+'/src'))
paths.append(('RattleCallTable',str(dst.resolve())))
for n,p in [('RattleLinux','linux/calls'),('RattleAssertions','assertions'),('RattleTriples','triples'),('RattleOwnership','ownership'),('RattleSpecs','specs'),('RattleLinuxSignatures','linux/signatures'),('RattleDescriptions','descriptions'),('RattleGenerated','generated'),('RattleSep','sep'),('RattleTypes','types'),('RattleContracts','contracts'),('RattleStatements','statements'),('RattleCoroutines','coroutines'),('RattleTyping','typing'),('RattleFutures','futures'),('RattleGlue','glue')]:paths.append((n,'rattle/logic/'+p+'/src'))
paths += [('reals','antt/lib/reals/src'),('RattleFloats','rattle/logic/floats/src'),('RattleForeign','rattle/logic/foreign/src'),('RattleSwapping','rattle/logic/swapping/src'),('text','antt/lib/native-text/src'),('RattleChecker','rattle/logic/checker/src'),('RattleLinuxDescriptors','rattle/logic/linux/descriptors/src'),('RattleReordering','rattle/logic/reordering/src')]
args=[]
for n,p in paths:
 q=(up/p).resolve();assert q.is_dir(),q;args.extend(['--logic',n+'='+str(q)])
P('logic.args').write_text('\n'.join(args)+'\n')
