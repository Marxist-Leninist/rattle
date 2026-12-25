#!/usr/bin/env python3
"""Exact peer cubin parser + symbolic per-lane semantics, no GPU execution.
Usage: python3 verify.py CUBIN_DIR DISASSEMBLY_DIR
Disassembly must be official nvdisasm -ndf -hex output for each cubin.
"""
import hashlib,json,pathlib,re,struct,sys
MODES={
'rgpu_axpby_f32':'3487c71db563e7176b633321f8215b6144482b83177bdafe079727cefcbf1a2a',
'rgpu_mul_add_f32':'63ecca1350ee740c39e843e244c8059857d6bc6deda2c7d98ae78473d155c00f',
'rgpu_relu_axpby_f32':'22d8070f3e23d6d62d6f208bd8cfea8d418d69bbcb0639f6ff234e649ab6e970',
'rgpu_sqdiff_f32':'2960b9610a4597aa86b6821eaf84d4baa7e47974f4bed88e1f10753d1272aeb0'}
def need(c,m):
 if not c:raise ValueError(m)
def sha(x):return hashlib.sha256(x).hexdigest()
def elf_words(b):
 need(len(b)==2984 and b[:7]==b'\x7fELF\x02\x01\x01','ELF extent/class')
 e=struct.unpack_from('<HHIQQQIHHHHHH',b,16)
 typ,mach,version,entry,phoff,shoff,flags,ehsize,phsize,phnum,shsize,shnum,shstr=e
 need((typ,mach,version,entry,phoff,shoff,flags,ehsize,phsize,phnum,shsize,shnum,shstr)==(2,190,128,0,2816,2048,0x4b054b,64,56,3,64,12,1),'ELF known metadata')
 need(shoff+shnum*shsize<=len(b) and phoff+phnum*phsize==len(b),'table extent')
 sections=[struct.unpack_from('<IIQQQQIIQQ',b,shoff+i*shsize) for i in range(shnum)]
 for x in sections:need(x[4]+x[5]<=len(b),'section extent')
 st=sections[shstr];names=b[st[4]:st[4]+st[5]]
 def name(i):
  need(i<len(names) and b'\0' in names[i:],'section name');return names[i:].split(b'\0',1)[0]
 text=[x for x in sections if name(x[0])==b'.text.rgpu_tensor_f32']
 need(len(text)==1,'one text section')
 t=text[0];need(t[1]==1 and t[2]&4 and t[4]==1664 and t[5]==384 and t[8]==128,'text section bounds')
 return [struct.unpack_from('<QQ',b,t[4]+16*i) for i in range(24)]
def nv_rows(s):
 need('.text.rgpu_tensor_f32:' in s,'independent disassembler text label')
 tail=s.split('.text.rgpu_tensor_f32:',1)[1]
 # Two independent printed 64-bit hex words per exact 128-bit instruction.
 r=re.findall(r'/\*([0-9a-f]{4})\*/\s*(.*?)\s*/\* (0x[0-9a-f]{16}) \*/\s*\n\s*/\* (0x[0-9a-f]{16}) \*/',tail)
 need(len(r)==24,'all 24 disassembly slots')
 return [(int(off,16),op.strip().rstrip(';').strip(),int(lo,16),int(hi,16)) for off,op,lo,hi in r]
R=re.compile(r'R(\d+)$');C=re.compile(r'c\[0x0\]\[(0x[0-9a-f]+)\]$');M=re.compile(r'\[R(\d+)\]$')
def caddr(s):
 m=C.fullmatch(s);need(m is not None,'constant operand');return int(m[1],16)
def reg(s):
 m=R.fullmatch(s);need(m is not None and int(m[1])<256,'register operand');return int(m[1])
def pairarg(s):
 m=M.fullmatch(s);need(m is not None,'memory operand');return int(m[1])
def split(s):
 op,*r=s.strip().split(None,1);return op,[] if not r else [x.strip() for x in r[0].split(',')]
def decode(rows,words):
 need(len(words)==24 and len(rows)==24,'slot count')
 mapping={}
 for idx,(off,op,lo,hi) in enumerate(rows):
  need(off==16*idx and (lo,hi)==words[idx],'binary to printed disassembly binding')
  if (lo,hi) in mapping:need(mapping[lo,hi]==op,'same word same interpretation')
  mapping[lo,hi]=op
 return mapping
def abstract(program,block,thread,threads,n,bases):
 X,Z,A,B=('X',),('Z',),('A',),('B',)
 regs={};pred=None;events=[];exited=False
 constants={0x28:0x12345678,0:threads,0x160:bases['out'],0x168:bases['x'],0x170:bases['z'],0x178:A,0x17c:B,0x180:n}
 def get(s):
  if s.startswith('c['):return constants[caddr(s)]
  if s=='RZ':return ('+0',)
  if s.startswith('-R'):return ('neg',get(s[1:]))
  if s.startswith('R'):return regs[reg(s)]
  return int(s,0)
 def setr(s,v):regs[reg(s)]=v
 def wide(r):return regs[r]+(regs[r+1]<<32)
 for optext in program:
  if optext=='@P0 EXIT':
   need(pred is not None,'predicate initialized')
   if pred:exited=True;break
   continue
  op,a=split(optext)
  if op=='EXIT':exited=True;break
  elif op=='NOP':continue
  elif op=='MOV':setr(a[0],get(a[1]))
  elif op=='S2R':
   need(a[1] in ('SR_CTAID.X','SR_TID.X'),'special register');setr(a[0],block if a[1]=='SR_CTAID.X' else thread)
  elif op=='IMAD':setr(a[0],(get(a[1])*get(a[2])+get(a[3]))&0xffffffff)
  elif op=='ISETP.GE.U32.AND':
   need(a[0]=='P0' and a[1]=='PT' and a[4]=='PT','predicate gate form');pred=(get(a[2])>=get(a[3]))
  elif op=='IMAD.WIDE.U32':
   v=get(a[1])*get(a[2])+get(a[3]);need(0<=v<1<<64,'wide no wrap');d=reg(a[0]);regs[d]=v&0xffffffff;regs[d+1]=v>>32
  elif op=='LDG.E.SYS':
   p=wide(pairarg(a[1]));events.append(('load',p))
   # Symbolic value is address-relative: enforce exact source and index.
   i=block*threads+thread
   need(i<n,'inactive lane memory read')
   if p==bases['x']+4*i:v=X
   elif p==bases['z']+4*i:v=Z
   else:raise ValueError('unexpected input address')
   setr(a[0],v)
  elif op=='STG.E.SYS':
   p=wide(pairarg(a[0]));events.append(('store',p,get(a[1])))
  elif op=='FMUL':setr(a[0],('rn_mul',get(a[1]),get(a[2])))
  elif op=='FFMA':setr(a[0],('rn_fma',get(a[1]),get(a[2]),get(a[3])))
  elif op=='FADD':setr(a[0],('rn_add',get(a[1]),get(a[2])))
  elif op=='FMNMX':
   need(a[1]=='RZ' and a[3]=='!PT','finite max form');setr(a[0],('finite_max',get(a[1]),get(a[2])))
  else:raise ValueError('unexpected reachable '+op)
 need(exited,'terminal EXIT')
 return events
def expected(mode,i,n,bases):
 if i>=n:return []
 X,Z,A,B=('X',),('Z',),('A',),('B',)
 blend=('rn_fma',Z,B,('rn_mul',X,A));d=('rn_add',X,('neg',Z))
 val={'rgpu_axpby_f32':blend,'rgpu_mul_add_f32':('rn_mul',('rn_fma',X,Z,B),A),
      'rgpu_relu_axpby_f32':('finite_max',('+0',),blend),
      'rgpu_sqdiff_f32':('rn_fma',('rn_mul',d,d),A,B)}[mode]
 return [('load',bases['x']+4*i),('load',bases['z']+4*i),('store',bases['out']+4*i,val)]
def check(program,mode,b,t,T,n,base):
 got=abstract(program,b,t,T,n,base);need(got==expected(mode,b*T+t,n,base),'lane trace mismatch');return got
def main(cbd,dis):
 allmaps={};sets={};total=0;warps=0;bitmut=0;semantic=0;report=[]
 for mode,pin in MODES.items():
  b=(cbd/(mode+'.cubin')).read_bytes();need(sha(b)==pin,'exact original cubin pin')
  words=elf_words(b);d=(dis/(mode+'.txt')).read_bytes();rows=nv_rows(d.decode())
  mp=decode(rows,words)
  for k,v in mp.items():
   if k in allmaps:need(allmaps[k]==v,'same exact encoding across modes')
   allmaps[k]=v
  sets[mode]=(words,rows)
  report.append(dict(mode=mode,cubin_sha256=pin,disassembly_sha256=sha(d),slots=[dict(slot=i,low=f'{lo:016x}',high=f'{hi:016x}',op=op) for i,(off,op,lo,hi) in enumerate(rows)]))
 for mode,(words,rows) in sets.items():
  prog=[allmaps[w] for w in words];base={'x':0xffffffe0,'z':0x400000020,'out':0x800000040}
  # Complete bounded warp enumeration over small grids, plus maximum-grid boundary lanes.
  for T in (32,64,128,1024):
   for Bc in (1,2,3):
    for n in sorted({1,min(T-1,Bc*T),min(T,Bc*T),min(T+1,Bc*T),Bc*T-1,Bc*T}):
     for b in range(Bc):
      for w in range(T//32):
       observed=0
       for lane in range(32):
        t=32*w+lane;i=b*T+t;got=check(prog,mode,b,t,T,n,base);total+=1
        if got:observed|=1<<lane
       expected_mask=sum(1<<j for j in range(32) if b*T+32*w+j<n)
       need(observed==expected_mask,'warp active-mask formula');warps+=1
  Bc,T=65535,1024
  for n in (1,Bc*T-1,Bc*T):
   for b in (0,1,Bc-1):
    for t in (0,1,31,32,T-1):
     check(prog,mode,b,t,T,n,base);total+=1
  # Exact profile validators reject single-bit mutations even apart from ELF SHA.
  for i,w in enumerate(words):
   for bit in range(128):
    mutated=(w[0]^(1<<bit),w[1]) if bit<64 else (w[0],w[1]^(1<<(bit-64)))
    bad=words.copy();bad[i]=mutated
    try:decode(rows,bad)
    except ValueError:bitmut+=1
    else:raise ValueError('exact profile accepted bit mutant')
  # Semantic controls change existing recognized instruction to another one,
  # bypassing fingerprint solely in this isolated simulated test. Both cases must fail.
  candidates=[(5,'EXIT'),(5,'NOP'),(7,prog[8]),(8,prog[7])]
  for slot,repl in candidates:
   alt=prog.copy();alt[slot]=repl
   try:
    check(alt,mode,0,0,32,1,base);check(alt,mode,0,1,32,1,base)
   except (ValueError,KeyError,TypeError):semantic+=1
   else:raise ValueError('semantic mutant unexpectedly accepted '+str((mode,slot,repl)))
 result=dict(scope='conditional finite lane/address and symbolic arithmetic dependency trace; independent NVIDIA disassembly not hardware semantics proof; FP exact rounding separate; no implicit allocation/schedule claims',modes=report,distinct_words=len(allmaps),lane_cases=total,complete_warps=warps,exact_profile_single_bit_mutants_rejected=bitmut,semantic_wrong_controls_rejected=semantic)
 print(json.dumps(result,indent=2))
if __name__=='__main__':main(pathlib.Path(sys.argv[1]),pathlib.Path(sys.argv[2]))
