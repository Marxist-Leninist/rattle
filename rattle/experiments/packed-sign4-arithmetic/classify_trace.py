"""Classify actual traced PCs via matching ELF disassembly; retain unresolved counts."""
import collections,pathlib,re,subprocess,sys,json
p=pathlib.Path(__file__).resolve().parent
cache={}
def disasm(name):
 if name in cache:return cache[name]
 if name=='UNKNOWN' or not (p/name).is_file():cache[name]={};return {}
 output=subprocess.check_output(['objdump','-d','--no-show-raw-insn',str(p/name)],text=True)
 d={}
 for line in output.splitlines():
    m=re.match(r'^\s*([0-9a-f]+):\s+([a-zA-Z0-9_.]+)\s*(.*)$',line)
    if m:d[int(m[1],16)]=(m[2].lower(),m[3])
 cache[name]=d;return d
def classify(m,args):
 if m.startswith(('j','call','ret','loop')):return 'control'
 if m.startswith(('push','pop','leave','enter')):return 'stack'
 if m.startswith(('mul','imul','div','idiv','vpmul','vmul','vdiv','pmul')):return 'multiply_divide'
 if m.startswith(('add','sub','inc','dec','lea','adc','sbb','vadd','vsub','vpadd','vpsub','padd','psub')):return 'add_sub_address'
 if m.startswith(('and','or','xor','not','neg','sh','sar','sal','rol','ror','bt','vpxor','vpand','vpor','vpsh','vpsll','vpsrl','vpsra','vand','vor','vxor','vpternlog','pxor','pand','por','psh','psll','psrl','psra')):return 'bitwise_shift'
 if m.startswith(('vpmovzx','vpmovsx','pmovzx','pmovsx','vcvt','cvt','vpmov')):return 'width_convert'
 if m.startswith(('vextract','vinsert','vpunpck','vpack','vperm','vshuf','vpblend','vpbroadcast','punpck','pack','shuf','broadcast')):return 'vector_shuffle'
 if m.startswith(('cmp','test','set','cmov','vpcmp','vptest','pcmp')):return 'compare_select'
 if m.startswith(('mov','vmov','kmov','pmov','vpmov','xchg')):
    if '(' in args:return 'memory_move'
    return 'register_move'
 return 'other'
counts=collections.defaultdict(collections.Counter);totals={}
for line in open(sys.argv[1]):
 if line.startswith('PC '):
    _,name,n,mod,addr,h=line.split();h=int(h);key=(name,int(n));ins=disasm(mod).get(int(addr,16))
    counts[key]['unknown' if ins is None else classify(*ins)]+=h
    if ins is not None:
       m,operand=ins
       if '(' in operand and not m.startswith(('lea','nop','call','jmp')):
           # AT&T destination follows final comma, allow memory subexpressions.
           depth=0;parts=[];start=0
           for i,c in enumerate(operand):
             if c=='(':depth+=1
             if c==')':depth-=1
             if c==',' and depth==0:parts.append(operand[start:i]);start=i+1
           parts.append(operand[start:])
           if '(' in parts[-1] and m.startswith(('mov','vmov','pmov','vpmov','kmov')):counts[key]['memory_store_operands']+=h
           elif '(' in parts[-1] and not m.startswith(('cmp','test','vpcmp','vptest')):counts[key]['memory_load_operands']+=h;counts[key]['memory_store_operands']+=h
           else:counts[key]['memory_load_operands']+=h
 elif 'bracket_dynamic_instructions=' in line:
    m=re.match(r'(\S+) n=(\d+) bracket_dynamic_instructions=(\d+)',line);totals[(m[1],int(m[2]))]=int(m[3])
rows=[]
for key,c in sorted(counts.items()):
 assert sum(v for k,v in c.items() if not k.startswith('memory_') or k=='memory_move')==totals[key]
 rows.append(dict(arm=key[0],n=key[1],total=totals[key],classes=dict(c)))
print(json.dumps(rows,indent=2))
