"""Independent big-endian frame oracle, exact arbitrary precision integer arithmetic."""
import itertools,json,pathlib,random,struct,sys,subprocess,hashlib
D=pathlib.Path(__file__).resolve().parent
MAX=2**64-1
MAX_ROWS=2**20
MAX_WIDTH=2**16
def frame(mode,*args):
 assert len(args)==7
 return struct.pack('>B7Q',mode,*args)
def flat_frame(row,col,rows,width):
 return frame(0,row,col,rows,width,0,0,0)
def oracle(f):
 if len(f)!=57:return MAX
 mode,a,b,c,d,e,g,h=struct.unpack('>B7Q',f)
 if mode==0:
  if (e,g,h)!=(0,0,0):return MAX
  row,col,rows,width=a,b,c,d
 elif mode==1:
  start,end,pos,row,rows,col,width=a,b,c,d,e,g,h
  if not 0<=start<=pos<end<=rows:return MAX
 else:return MAX
 if not 0<=row<rows<=MAX_ROWS or not 0<=col<width<=MAX_WIDTH:return MAX
 result=row*width+col
 assert 0<=result<rows*width<=2**36
 return result

def cases():
 rng=random.Random(834211)
 for rows,w in itertools.product((1,2,15,65536,MAX_ROWS),(1,2,13,65535,MAX_WIDTH)):
  for row,col in itertools.product((0,rows-1),(0,w-1)):
   yield 'flat-boundary',flat_frame(row,col,rows,w)
   yield 'segment-boundary',frame(1,0,rows,rows-1,row,rows,col,w)
 for _ in range(512):
  rows=rng.randint(1,MAX_ROWS);w=rng.randint(1,MAX_WIDTH)
  row=rng.randrange(rows);col=rng.randrange(w)
  f=flat_frame(row,col,rows,w)
  yield 'flat-random',f
  args=[row,col,rows,w,0,0,0]
  replacements=(rows,w,MAX_ROWS+1,MAX_WIDTH+1,1,1,1)
  field=rng.randrange(7);args[field]=replacements[field]
  yield 'flat-one-field-invalid',frame(0,*args)
  n=rng.randint(1,MAX_ROWS); start=rng.randrange(n);end=rng.randint(start+1,n);pos=rng.randrange(start,end)
  source=rng.randrange(n);w=rng.randint(1,MAX_WIDTH);col=rng.randrange(w)
  f=frame(1,start,end,pos,source,n,col,w)
  yield 'segment-random',f
  args=[start,end,pos,source,n,col,w]
  replacements=(pos+1,pos,end,n,MAX_ROWS+1,w,MAX_WIDTH+1)
  field=rng.randrange(7);args[field]=replacements[field]
  yield 'segment-one-field-invalid',frame(1,*args)
 # All fields exact upper-bound failure, zero shapes, empty segments, invalid mode.
 for mode in (0,1):
  baseline=[0,0,1,1,0,0,0] if mode==0 else [0,1,0,0,1,0,1]
  v=frame(mode,*baseline)
  for i in range(7):
   for bad in (2**32,MAX):
    args=baseline.copy();args[i]=bad
    yield 'u64-high-invalid',frame(mode,*args)
  for i in range(len(v)):
   yield 'truncation',v[:i]
  for tail in (b'\x00',b'\xff',b'\x00\xff'):
   yield 'trailing',v+tail
  for invalid in (2,3,255):
   yield 'bad-mode',frame(invalid,*baseline)
 for f in (flat_frame(0,0,0,1),flat_frame(0,0,1,0),frame(1,0,0,0,0,1,0,1)):
  yield 'empty-shape-or-segment',f
 for _ in range(128):yield 'random-invalid-byte-frame',rng.randbytes(57)

def run(exe=None):
 counts={}; seen=set();h=hashlib.sha256();max_good=0;wrong_add=0
 with (D/'external-records.jsonl').open('w') if exe else open('/dev/null','w') as log:
  for kind,f in cases():
   v=oracle(f)
   if kind in ('flat-boundary','segment-boundary','flat-random','segment-random'):
    assert v!=MAX;max_good=max(max_good,v);wrong_add+=1
   else: assert v==MAX,(kind,f,v)
   if exe:
    r=subprocess.run([exe],input=f,capture_output=True,timeout=2)
    assert r.returncode==0 and not r.stderr and r.stdout==struct.pack('<Q',v),(kind,f,v,r)
   counts[kind]=counts.get(kind,0)+1;seen.add(v)
   line=json.dumps(dict(kind=kind,input_hex=f.hex(),output_hex=struct.pack('<Q',v).hex()),sort_keys=True)+'\n'
   log.write(line);h.update(line.encode())
 out=dict(counts=counts,total=sum(counts.values()),distinct_outputs=len(seen),maximum_valid_offset=max_good,wrong_add_discriminating_cases=wrong_add,oracle_records_sha256=h.hexdigest(),native_executed=bool(exe),scope='Local flat and segment address arithmetic only; no CSR global validation, pointer ownership, FP32 or GPU.')
 if exe:
  out.update(executable_sha256=hashlib.sha256(pathlib.Path(exe).read_bytes()).hexdigest(),mismatches=0)
  (D/'external-result.json').write_text(json.dumps(out,indent=2)+'\n')
 print(json.dumps(out))
if __name__=='__main__':
 run(sys.argv[1] if len(sys.argv)>1 else None)
