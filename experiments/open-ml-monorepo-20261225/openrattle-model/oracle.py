import ctypes as C, pathlib,hashlib,re,ast,struct,random,json,base64
P=pathlib.Path('.');raw=P.joinpath('weights.h').read_bytes();assert hashlib.sha256(raw).hexdigest()=='e125e43fc82543c2b2f8f9f7362b2162ba2c9552c26816144e320ba9e8f6168b';s=raw.decode();VOC=ast.literal_eval(re.search(r'scagi_vocab\[\]\s*=\s*(".*?")',s).group(1)).encode();E,W,O,B=([int(x) for x in re.search(r'scagi_'+k+r'\[\d+\]\s*=\s*\{([^}]+)\}',s).group(1).split(',')] for k in 'EWOB')
lib=C.CDLL(str(P.resolve()/'reference.so'));I8=C.c_int8;I32=C.c_int32;U32=C.c_uint32;class_model=I8*64;Log=I32*44
lib.scagi_reset.argtypes=[C.POINTER(I8)];lib.scagi_step.argtypes=[C.POINTER(I8),C.c_char,C.POINTER(I32)];lib.scagi_pick.argtypes=[C.POINTER(I32)];lib.scagi_pick.restype=C.c_char;lib.scagi_sample.argtypes=[C.POINTER(I32),C.POINTER(U32)];lib.scagi_sample.restype=C.c_char

def trunc(a,b):return (-1 if a<0 else 1)*(abs(a)//b)
def step(h,ch):
 ch=ch+32 if 65<=ch<=90 else ch;x=VOC.find(bytes([ch]));x=max(0,x)
 a=[127*E[x*64+j]+sum(w*h0 for w,h0 in zip(W[j*64:j*64+64],h)) for j in range(64)]
 nxt=[trunc(127*v,8128+abs(v)) for v in a]
 l=[127*B[j]+sum(w*h0 for w,h0 in zip(O[j*64:j*64+64],nxt)) for j in range(44)]
 return nxt,l

def sample(l,seed):
 ids=sorted(range(44),key=lambda i:(-l[i],i))[:6];ws=[]
 for i in ids:
  b,f=divmod(l[ids[0]]-l[i],5634);ws.append(max(1,((2048-f*1024//5634)>>b) if b<11 else 1))
 x=seed or 1;x^=(x<<13)&0xffffffff;x^=x>>17;x^=(x<<5)&0xffffffff;x&=0xffffffff;z=x%sum(ws)
 for i,w in zip(ids,ws):
  if z<w:return VOC[i],x
  z-=w
 raise AssertionError

def run(req,wrong=False):
 if not 5<=len(req)<=261 or req[0]>2:return b'\x01',0
 mode=req[0];seed=int.from_bytes(req[1:5],'little');cs=U32(seed);h=[0]*64;cm=class_model();cl=Log();lib.scagi_reset(cm);a=bytearray([0]);n=0
 for ch in req[5:] or b' ':
  h,l=step(h,ch);lib.scagi_step(cm,bytes([ch]),cl);assert list(cm)==h and list(cl)==l
  a.extend(bytes([ch]));a.extend(bytes(v&255 for v in h));a.extend(struct.pack('<44i',*l));n+=1
 if mode:
  for i in range(80):
   if mode==1:ch=VOC[max(range(44),key=lambda j:l[j])];cc=lib.scagi_pick(cl)
   else:ch,seed=sample(l,seed);cc=lib.scagi_sample(cl,C.byref(cs));assert cs.value==seed
   assert cc==bytes([ch]);h,l=step(h,ch);lib.scagi_step(cm,cc,cl);assert list(cm)==h and list(cl)==l
   a.extend(bytes([ch]));a.extend(bytes(v&255 for v in h));a.extend(struct.pack('<44i',*l));n+=1
 return bytes(a),n
r=random.Random(251225);cases=[]
def req(mode,seed,p):return bytes([mode])+seed.to_bytes(4,'little')+p
for i in range(256):cases.append(req(0,0,bytes([i])))
for n in [0,1,2,7,31,64,127,255,256]:cases.append(req(0,0,bytes(r.randrange(256) for _ in range(n))))
for p in [b'',b'Once upon a time',b'THE HISTORY OF',b'hello world',b'\x00\xff\x80',b'0123456789',b'why?',b'in the beginning',b'...\n',b'Z'+bytes(range(32)),b'the quick brown fox',b'\xff'*80]:
 cases.extend([req(1,0,p),req(2,0,p),req(2,0xffffffff,p)])
cases.extend([b'\x01',req(3,0,b'x'),req(0,0,b'x'*257),b'\x00'*4]);out=[];steps=0;wrong=0
for q in cases:
 a,n=run(q);steps+=n;out.append({'request':base64.b64encode(q).decode(),'answer':base64.b64encode(a).decode(),'steps':n});
 if n:
  bad=bytearray(a);bad[2]^=1;assert bytes(bad)!=a;wrong+=1
P.joinpath('fixtures.json').write_text(json.dumps(out,separators=(',',':'))+'\n');print(json.dumps({'requests':len(cases),'steps':steps,'state_words':steps*64,'logit_words':steps*44,'generated_tokens':36*80,'incorrect_byte_controls':wrong,'fixture_sha256':hashlib.sha256(P.joinpath('fixtures.json').read_bytes()).hexdigest()}))
