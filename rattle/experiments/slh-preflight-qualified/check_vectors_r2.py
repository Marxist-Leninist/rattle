import ctypes as C,hashlib,json,math,pathlib as P,collections,sys,time
# The upstream helper imports all keygen/signing vectors at module scope.
# Only the signature verifier is exercised here; the unused test driver is not loaded.
# The actual pinned fips205.py algorithm code is unchanged.
import types
stub=types.ModuleType('test_slhdsa')
def unused_test_driver(*args,**kwargs):raise RuntimeError('unused upstream driver called')
stub.test_slhdsa=unused_test_driver
sys.modules['test_slhdsa']=stub
from fips205 import SLH_DSA
root=P.Path(__import__('os').environ['NIST_VECTOR_DIR'])
def sha(p):return hashlib.sha256(P.Path(p).read_bytes()).hexdigest()
assert sha(root/'nist-prompt.json')=='42c00dcb860901b310ab6b3b3e25c6cb18d473306cb6a173a8675e93c88245ad'
assert sha(root/'nist-expected.json')=='f7a5744806df55bd603fbefc637f438756246f963cd5160c5596ec3c7919d3fe'
assert sha('fips205.py')=='36972b598e3aa0e05e940ec9491b7059c0a4a130cb49b961e114cb851977368c'
assert sha('test_slhdsa.py')=='40f7991c152de80c5b1d739647378e78e441cf7ee42e82f5276b8d11d36db1c2'
lib=C.CDLL(str(P.Path('librattle_slh.so').resolve()));gate=lib.slh_preflight;gate.argtypes=[C.c_uint64]*5;gate.restype=C.c_uint64
# Derived sizes via FIPS205 independent parameter formula, not Rattle switch.
param=[(16,63,7,12,14),(16,66,22,6,33),(24,63,7,14,17),(24,66,22,8,33),(32,64,8,14,22),(32,68,17,9,35)]
variants=['128s','128f','192s','192f','256s','256f']
sizes=[]
for n,h,d,a,k in param:
 l1=math.ceil(8*n/4);l2=math.floor(math.log(l1*15,16))+1;length=n*(1+k*(a+1)+h+d*(l1+l2));sizes.append((2*n,length))
def decision(f,v,pk,sig,ctx):
 return f in (0,1) and 0<=v<6 and (pk,sig)==sizes[v] and ctx<=255
num=0
for f in (0,1,2,2**64-1):
 for v in (0,1,2,3,4,5,6,2**64-1):
  for pk in (0,31,32,33,47,48,49,63,64,65,2**64-1):
   for sig in sorted({0,2**64-1,*[x+d for _,x in sizes for d in(-1,0,1)]}):
    for ctx in (0,1,254,255,256,2**64-1):
     assert gate(f,v,pk,sig,ctx)==int(decision(f,v,pk,sig,ctx));num+=1
p=json.load(open(root/'nist-prompt.json'));e=json.load(open(root/'nist-expected.json'))
assert p['algorithm']=='SLH-DSA' and p['revision']=='FIPS205' and p['mode']=='sigVer'
expected={(g['tgId'],t['tcId']):t['testPassed'] for g in e['testGroups'] for t in g['tests']}
count=0;badlen=0;gatepass=0;outcomes=collections.Counter();mismatch=[];tested=collections.Counter()
for g in p['testGroups']:
 name=g['parameterSet'];_,_,fam,var=name.split('-');f=['SHA2','SHAKE'].index(fam);v=variants.index(var);alg=SLH_DSA(name)
 for t in g['tests']:
  k=(g['tgId'],t['tcId']);want=expected.pop(k);pk=bytes.fromhex(t['pk']);sig=bytes.fromhex(t['signature']);ctx=bytes.fromhex(t.get('context',''));msg=bytes.fromhex(t['message'])
  assert gate(f,v,len(pk),len(sig),len(ctx))==int(decision(f,v,len(pk),len(sig),len(ctx)))
  admitted=gate(f,v,len(pk),len(sig),len(ctx))==1;gatepass+=admitted;count+=1
  # Unconditionally reject malformed public framing; no crypto verification for malformed.
  for dpk,dsig,dctx in ((-1,0,0),(1,0,0),(0,-1,0),(0,1,0),(0,0,256-len(ctx))):
   if admitted:
    assert gate(f,v,len(pk)+dpk,len(sig)+dsig,len(ctx)+dctx)==0;badlen+=1
  if not admitted:got=False
  elif g['signatureInterface']=='internal':got=alg.slh_verify_internal(msg,sig,pk)
  elif g.get('preHash')=='preHash':got=alg.hash_slh_verify(msg,sig,ctx,t['hashAlg'],pk)
  else:got=alg.slh_verify(msg,sig,ctx,pk)
  tested[name]+=1
  if got is None:outcomes['unsupported']+=1;mismatch.append([*k,name,'unsupported',want])
  elif bool(got)!=want:outcomes['mismatch']+=1;mismatch.append([*k,name,bool(got),want])
  else:outcomes['matched_true' if want else 'matched_false']+=1
 print(json.dumps({'group':g['tgId'],'parameter':name,'cumulative':dict(outcomes)},sort_keys=True),flush=True)
assert not expected
print(json.dumps({'done':True,'size_oracle_cases':num,'nist_cases':count,'preflight_accepted':gatepass,'mutated_length_rejected':badlen,'verify_outcomes':dict(outcomes),'mismatch':mismatch,'per_parameter':dict(tested),'native_sha':sha('librattle_slh.so')},sort_keys=True),flush=True)
