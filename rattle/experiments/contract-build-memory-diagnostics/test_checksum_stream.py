from checksum_stream import Stream,publish_payload,verify_payload,LIMIT
import tempfile,pathlib,random,struct
# Distinct whole-buffer expression, integer modulo instead of stream state.
M=2**64
def ref(payload):
    def group_mix(a,b):
        w=(b*int('d6b14c937e25a8f7',16))%M
        z=a^w
        return (((z*(2**29))%M+z//2**35)*int('8f3ad52c69e41b7d',16))%M
    lanes=[int('8f3ad52c69e41b7d',16)]*4
    padded=payload+b'\0'*(32-len(payload)%32)
    for block in struct.iter_unpack('<QQQQ',padded):
        lanes=[group_mix(a,b) for a,b in zip(lanes,block)]
    acc=len(payload)
    for x in lanes:acc=group_mix(acc,x)
    return struct.pack('<Q',acc)
rng=random.Random(874)
cases=0
for n in list(range(128))+[255,256,257,1023,1024,1025,4095,4096,4097,10001]:
    p=rng.randbytes(n);expected=ref(p)
    for chunk in (1,7,16,31,32,33,63,64,97,512,65536):
        s=Stream()
        for i in range(0,n,chunk):s.update(p[i:i+chunk])
        assert s.finish()==expected;cases+=1
bad=0
def reject(f):
    global bad
    try:f()
    except (ValueError,FileExistsError):bad+=1;return
    raise AssertionError('accepted malformed')
with tempfile.TemporaryDirectory() as d:
    root=pathlib.Path(d);p=rng.randbytes(9999);dest=root/'valid'
    publish_payload(dest,[p[:31],p[31:64],p[64:]],len(p))
    assert dest.read_bytes()==p+ref(p);assert verify_payload(dest,len(p))==len(p)
    reject(lambda:publish_payload(dest,[b'x'],1))
    assert dest.read_bytes()==p+ref(p)
    reject(lambda:publish_payload(root/'short',[p],len(p)+1))
    reject(lambda:publish_payload(root/'long',[p],len(p)-1))
    assert not (root/'short').exists() and not(root/'long').exists()
    for i,wrong in enumerate((p[:-1]+ref(p),p+ref(p)[:-1],bytes([p[0]^1])+p[1:]+ref(p),p+ref(p)+b'x',p[32:64]+p[:32]+p[64:]+ref(p))):
        x=root/f'bad{i}';x.write_bytes(wrong);reject(lambda:verify_payload(x,len(p)+1))
    reject(lambda:verify_payload(dest,len(p)-1))
s=Stream();reject(lambda:s.update(b'X'*(LIMIT+1)));s.finish();reject(s.finish);reject(lambda:s.update(b''))
print(f'CHECKSUM_STREAM_PASS {cases} exact chunking cases; {bad} negative controls; byte-for-byte payload framing; no actual contract serialization or checker')
