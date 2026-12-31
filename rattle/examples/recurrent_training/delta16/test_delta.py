# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Arithmetic, fresh-target selection, bounded decoding, truncation and corruption controls."""
from pathlib import Path
import io,numpy as np,hashlib,json,zlib,struct,random,sys
import weight_delta as w
root=Path(__file__).resolve().parent
sha=lambda b:hashlib.sha256(b).hexdigest()
def run():
    rnd=random.Random(20261231);ok=0;rejects=[]
    ar=np.arange(65536,dtype='<u2')
    # Exhaust all 65,536 modular differences for ordinary, boundary and variable bases.
    checks=0
    for base in (np.zeros_like(ar),np.ones_like(ar),np.full_like(ar,32767),np.full_like(ar,32768),np.full_like(ar,65535),np.bitwise_xor(ar,np.uint16(61735))):
        target=base+ar
        mode,raw=w.frame(base.tobytes(),target.tobytes())
        assert mode==w.DELTA
        u=np.frombuffer(zlib.decompress(raw),dtype='u1').reshape(2,-1).T.copy().view('<u2').reshape(-1)
        # Independent wide integer definition of the same code in the Rattle project.
        q=ar.astype(np.int64)
        assert np.array_equal(u,np.where(q<32768,2*q,131071-2*q))
        assert w.restore(base.tobytes(),mode,raw)==target.tobytes()
        checks+=len(ar)
    def enc(a,b):return b''.join(w.encode(io.BytesIO(a),io.BytesIO(b),len(a),sha(a),sha(b)))
    def dec(a,b,x,left=None,n=None):
        dest=io.BytesIO();wire=w.decode(io.BytesIO(x),io.BytesIO(a if left is None else left),dest,len(a)if n is None else n,sha(a),sha(b))
        assert wire==len(x)
        return dest.getvalue()
    for n in (2,4,6,2048,w.BLOCK-2,w.BLOCK,w.BLOCK+2,2*w.BLOCK+214):
        x=rnd.randbytes(n)
        for b in (x,rnd.randbytes(n),bytes(v^1 for v in x)):
            assert dec(x,b,enc(x,b))==b
            ok+=1
    def fails(label,fn):
        try:fn()
        except (ValueError,zlib.error,TypeError):rejects.append(label);return
        raise AssertionError('accepted invalid '+label)
    a=bytes(4096);b=bytes([2])*len(a);wire=enc(a,b);s=w.HEAD.size;r=w.ROW.size
    for key,k in [('magic',0),('source',19),('target',61),('length',14),('index',s+3),('method',s+4),('encoded length',s+8),('body',s+12),('terminator',len(wire)-1)]:
        corrupted=wire[:k]+bytes([wire[k]^8])+wire[k+1:]
        fails(key,lambda:dec(a,b,corrupted))
    for n in [0,1,s-1,s,s+r-1,s+r,len(wire)-3,len(wire)-1]:
        fails('short '+str(n),lambda:dec(a,b,wire[:n]))
    for extra in (b'x',w.END,wire):fails('trail '+str(len(extra)),lambda:dec(a,b,wire+extra))
    for prev in (b,b[:2],a+b'x'):fails('base '+str(len(prev)),lambda:dec(a,b,wire,prev))
    for n in [0,1,-1,3,w.LIMIT+2,True]:fails('size '+str(n),lambda:dec(a,b,wire,n=n))
    fails('wrong destination',lambda:dec(a,a,wire))
    fails('substitution',lambda:dec(a,b,wire[:s]+enc(a,bytes([3])*len(a))[s:]))
    fails('extra source bytes',lambda:enc(a,b+b'x'))
    fails('over-limit expansion',lambda:w.restore(a,1,zlib.compress(b*500)))
    fails('padded zlib',lambda:w.restore(a,1,zlib.compress(b)+b'x'))
    fails('bad raw',lambda:w.restore(a,2,b[:4]))
    fails('bad repeat',lambda:w.restore(a,0,b))
    fails('malformed hash',lambda:w.digest('x'*64))
    assert len(rejects)==37,len(rejects)
    return dict(impl=sha((root/'weight_delta.py').read_bytes().replace(b'\r\n', b'\n')),arith=checks,roundtrips=ok,rejected=rejects)
if __name__=='__main__':
    out=run();print(out)
    if '--save'in sys.argv:(root/'codec-tests.json').write_text(json.dumps(out,indent=2))
    else:assert out==json.loads((root/'codec-tests.json').read_bytes())
