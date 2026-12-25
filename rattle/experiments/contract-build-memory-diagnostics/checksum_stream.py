"""Independent exact encoding/checksum transport primitive, NOT a contract checker.
Public source reference: Rattle 3237c1496, encoding/src/checksum.rt, file.rt.
"""
import os, pathlib, tempfile
MASK=(1<<64)-1
WORD=0xd6b14c937e25a8f7
STATE=0x8f3ad52c69e41b7d
LIMIT=1<<20
def mix(s,w):
    x=s^((w*WORD)&MASK)
    return ((((x<<29)|(x>>35))&MASK)*STATE)&MASK
class Stream:
    def __init__(self):
        self.lanes=[STATE]*4;self.tail=b'';self.length=0;self.done=False
    def block(self,b):
        assert len(b)==32
        for i in range(4):self.lanes[i]=mix(self.lanes[i],int.from_bytes(b[i*8:(i+1)*8],'little'))
    def update(self,chunk):
        if self.done or type(chunk) is not bytes or len(chunk)>LIMIT or self.length>MASK-len(chunk):raise ValueError('state/chunk/length')
        self.length+=len(chunk)
        off=0
        if self.tail:
            take=min(32-len(self.tail),len(chunk));self.tail+=chunk[:take];off=take
            if len(self.tail)==32:self.block(self.tail);self.tail=b''
        while off+32<=len(chunk):self.block(chunk[off:off+32]);off+=32
        self.tail+=chunk[off:]
        assert len(self.tail)<32
    def finish(self):
        if self.done:raise ValueError('already finalized')
        self.done=True;self.block(self.tail.ljust(32,b'\0'))
        x=self.length
        for lane in self.lanes:x=mix(x,lane)
        return x.to_bytes(8,'little')
def publish_payload(dest,chunks,expected_length):
    """Checksummed payload only. No contract headers/stamps or proof are invented."""
    dest=pathlib.Path(dest)
    if type(expected_length) is not int or not 0<=expected_length<=MASK-8 or dest.exists():raise ValueError('size/destination')
    fd,tmp=tempfile.mkstemp(prefix='.payload-',dir=dest.parent)
    try:
        s=Stream()
        with os.fdopen(fd,'wb') as f:
            for c in chunks:
                if len(c)>expected_length-s.length:raise ValueError('overlong')
                s.update(c);f.write(c)
            if s.length!=expected_length:raise ValueError('short payload')
            f.write(s.finish());f.flush();os.fsync(f.fileno())
        # No clobber, even concurrent publisher. Atomic filesystem link in same dir.
        os.link(tmp,dest)
        os.unlink(tmp)
        # fsync directory, don't claim success if not durable.
        dfd=os.open(dest.parent,os.O_DIRECTORY)
        try:os.fsync(dfd)
        finally:os.close(dfd)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)
def verify_payload(path,max_length):
    path=pathlib.Path(path)
    with path.open('rb') as f:
        size=os.fstat(f.fileno()).st_size
        if size<8 or size-8>max_length:raise ValueError('file length')
        remaining=size-8;s=Stream()
        while remaining:
            b=f.read(min(remaining,LIMIT))
            if not b:raise ValueError('truncated')
            s.update(b);remaining-=len(b)
        trailer=f.read(8)
        if f.read(1) or trailer!=s.finish():raise ValueError('checksum/trailing bytes')
        return size-8
