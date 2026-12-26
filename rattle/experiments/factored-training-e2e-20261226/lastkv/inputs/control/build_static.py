"""Reconstruct only the independent byte oracle, never deploy or launch."""
import pathlib,struct,hashlib
P=pathlib.Path(__file__).parent
a=(P/'base0.cubin').read_bytes();b=(P/'base2.cubin').read_bytes()
assert hashlib.sha256(a).hexdigest()=='3487c71db563e7176b633321f8215b6144482b83177bdafe079727cefcbf1a2a'
assert hashlib.sha256(b).hexdigest()=='22d8070f3e23d6d62d6f208bd8cfea8d418d69bbcb0639f6ff234e649ab6e970'
c=b[:1664]+a[1664:1664+13*16]+struct.pack('<QQQQ',0x00005f0004047a20,0x008fc80000400000,0x0000000409097221,0x000fc80000000000)+b[1664+15*16:]
assert len(c)==2984 and hashlib.sha256(c).hexdigest()=='da777ff982bf9093fd645d304b85fe163871743d2e0c435a4172500e967ce8e7'
(P/'static-candidate.cubin').write_bytes(c)
