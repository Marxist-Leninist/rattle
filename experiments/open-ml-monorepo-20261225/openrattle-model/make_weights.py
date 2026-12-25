import re,hashlib,pathlib,ast
p=pathlib.Path('weights.h');raw=p.read_bytes();assert hashlib.sha256(raw).hexdigest()=='e125e43fc82543c2b2f8f9f7362b2162ba2c9552c26816144e320ba9e8f6168b';s=raw.decode();v=ast.literal_eval(re.search(r'scagi_vocab\[\]\s*=\s*(".*?")',s).group(1));assert len(v)==44
out=['pub static VOCAB:[u8;44]=['+','.join(str(ord(c)) for c in v)+'];'];allw=[]
for name,n in [('E',2816),('W',4096),('O',2816),('B',44)]:
 vals=[int(x) for x in re.search(r'scagi_'+name+r'\[\d+\]\s*=\s*\{([^}]+)\}',s).group(1).split(',')];assert len(vals)==n and all(-128<=x<=127 for x in vals);allw+=vals;out.append(f'pub static {name}:[i8;{n}]=['+','.join(map(str,vals))+'];')
pathlib.Path('weights.rt').write_text('\n'.join(out)+'\n');print('int8 weights',len(allw),'raw-sha',hashlib.sha256(bytes(x&255 for x in allw)).hexdigest())
