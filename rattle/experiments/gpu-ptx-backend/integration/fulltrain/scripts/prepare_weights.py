"""Export own locally available VERIFIED checkpoint; no pickle execution and no checkpoint contents distributed."""
import argparse,pathlib,zipfile,pickletools,hashlib
p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=pathlib.Path,required=True);p.add_argument('--out',type=pathlib.Path,required=True);a=p.parse_args()
sha=lambda x:hashlib.sha256(x).hexdigest()
assert sha(a.checkpoint.read_bytes())=='8af4598cc1d6930c2fa16fbe7658c41134bf091ca32f27f615d69495439cd2df','different checkpoint; do not label as exact measured replica'
with zipfile.ZipFile(a.checkpoint) as z:
 pre=next(n[:-len('data.pkl')] for n in z.namelist() if n.endswith('/data.pkl'));assert z.read(pre+'byteorder')==b'little'
 sz=[3072,8192,32,32,32,32,32,32,3072,96,1024,32,2048,64,2048,32]
 keys=['pos','embed.weight','norm.weight','norm.bias','post.weight','post.bias','final.weight','final.bias','mix.weight','mix.bias','proj.weight','proj.bias','ff.0.weight','ff.0.bias','ff.2.weight','ff.2.bias']
 ops=[arg for op,arg,_ in pickletools.genops(z.read(pre+'data.pkl')) if op.name=='BINUNICODE']
 assert all(ops.index(k)<ops.index(str(i)) for i,k in enumerate(keys))
 raw=[z.read(pre+'data/'+str(i)) for i in range(16)]
 assert all(len(v)==n*4 for v,n in zip(raw,sz)) and sum(sz[1:])==16800
a.out.mkdir(parents=True,exist_ok=True)
for name,data,expected in [('pos.f32',raw[0],'4297f513a66a23655653a3dc6f0aa2bf53fbce34ef59fc34912c8ce197b73520'),('weights.f32',b''.join(raw[1:]),'e1d5184badeb805f5ca58a023ccff50011b7e448b31617249884d49cf87bf6de')]:
 assert sha(data)==expected
 with (a.out/name).open('xb') as f:f.write(data)
 print(name,len(data),expected)
