"""Recreate exact benchmark input bytes from locally acquired public-source documents; no files distributed."""
import argparse,pathlib,json,gzip,hashlib,random
p=argparse.ArgumentParser()
for n in ['source','release-notes','license']:p.add_argument('--'+n,type=pathlib.Path,required=True)
p.add_argument('--out',type=pathlib.Path,required=True);a=p.parse_args();root=pathlib.Path(__file__).resolve().parent.parent
m=json.loads((root/'fixtures_manifest.json').read_text());ev=json.loads((root/'heldout_offsets.json').read_text())
sha=lambda x:hashlib.sha256(x).hexdigest()
roots={'source':a.source,'release_notes':a.release_notes,'license':a.license};docs={}
for d,o in m.items():
 for rows in o.values():
  for r in rows:
   path=(roots[d]/r['file']).resolve();assert path.is_relative_to(roots[d].resolve()),'outside explicit root'
   data=(gzip.open(path,'rb').read(131072) if path.suffix=='.gz' else path.read_bytes()[:131072]).replace(b'\r\n',b'\n')
   assert len(data)==r['bytes'] and sha(data)==r['sha256'],('different source bytes',r['file'])
   docs[d,r['file']]=data
g=list(m);B,L=16,96
train=bytearray()
for i in range(160):
 rng=random.Random(6201*104729+i)
 for j in range(B):
  d=g[(i*B+j)%len(g)];r=rng.choice(m[d]['train']);b=docs[d,r['file']];off=rng.randrange(0,len(b)-L);train.extend(b[off:off+L+1])
held=bytearray()
for d in g:
 for r in ev[d]:
  for off in r['offsets']:held.extend(docs[d,r['file']][off:off+96])
assert len(train)==248320 and sha(train)=='8a1159178d6ea6085ed95d54ea097a5841a21ca185fc124a583b3f1a742ddeee'
assert len(held)==6912 and sha(held)=='df88c86312646c9dbe86c3e7636bee52c162bf774792e561c22f65ad62547e0b'
a.out.mkdir(parents=True,exist_ok=True)
for n,v in [('train-6201.u8',train),('heldout.u8',held)]:
 with (a.out/n).open('xb') as f:f.write(v)
 print(n,len(v),sha(v))
