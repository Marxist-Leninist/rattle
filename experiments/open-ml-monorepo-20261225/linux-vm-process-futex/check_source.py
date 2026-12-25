"""Verify independently obtained pinned Linux source files/ranges; no source distributed here."""
import hashlib,pathlib,json,sys
root=pathlib.Path(sys.argv[1]);spec=json.load(open('SOURCE-BINDINGS.json'));spans=0
for path,row in spec['files'].items():
 b=(root/path).read_bytes();assert hashlib.sha256(b).hexdigest()==row['file_sha256']
 assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==row['blob_sha1']
 ls=b.splitlines(keepends=True)
 for r in row['spans']:
  part=b''.join(ls[r['first']-1:r['last']]);assert hashlib.sha256(part).hexdigest()==r['sha256'];spans+=1
  alt=bytes([part[0]^1])+part[1:];assert hashlib.sha256(alt).hexdigest()!=r['sha256']
print('exact source files:',len(spec['files']),'ranges:',spans,'integrity mutations rejected:',spans)
