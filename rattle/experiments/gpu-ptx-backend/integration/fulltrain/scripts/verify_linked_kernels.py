"""Verify externally built Rattle kernels against the measured sm75 profile, then optionally copy to a fresh run dir."""
import argparse,hashlib,pathlib,shutil
p=argparse.ArgumentParser();p.add_argument('--forward',type=pathlib.Path,required=True);p.add_argument('--backward',type=pathlib.Path,required=True);p.add_argument('--adam',type=pathlib.Path,required=True);p.add_argument('--out',type=pathlib.Path);a=p.parse_args()
items=[(a.forward,'dyadic_forward_sm75.cubin','444a081d9d42c6a011c55aaea3846cf283e0fda6f795a68648735ddbfff4c1ef'),
(a.backward,'dyadic_back_sm75.cubin','7dce1af5ec44fa9349517e8dbd50e08ce7a9fa170d88084e670f0576757c51f3'),
(a.adam,'adamw_sm75.cubin','01d8e504b4b51f28bb403cc3fba0d23589443a9cf655efc0ff6f340176d4f721')]
for src,name,sha in items:
 assert hashlib.sha256(src.read_bytes()).hexdigest()==sha,('not measured binary',name)
 print(name,sha,'VERIFIED')
 if a.out:
  a.out.mkdir(parents=True,exist_ok=True);dst=a.out/name
  if dst.exists():raise RuntimeError('refuse overwrite '+str(dst))
  shutil.copyfile(src,dst);assert hashlib.sha256(dst.read_bytes()).hexdigest()==sha
