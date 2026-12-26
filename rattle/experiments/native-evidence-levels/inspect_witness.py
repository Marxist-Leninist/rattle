#!/usr/bin/env python3
"""Inspect one provided ELF's named main symbol; classify only exact simple return encodings."""
import argparse, hashlib,json,pathlib,re,subprocess

def inspect(path,symbol):
 data=pathlib.Path(path).read_bytes()
 lines=subprocess.check_output(['nm','-S',str(path)],text=True).splitlines()
 row=next(x.split() for x in lines if x.split()[-1:]==[symbol]);addr,size=int(row[0],16),int(row[1],16)
 # Parse only instructions within the exact symbol span, fail closed on missing bytes.
 dis=subprocess.check_output(['objdump','-d','--disassemble='+symbol,str(path)],text=True)
 bytes_at={}
 for line in dis.splitlines():
  m=re.match(r'\s*([0-9a-f]+):\s+((?:[0-9a-f]{2} ){1,15})\s*',line)
  if m:
   a=int(m[1],16);raw=bytes.fromhex(m[2]);bytes_at.update({a+i:b for i,b in enumerate(raw)})
 raw=bytes(bytes_at[a] for a in range(addr,addr+size))
 constant=None
 if raw==b'\x33\xc0\xc3':constant=0
 elif len(raw)==6 and raw[0]==0xb8 and raw[5]==0xc3:constant=int.from_bytes(raw[1:5],'little')
 return dict(artifact_sha256=hashlib.sha256(data).hexdigest(),artifact_bytes=len(data),symbol=symbol,address_hex=hex(addr),symbol_bytes=size,code_hex=raw.hex(),code_sha256=hashlib.sha256(raw).hexdigest(),classification='observed_constant_witness' if constant is not None else 'other_code_requires_review',constant_return=constant)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('artifact');ap.add_argument('symbol');a=ap.parse_args();print(json.dumps(inspect(a.artifact,a.symbol),indent=2))
