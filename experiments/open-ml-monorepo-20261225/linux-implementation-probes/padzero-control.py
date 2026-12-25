"""Differential actual execve control: identical fixture bytes/code, only p_memsz changed."""
import fixture,hashlib,subprocess,tempfile,pathlib,struct,os,resource,platform,json
P=pathlib.Path
assert platform.machine()=='x86_64' and os.sysconf('SC_PAGE_SIZE')==4096
resource.setrlimit(resource.RLIMIT_AS,(128<<20,128<<20))
resource.setrlimit(resource.RLIMIT_CPU,(10,10))
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
out=[]
with tempfile.TemporaryDirectory(prefix='elf-padzero-pair-',dir='.') as t:
 for i,(off,n) in enumerate((o,f) for o in [0,1,127,4095] for f in [1,17,4095] if (o+f)%4096):
  blob,zero=fixture.emit(off,n,n+1,i+73);old=bytearray(blob)
  # Same program, same file data and p_filesz. Only p_memsz now equals p_filesz.
  loc=fixture.H.size+fixture.PH.size+40
  assert struct.unpack_from('<Q',old,loc)==(n+1,)
  struct.pack_into('<Q',old,loc,n)
  original=bytes(old[4096+off:4096+off+len(zero)])
  assert original[:n]==zero[:n] and all(original[n:]) and not any(zero[n:])
  assert original!=zero and len(zero)<=12288
  actual=[]
  for j,(b,e) in enumerate([(blob,zero),(bytes(old),original)]):
   p=P(t)/f'fixture-{i}-{j}';p.write_bytes(b);p.chmod(0o700)
   r=subprocess.run([str(p.resolve())],capture_output=True,timeout=2)
   assert r.returncode==0 and not r.stderr and r.stdout==e,(i,j,r.returncode,len(r.stdout),len(e))
   actual.append(r.stdout)
  assert actual[0]!=actual[1]
  out.append({'pageoff':off,'filesz':n,'probe':len(zero),'differing_tail_bytes':len(zero)-n,'bss_output_sha256':hashlib.sha256(actual[0]).hexdigest(),'no_bss_output_sha256':hashlib.sha256(actual[1]).hexdigest()})
print(json.dumps({'scope':'paired actual unprivileged kernel ELF loader branch, only p_memsz changes to select or skip padzero','pairs':len(out),'executions':2*len(out),'tail_bytes_distinguished':sum(x['differing_tail_bytes'] for x in out),'cases':out},sort_keys=True))
