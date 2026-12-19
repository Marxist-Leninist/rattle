from pathlib import Path
import random,subprocess,time,statistics,sys,os,json,hashlib
r=Path('/tmp/rattle-language-speed')
r.mkdir(exist_ok=True); f=r/'fixture.bin'
if not f.exists():
 n=48*1024**2+29; raw=bytearray(n); x=713
 for i in range(n):
  x=(1664525*x+1013904223)&0xffffffff; raw[i]=x>>24
 f.write_bytes(raw); del raw
data=f.read_bytes(); ref=data.count(b'\n'); fixture_bytes=len(data); fixture_sha=hashlib.sha256(data).hexdigest(); del data
root=Path.cwd()
bins=r/'bin'; tool=Path('/tmp/rt2/run')
com={
 'C-auto-vec':[bins/'c'],
 'C-scalar-control':[bins/'c_scalar'],
 'C++-same-loop':[bins/'cpp'],
 'C++-std-count':[bins/'cpp_std'],
 'Assembly-AVX2-C-driver':[bins/'asm'],
 'Rust-loop':[bins/'rust'],
 'D-loop':[bins/'d'],
 'Go-loop':[bins/'go'],
 'Rattle-SWAR':[tool/'sg_count_lines_lean'],
 'Rattle-SIMD-explicit-O3':[tool/'sg_count_lines_vector_o3'],
 'Rattle-byte-loop':[tool/'sg_count_lines_direct'],
 'Node-JavaScript-loop':[Path('/opt/codex/runtimes/codex-primary-runtime/dependencies/node/bin/node'),root/'nl.js'],
 'Python-C-builtin':[sys.executable,root/'nl.py','builtin'],
 'Python-byte-loop':[sys.executable,root/'nl.py','loop'],
}
com={k:v for k,v in com.items() if Path(v[0]).is_file()}
samples={k:[] for k in com}
pin=min(os.sched_getaffinity(0))
def run(k,path,expected):
 v=subprocess.check_output([str(bins/'measure'),str(path),str(expected),str(pin),*[str(t) for t in com[k]]],text=True,timeout=30).split()
 return [float(v[0]),int(v[1]),float(v[2]),float(v[3])]
for size in (0,1,7,8,15,16,17,31,32,33,32767,32768,32769):
 tf=r/f'edge{size}'; a=bytes((10 if i%3==0 else i%256 for i in range(size)));tf.write_bytes(a)
 for k in com:run(k,tf,a.count(b'\n'))
for k in com:run(k,f,ref)
seq=random.Random(918)
for _ in range(int(sys.argv[1])):
 ks=list(com);seq.shuffle(ks)
 for k in ks:samples[k].append(run(k,f,ref))
ans={'affinity_core':pin,'fixture_bytes':fixture_bytes,'correct_newline_count':ref,'fixture_sha256':fixture_sha,'repeats':int(sys.argv[1]),'edge_cases_per_program':13,'results':{}}
for k,v in samples.items():
 lines=list(zip(*v))
 ans['results'][k]={'wall_median_ms':statistics.median(lines[0]),'wall_min_ms':min(lines[0]),'wall_max_ms':max(lines[0]),'rss_median_kib':statistics.median(lines[1]),'cpu_user_median_ms':statistics.median(lines[2]),'cpu_system_median_ms':statistics.median(lines[3]),'file_bytes':(Path(com[k][1]).stat().st_size if k.startswith('Python') else Path(com[k][0]).stat().st_size),'samples':v}
print(json.dumps(ans,indent=2))
