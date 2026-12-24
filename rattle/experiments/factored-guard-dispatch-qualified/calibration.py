"""Build a conservative shape-specific timing table; no unmeasured shape promoted."""
import json,hashlib,math,platform,sys,pathlib
import numpy as np
def hash_file(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def host_key(base,candidate):
 # Only non-identifying CPU feature and library versions; no serials, hostname or addresses.
 info={}
 for line in pathlib.Path('/proc/cpuinfo').read_text().split('\n\n')[0].splitlines():
  if ':' in line:
   k,v=(x.strip() for x in line.split(':',1))
   if k in ('vendor_id','cpu family','model','stepping','flags','microcode'):info[k]=v
 payload={'cpu':info,'system':platform.system(),'arch':platform.machine(),'numpy':np.__version__,'python':platform.python_version(),'libc':platform.libc_ver(),'baseline':hash_file(base),'candidate':hash_file(candidate)}
 return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
def select_native(hw,cpu,wall,wins,exact):
 return int(hw==1 and cpu>=1100 and wall>=1100 and wins>=6 and exact==1)
def make_table(paths,base,candidate):
 data={}
 for path in paths:
  rows=[json.loads(l) for l in pathlib.Path(path).read_text().splitlines()]
  assert rows[-1]['done'] and rows[-1]['binary_sha']==hash_file(candidate) and rows[-1]['bad_cases_unchanged']==53
  for x in rows[:-1]:
   key=f"{x['rows']}x{x['cols']}"; assert key not in data
   assert len(x['trials'])==7 and all(q['exact'] for q in x['trials'])
   cpu=math.floor(x['median_cpu_speedup']*1000);wall=math.floor(x['median_wall_speedup']*1000)
   assert 0<=cpu<=100000 and 0<=wall<=100000
   data[key]=dict(cpu=cpu,wall=wall,wins=x['cpu_wins'],exact=1)
 return dict(hardware_key=host_key(base,candidate),shapes=data)
def choice(table,hw,rows,cols):
 if table['hardware_key']!=hw:return 'baseline'
 q=table['shapes'].get(f'{rows}x{cols}')
 if q is None:return 'baseline'
 return 'native' if select_native(1,q['cpu'],q['wall'],q['wins'],q['exact']) else 'baseline'
if __name__=='__main__':
 base,candidate=sys.argv[1:3]
 tab=make_table(sys.argv[3:],base,candidate);hw=host_key(base,candidate)
 print(json.dumps(tab,indent=2))
 print(json.dumps({k:choice(tab,hw,*map(int,k.split('x'))) for k in tab['shapes']},sort_keys=True),file=sys.stderr)
 assert choice(tab,'not-matching',1,8)=='baseline' and choice(tab,hw,295,287)=='baseline'
 for x in (0,1):
  for c in (0,1099,1100,100000):
   for w in (0,1099,1100,100000):
    for win in range(8):
     for e in (0,1):
      assert select_native(x,c,w,win,e)==int(bool(x and c>=1100 and w>=1100 and win>=6 and e))
