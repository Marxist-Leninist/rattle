#!/usr/bin/env python3
"""Real existing hardware binding + synthetic optimizer records only."""
import pathlib as P,subprocess as S,sys,json,time,copy
import quality_host as Q
import test_synthetic as T
root=P.Path(__file__).resolve().parent
adapter=P.Path(sys.argv[1]).resolve();profile=P.Path(sys.argv[2]).resolve();target=P.Path(sys.argv[3]).resolve();sign=P.Path(sys.argv[4]).resolve();sweep=P.Path(sys.argv[5]).resolve();pipe=P.Path(sys.argv[6]).resolve();quality=P.Path(sys.argv[7]).resolve();digest=sys.argv[8]
work=P.Path(sys.argv[9]).resolve();work.mkdir(mode=0o700)
h_profile=json.loads(profile.read_text());T.w['hardware_profile_sha256']=h_profile['sha256'];T.WH=Q.sha(Q.canon(T.w));T.NOW=int(time.time())
b=T.record('synthetic-baseline');x=T.record('synthetic-faster',elapsed=80_000_000)
env,receipts=T.seal_records([b,x]);ep=work/'optimizer-profile.json';ep.write_bytes(Q.canon(env))
paths={}
for i,(k,rs) in enumerate(receipts.items()):
 paths[k]=[]
 for j,v in enumerate(rs):
  f=work/f'receipt-{i}-{j}.json';f.write_bytes(v);paths[k].append(str(f))
rp=work/'receipt-paths.json';rp.write_bytes(Q.canon(paths))
cmd=[sys.executable,str(root/'choose_local.py'),'--hardware-adapter',str(adapter),'--hardware-profile',str(profile),'--target',str(target),'--sign-dso',str(sign),'--sweep',str(sweep),'--pipeline',str(pipe),'--optimizer-profile',str(ep),'--receipts',str(rp),'--workload-sha',T.WH,'--quality-dso',str(quality),'--quality-dso-sha',digest,'--budget-bytes',str(32*1024**2),'--reserve-bytes',str(3*1024**2),'--objective','2']
got=json.loads(S.check_output(cmd,timeout=15))
assert got['chosen']=='synthetic-faster' and got['hardware_profile_sha256']==h_profile['sha256']
bad=copy.deepcopy(env);bad['body']['workload']['hardware_profile_sha256']='0'*64;bad=Q.sealed(bad['body'])
badp=work/'bad-profile.json';badp.write_bytes(Q.canon(bad))
args=cmd[:];i=args.index('--optimizer-profile');args[i+1]=str(badp)
res=S.run(args,capture_output=True,text=True,timeout=15)
assert res.returncode==2 and json.loads(res.stdout)['chosen'] is None
# Do not distribute the raw hardware profile or any actual hardware identifiers.
print(json.dumps({'hardware_binding_actual':True,'optimizer_records':'synthetic-only','chosen':got['chosen'],'changed_workload_refused':True,'native_dso_sha256':digest,'all_pass':True},indent=2))
