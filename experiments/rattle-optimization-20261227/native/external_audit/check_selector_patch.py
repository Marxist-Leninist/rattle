"""Reproduce and test the independent review of the upstream timing selector."""
import copy, importlib.util, json, shutil, subprocess, tempfile
from pathlib import Path

folder=Path(__file__).resolve().parent
p=json.loads((folder/'proposal/optimization_protocol.json').read_text())
r=dict(passed=True,all_canaries=True,errors=[],close_errors=[],prelaunch_passed=True,baseline_correctness=True,
       protocol_sha256='unit-test',prelaunch_sha256='unit-test',candidate_correctness={'native_128':True,'native_256':True},timing=[])
methods=['pytorch','old_rattle','native_128','native_256']
for mode in p['timing_modes']:
    for shape in p['timing_shapes_bmkn']:
        for si,seed in enumerate(p['seeds']):
            orders=[]
            for trial in range(p['timing_trials']):
                offset=(si+trial)%4
                order=methods[offset:]+methods[:offset]
                orders.append(order[::-1] if trial%2 else order)
            r['timing'].append(dict(shape=shape,seed=seed,mode=mode,order=orders,
                raw_wall_ms={name:[t]*7 for name,t in zip(methods,[1.,8.,2.,3.])}))

def load(path):
    spec=importlib.util.spec_from_file_location('selector',path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def main():
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'select_candidate.py'
        shutil.copy(folder/'proposal/select_candidate.py',path)
        old=load(path)
        subprocess.run(['patch','--silent','--batch','-p1','-i',str(folder/'selector_review.patch')],cwd=tmp,check=True)
        new=load(path)
        if new.select(r,p)!=old.select(r,p): raise RuntimeError('valid run changed')
        negative=[]
        for key,value in [('passed',False),('all_canaries',False),('errors',['abort']),('close_errors',['failure'])]:
            x=copy.deepcopy(r);x[key]=value;negative.append(x)
        x=copy.deepcopy(r);del x['timing'][0]['raw_wall_ms']['native_128'];negative.append(x)
        x=copy.deepcopy(r);x['timing'][0]['order'][0].reverse();negative.append(x)
        for value in [False,0,-1,float('inf')]:
            x=copy.deepcopy(r);x['timing'][0]['raw_wall_ms']['native_128'][0]=value;negative.append(x)
        for bad in negative:
            if not old.select(bad,p)['qualified']: raise RuntimeError('fixture failed to expose original issue')
            try: new.select(bad,p)
            except ValueError: continue
            raise RuntimeError('patch missed a bad record')
        print('Original accepted all ten malformed fixtures. Patch rejected all ten and preserved the matched control.')
if __name__=='__main__':main()
