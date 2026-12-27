# SPDX-License-Identifier: Apache-2.0
"""CPU replay in a temporary directory. Never writes a GPU module into the checkout."""
import argparse, json, subprocess, sys, os, tempfile, statistics
from pathlib import Path
from driver import ROOT, V1_NAMES, plan, ranges, verify_layout
from softmax_elf import reconstruct, PROFILES, require
from small_elf import reconstruct_small, ABI, profile
from make_kernels import kernel, MODES


def reject(f,*args):
    try:
        f(*args)
    except ValueError:
        return
    raise RuntimeError('negative control accepted')


def test_layout():
    negatives=0
    for mode in MODES:
        for n in range(1,65):
            for b in (1,7,8,9,9001,min((1<<32)//n,(1<<32)-1)):
                for causal in ([0] if mode=='backward' else [0,1,31,n,2**32-1]):
                    name,grid,scalars=plan(mode,b,n,causal)
                    require(grid==(b+7)//8 and grid>0, 'geometry')
                    fixed=n==32 and causal==0
                    require(name.endswith('_32')==fixed,'routing')
                    require(tuple([8]*len(MODES[mode])+[4]*len(scalars))==ABI[name][2], 'size')
                    require(scalars==([b] if fixed else [b,n]+([] if mode=='backward' else [causal])), 'values')
    for p in [*PROFILES.values(),*[profile(k)[0] for k in ABI]]:
        pairs=[(sum(p.arg_sizes[:i]),w) for i,w in enumerate(p.arg_sizes)]
        attrs={'binary':75,'threads':256,'regs':p.regs,'shared':p.shared}
        verify_layout(p,pairs,attrs)
        for i,(o,w) in enumerate(pairs):
            for wrong in [(o+1,w),(o,12-w)]:
                reject(verify_layout,p,pairs[:i]+[wrong]+pairs[i+1:],attrs)
                negatives+=1
        for k in attrs:
            reject(verify_layout,p,pairs,dict(attrs,**{k:attrs[k]-1}))
            negatives+=1
    for args in [('joint',0,1),('joint',1,65),('forward',2**32,1),
                 ('forward',2**31,3),('backward',1,1,3),('joint',1,2,2**32),
                 ('joint',1,2,-1),('forward',True,2),('bad',1,1)]:
        reject(plan,*args)
        negatives+=1
    for bad in [0,3,2**64-4,128,252]:
        reject(ranges,[128,bad],128)
        negatives+=1
    ranges([128,256],128)
    return negatives


def verify_report(file):
    r=json.loads(file.read_bytes())
    a=r['accuracy']
    require(a['cases']==512 and a['canary_errors']==0 and a['invalid_input_rejections']==7,'cases')
    require(max(a['max_p'],a['max_dx'],a['max_row_sum_error'])<2e-6,'quality')
    require(len(r['modules'])==8,'image count')
    for name,m in r['modules'].items():
        p=PROFILES[name] if name in PROFILES else profile(name)[0]
        verify_layout(p,list(map(tuple,m['params'])),m['attributes'])
        require(p.cubin_sha==m['sha256'],'image')
    require(len(r['runs'])==3 and r['trials']==13 and r['reps']==80,'sample size')
    for run in r['runs']:
        require(sorted(a['columns'] for a in run)==[1,7,16,31,32,33,48,64],'widths')
        for a in run:
            for k,v in a['samples_us'].items():
                require(len(v)==13 and min(v)>0 and statistics.median(v)==a['median_us'][k],'trial')
    times=r['median_us']
    for n,t in times.items():
        for k,v in t.items():
            vals=[a['median_us'][k] for run in r['runs'] for a in run if a['columns']==int(n)]
            require(v==statistics.median(vals),'aggregate')
    ranked=r['ranking']
    require(sorted(a['path'] for a in ranked)==['joint','new_pair','torch_pair','v1_pair'],'paths')
    sums={a['path']:sum(t[a['path']] for t in times.values()) for a in ranked}
    require([a['path'] for a in ranked]==sorted(sums,key=sums.get),'order')
    for a in ranked:
        v=sums[a['path']]
        require(round(v,5)==a['total_us'] and a['index']==round(100*min(sums.values())/v,2)
                and a['vs_torch']==round(sums['torch_pair']/v,4)
                and a['vs_v1']==round(sums['v1_pair']/v,4),'score')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--v1',type=Path,default=ROOT.parent/'rattle-gpu-fp32-softmax-20261226')
    parser.add_argument('--nvdisasm',help='optional path to NVIDIA disassembler')
    parser.add_argument('--full',action='store_true',help='include EX2 interval sweep and every-byte ELF changes')
    args=parser.parse_args()
    v1=args.v1.resolve()
    with tempfile.TemporaryDirectory() as tmp:
        temp=Path(tmp)
        out=temp/'out'
        build=temp/'build'
        out.mkdir()
        build.mkdir()
        (temp/'small_profiles.json').write_bytes((ROOT/'small_profiles.json').read_bytes())
        v1_src=v1/'rattle_gpu_fp32_softmax.rt'
        for kind,name in V1_NAMES.items():
            (out/(name+'.cubin')).write_bytes(reconstruct(kind,v1_src.read_bytes()))
        for mode in MODES:
            for fixed in (True,False):
                name,ptx,_=kernel(mode,fixed)
                (build/(name+'.ptx')).write_text(ptx)
                (out/(name+'.cubin')).write_bytes(reconstruct_small(name,(ROOT/'small.rt').read_bytes()))
        def run(script,*argv):
            p=subprocess.run([sys.executable,'-B','-O',str(ROOT/script),*argv],stdout=subprocess.PIPE,check=True)
            obj=json.loads(p.stdout)
            print(script,'passed',flush=True)
            return obj
        flags=['--sweep'] if args.full else []
        dis=['--nvdisasm',args.nvdisasm] if args.nvdisasm else []
        run('verify_elf.py',v1_src,'--emitted-dir',out,*flags)
        run('verify_small_elf.py','--reference-dir',out,*flags)
        run('verify_warp.py')
        run('verify_small_shfl.py',temp,'--source','out','--ptx',*dis)
        run('verify_shfl.py',out,*dis)
        if dis:
            run('verify_mufu.py',out,'--emitted',out,*dis)
        run('verify_sfu_contract.py','--probe',v1/'step1_silicon_probe.py')
        if args.full:
            data=run('exp2_sweep.py')
            gpu=json.loads((ROOT/'gtx1660s_exp2.json').read_bytes())
            require(all(gpu[k]==v for k,v in data.items()),'EX2 reference mismatch')
            require(sum(gpu['distance_histogram'].values())==gpu['count'],'EX2 count')
        verify_report(ROOT/'gtx1660s.json')
        print('Checked benchmark arithmetic and driver metadata. Rejected',test_layout(),'host mutations.')


if __name__=='__main__':
    main()
