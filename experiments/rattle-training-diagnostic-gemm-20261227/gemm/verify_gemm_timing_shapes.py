#!/usr/bin/env python3
"""Supplement the original receipt with exact timed-shape correctness checks.

No timing is repeated or replaced. This explicitly closes the original receipt's
gap between its correctness shapes and its three measured shapes.
"""
from pathlib import Path
import argparse, hashlib, importlib.util, json, time
import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode
import qualify_rattle_batched_gemm as q

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--base-report',type=Path,required=True)
    ap.add_argument('--driver-source',type=Path,required=True);ap.add_argument('--cubins',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    if args.output.exists():ap.error('Fresh output required')
    base=json.loads(args.base_report.read_text())
    for n,h in base['source_sha256'].items():
        assert hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest()==h
    assert hashlib.sha256(args.driver_source.read_bytes()).hexdigest()==q.SOURCE_SHA
    assert [x['shape'] for x in base['timing']['cases']]==[list(s) for s in q.TIMING_CASES]
    spec=importlib.util.spec_from_file_location('pinned_driver',args.driver_source)
    original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
    class NoTorchArithmetic(TorchDispatchMode):
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            raise RuntimeError('Unexpected PyTorch arithmetic: '+str(func))
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    report={'schema':'rattle-gemm-timed-shape-correctness-v1',
      'base_report_sha256':hashlib.sha256(args.base_report.read_bytes()).hexdigest(),
      'source_sha256':base['source_sha256'],
      'supplement_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
      'protocol':{'shapes':q.TIMING_CASES,'seed':101,'atol':q.ATOL,'rtol':q.RTOL,
        'scope':'Exact shape/seed/input generator used by the existing timing; no retiming or replacement.'},
      'device':{'name':torch.cuda.get_device_name(0),'torch':str(torch.__version__),'cuda':torch.version.cuda},
      'started_unix':time.time(),'cases':[],'passed':False,'errors':[]}
    q.json_write(args.output.with_name(args.output.stem+'_protocol.json'),report)
    d=original.Driver(args.cubins)
    try:
        for shape in q.TIMING_CASES:
            start=len(d.buffers);a,b,g,views,fwd,bwd=q.build(d,original.Buffer,shape,101)
            with NoTorchArithmetic():fwd.execute();bwd.execute();d.sync()
            va,vb,vg,vc,da,db=views
            ta=torch.tensor(a,device='cuda',requires_grad=True);tb=torch.tensor(b,device='cuda',requires_grad=True)
            tg=torch.tensor(g,device='cuda');out=torch.bmm(ta,tb);(out*tg).sum().backward();torch.cuda.synchronize()
            checks={n:q.comparison(v.buffer.read(),r.detach().cpu().numpy()) for n,v,r in zip(['forward','da','db'],[vc,da,db],[out,ta.grad,tb.grad])}
            fp64={n:q.comparison(v.buffer.read(),r) for n,v,r in zip(['forward','da','db'],[vc,da,db],
              [a.astype(np.float64)@b.astype(np.float64),g.astype(np.float64)@b.astype(np.float64).transpose(0,2,1),a.astype(np.float64).transpose(0,2,1)@g.astype(np.float64)])}
            unchanged=all(np.array_equal(v.buffer.read(),x) for v,x in zip([va,vb,vg],[a,b,g]));canaries=d.check_canaries()
            passed=unchanged and canaries and all(x['passed'] for x in list(checks.values())+list(fp64.values()))
            report['cases'].append({'shape':shape,'seed':101,'vs_torch':checks,'vs_fp64':fp64,
                'inputs_unchanged':unchanged,'canaries':canaries,'no_pytorch_arithmetic_in_candidate':True,'passed':passed})
            d.release_buffers(start)
        report['passed']=len(report['cases'])==3 and all(x['passed'] for x in report['cases'])
    except Exception as e:report['errors'].append({'type':type(e).__name__,'message':str(e)})
    finally:
        report['close_errors']=d.close();report['passed']=report['passed'] and not report['close_errors']
        report['finished_unix']=time.time();q.json_write(args.output,report)
    print(json.dumps({'passed':report['passed'],'cases':len(report['cases']),'errors':report['errors']}))
    return 0 if report['passed'] else 1

if __name__=='__main__':raise SystemExit(main())
