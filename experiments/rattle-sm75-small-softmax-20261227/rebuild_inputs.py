# SPDX-License-Identifier: Apache-2.0
"""Recreate the exact reference inputs for a local or physical replay."""
import ast, os, subprocess
from pathlib import Path
from driver import ROOT,V1_NAMES
from softmax_elf import reconstruct, digest, require
from small_elf import ABI,reconstruct_small
from make_kernels import kernel,MODES


def main():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--v1',type=Path,default=ROOT.parent/'rattle-gpu-fp32-softmax-20261226')
    p.add_argument('--probe-ptxas',help='optional CUDA 13.2.86 assembler for the original silicon probe')
    p.add_argument('--literal-dir',type=Path,help='optional independent reconstruction of six small images')
    args=p.parse_args()
    old=ROOT/'legacy'
    old.mkdir(exist_ok=True)
    def put(path,data):
        if path.exists():
            require(path.read_bytes()==data,'different file exists: '+str(path))
        else:
            path.write_bytes(data)
    for kind,name in V1_NAMES.items():
        put(old/(name+'.cubin'),reconstruct(kind,(args.v1/'rattle_gpu_fp32_softmax.rt').read_bytes()))
    if args.literal_dir:
        args.literal_dir.mkdir(parents=True,exist_ok=True)
        for name in ABI:
            put(args.literal_dir/(name+'.cubin'),reconstruct_small(name,(ROOT/'small.rt').read_bytes()))
    if args.probe_ptxas:
        import tempfile
        code=ast.parse((args.v1/'step1_silicon_probe.py').read_bytes())
        (ptx,)=[ast.literal_eval(s.value) for s in code.body if isinstance(s,ast.Assign) and
                getattr(s.targets[0],'id',None)=='PTX_PROBE']
        with tempfile.TemporaryDirectory() as d:
            source=Path(d)/'sfu_probe.ptx'
            target=source.with_suffix('.cubin')
            source.write_text(ptx)
            subprocess.run([args.probe_ptxas,'-arch=sm_75','-O3',str(source),'-o',str(target)],check=True)
            image=target.read_bytes()
            require(digest(image)=='273a3841207a3f30c5ab5e49340c359280aabb4071fece7275a2e3698a3c1645',
                    'probe identity changed')
            put(old/'sfu_probe.cubin',image)


if __name__=='__main__':
    main()
