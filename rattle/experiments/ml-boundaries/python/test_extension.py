import argparse
from pathlib import Path
import random
import struct
import subprocess
from rattle_extension import MAX_INPUT_BYTES, scale_bytes, scale_tensor

HERE = Path(__file__).resolve().parent
WORKER = HERE / "worker"

def verify():
    rng = random.Random(1639)
    cases = [b"", b"\x00", b"\xff", bytes(range(256)), bytes(range(255,-1,-1)),
             bytes(range(256)) * 256]
    cases.extend(rng.randbytes(n) for n in [3,7,31,127,2047,2048,2049,4095,4096,4097,65535])
    for raw in cases:
        packed = struct.pack("<" + "H"*len(raw), *(4*x for x in raw))
        assert scale_bytes(raw, WORKER) == packed
        native = subprocess.run([str(WORKER)], input=raw, capture_output=True,
                                timeout=5, check=True)
        assert native.stdout == packed and native.stderr == b""
    for raw in [b"x"*(MAX_INPUT_BYTES+1), b"y"*(MAX_INPUT_BYTES*2)]:
        r = subprocess.run([str(WORKER)], input=raw, capture_output=True, timeout=5)
        assert r.returncode == 2 and r.stdout == b""
        try: scale_bytes(raw,WORKER)
        except ValueError: pass
        else: raise AssertionError("wrapper accepted oversized input")
    try: scale_bytes(b"a", "/bin/true")
    except RuntimeError: pass
    else: raise AssertionError("wrapper accepted incorrect output length")
    print(f"Python passed: all 256 byte values, {len(cases)} arrays / {sum(map(len,cases))} elements, oversize + invalid-output rejection")

def verify_torch():
    import torch
    torch.set_num_threads(1)
    t = torch.arange(0,256,dtype=torch.uint8).reshape(8,32).T
    for x in [t, t[1:5, ::2], torch.empty((2,0),dtype=torch.uint8),
              torch.tensor(231,dtype=torch.uint8)]:
        y = scale_tensor(x, WORKER)
        assert y.dtype == torch.int16 and y.shape == x.shape
        assert torch.equal(y, x.to(torch.int16)*4)
    try: scale_tensor(torch.ones(2,dtype=torch.float32),WORKER)
    except TypeError: pass
    else: raise AssertionError("wrapper accepted wrong dtype")
    print("PyTorch passed:", torch.__version__, "CPU noncontiguous, slice, empty, scalar, wrong dtype")

if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--torch",action="store_true")
    verify()
    if p.parse_args().torch:
        verify_torch()
