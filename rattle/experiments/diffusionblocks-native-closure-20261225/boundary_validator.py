"""Isolated fail-closed CPU preflight candidate; not installed in trainer.
GPU-side equivalent must validate finite values without data-race/stream
gaps and preserve privacy/performance before deployment.
"""
import hashlib,math
import numpy as np
PTX_SHA256='491f5bf165b86fc026f16b411d1105de2f4134842ea1ba19a03cb5a5d78ef839'
def ptx_identity(ptx):
 if type(ptx) is not bytes or len(ptx)!=14427 or hashlib.sha256(ptx).hexdigest()!=PTX_SHA256:raise ValueError('pinned PTX identity mismatch')
def launch_plan(n,current,owned):
 if type(n) is not int or not 1<=n<=131072:raise ValueError('invalid launch count')
 if type(current) is not int or type(owned) is not int or not 0<=current<2**64 or not 1<=owned<2**64:raise ValueError('invalid abstract context handle')
 if current not in (0,owned):raise ValueError('different context')
 return ((n+127)//128,128,current==0)
def prepare_scaled_logsoftmax(logits,tau):
 if type(logits) is not np.ndarray or logits.dtype!=np.float32 or logits.ndim<1 or not logits.flags.c_contiguous:raise ValueError('CPU float32 contiguous input required')
 v=logits.shape[-1]
 if not 1<=v<=512 or not 1<=logits.size//v<=16384:raise ValueError('shape out of scope')
 if type(tau) not in (float,int) or not math.isfinite(tau) or tau<=0:raise ValueError('positive finite tau required')
 with np.errstate(over='ignore',under='ignore'):
  reciprocal=np.float32(1./tau)
  if not np.isfinite(reciprocal) or reciprocal<=0:raise ValueError('FP32 inverse temperature not positive finite')
  scaled=np.float32(logits*reciprocal)
 if not np.isfinite(scaled).all():raise ValueError('nonfinite scaled logits')
 # Actual PTX later subtracts max and multiplies by log2(e).
 # Test the exact surrogate binary32 intermediate before accepting.
 with np.errstate(over='ignore',invalid='ignore'):
  shifted=scaled-np.max(scaled,axis=-1,keepdims=True)
  ex_arg=np.float32(shifted*np.array([0x3fb8aa3b],dtype=np.uint32).view(np.float32)[0])
 if not np.isfinite(ex_arg).all():raise ValueError('nonfinite exponential argument')
 return reciprocal
def prepare_mix(logp):
 if type(logp) is not np.ndarray or logp.dtype!=np.float32 or logp.ndim<2 or not logp.flags.c_contiguous:raise ValueError('CPU float32 contiguous mixture required')
 m=logp.shape[0]
 if not 1<=m<=64 or not 1<=logp.size//m<=131072:raise ValueError('mixture shape out of scope')
 if not np.isfinite(logp).all():raise ValueError('nonfinite log probabilities; all -inf requires defined special handling')
 with np.errstate(over='ignore',invalid='ignore'):
  ex_arg=np.float32((logp-np.max(logp,axis=0,keepdims=True))*np.array([0x3fb8aa3b],dtype=np.uint32).view(np.float32)[0])
 if not np.isfinite(ex_arg).all():raise ValueError('nonfinite mixture exponential argument')
 return np.float32(math.log(m))
