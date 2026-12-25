# Target-free budget-matched categorical mixture adapter for pinned peer sampler.
import math
ARMS=((1,32),(2,16),(4,8),(8,4),(32,1))
CHEAP_CONTROL=(1,1)
LOW_COST_CONTROLS=((1,1),(1,4),(1,8),(1,16))
def plan(draws,depth,step,base_seed=5000):
    if type(draws) is not int or type(depth) is not int or (draws,depth) not in ARMS+LOW_COST_CONTROLS:
        raise ValueError("unsupported arm")
    if type(step) is not int or not 0<=step<=4096 or type(base_seed) is not int or not 0<=base_seed<2**62:
        raise ValueError("seed/step")
    return tuple((depth,base_seed+17*step+1000003*j) for j in range(draws))
def validate_schedule(sigmas,depth,sigma_max=10.0,sigma_min=0.02):
    if len(sigmas)!=depth+1 or any(not math.isfinite(x) for x in sigmas) or sigmas[-1]!=0:
        raise ValueError("schedule")
    if abs(sigmas[0]-sigma_max)>1e-5 or not all(a>b>=0 for a,b in zip(sigmas,sigmas[1:])):
        raise ValueError("schedule endpoints/order")
    if depth>1 and abs(sigmas[-2]-sigma_min)>1e-6:raise ValueError("sigma_min")
def orchestrate(draws,depth,step,schedules,draw,merge,base_seed=5000,sigma_max=10.0,sigma_min=0.02):
    # Sequential bounded draw orchestration, one prefix shared by caller.
    p=plan(draws,depth,step,base_seed)
    validate_schedule(schedules[depth],depth,sigma_max,sigma_min)
    out=None
    for k,seed in p:out=merge(out,draw(schedules[k],seed))
    return out
def next_logp(model,h_ctx,cos,sin,driver,schedules,step,draws,depth,single_pos,base_seed=5000):
    import torch
    if single_pos!=h_ctx.shape[1]-1:raise ValueError("prefix-only single position")
    with torch.no_grad():
        def draw(sigmas,seed):
            x=model.sample_ode_logits(h_ctx,cos,sin,sigmas,driver,method="euler",
                                     single_pos=single_pos,seed=seed)[:,0,:].float()
            if not torch.isfinite(x).all():raise ValueError("nonfinite logits")
            return torch.log_softmax(x,dim=-1)
        def merge(acc,x):
            if acc is None:return x
            if acc.shape!=x.shape:raise ValueError("shape mismatch")
            return torch.logaddexp(acc,x)
        total=orchestrate(draws,depth,step,schedules,draw,merge,base_seed)
        result=total-math.log(draws)
        if not torch.isfinite(result).all():raise ValueError("nonfinite mixture")
        if not torch.allclose(torch.logsumexp(result,dim=-1),torch.zeros_like(result[:,0]),atol=3e-6,rtol=0):
            raise ValueError("mixture normalization")
        return result
def choose(logp,mode,temperature=0.8,top_p=0.9,generator=None):
    import torch
    if mode=="greedy":return logp.argmax(dim=-1,keepdim=True)
    if mode!="top_p" or not math.isfinite(temperature) or temperature<=0 or not 0<top_p<=1 or generator is None:
        raise ValueError("mode/temp/top-p/explicit RNG")
    probs=torch.softmax(logp/temperature,dim=-1)
    # Same strict previous cumulative threshold as peer; stable tie order.
    sp,idx=torch.sort(probs,descending=True,dim=-1,stable=True)
    mask=(torch.cumsum(sp,dim=-1)-sp)>top_p
    sp=sp.masked_fill(mask,0)
    z=sp.sum(dim=-1,keepdim=True)
    if not torch.isfinite(sp).all() or not (z>0).all():raise ValueError("sampling mass")
    pick=torch.multinomial(sp/z,1,generator=generator)
    return idx.gather(-1,pick)
