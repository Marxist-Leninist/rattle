# Adapter for exact byte-level wallclock study, NOT earlier subword model.
# Pinned source byte runner sample_k_euler lines 511-530, evaluate_generation 815-868.
import math
from budgeted_mixture import orchestrate,choose

def byte_schedule(model,k):
    import torch
    # Mirror exact peer float32 CPU formula. One-step is [sigma_max,0].
    idx=torch.arange(k,dtype=torch.float32)
    rho=7.0
    sigmas=(model.sigma_max**(1.0/rho)+(idx/max(1,k-1))*(model.sigma_min**(1.0/rho)-model.sigma_max**(1.0/rho)))**rho
    return sigmas.tolist()+[0.0]

def byte_next_logp(model,ctx,driver,step,draws,depth,deterministic=False,last_only=True,base_seed=5000):
    # No labels/gold tokens accepted. True-prefix and free context are both
    # provided by caller; all teacher evaluation happens after sampling.
    import torch
    if ctx.ndim!=2 or ctx.shape[1]<1 or ctx.shape[1]>64:raise ValueError("peer prefix bound")
    if deterministic and draws!=1:raise ValueError("duplicated deterministic trajectory")
    if model.raw_mode or model.sigma_max!=16.0 or model.sigma_min!=0.02:raise ValueError("stabilized peer model required")
    B,T=ctx.shape
    schedules={depth:byte_schedule(model,depth)}
    with torch.no_grad():
        def draw(sigmas,seed):
            if deterministic:
                z=torch.zeros((B,T,model.d),device=ctx.device,dtype=torch.float32)
            else:
                gen=torch.Generator(device=ctx.device).manual_seed(seed)
                z=torch.randn((B,T,model.d),generator=gen,device=ctx.device,dtype=torch.float32)*sigmas[0]
            for s_cur,s_nxt in zip(sigmas[:-1],sigmas[1:]):
                d_hat=model.denoise(ctx,z,s_cur)
                if s_nxt<=0:
                    z=d_hat
                else:
                    z=driver.run_mode(6,z,d_hat,s_nxt/s_cur-1.0,0.0)
            logits=model.logits_from_emb(z).float()
            if last_only:logits=logits[:,-1,:]
            if not torch.isfinite(logits).all():raise ValueError("nonfinite logits")
            return torch.log_softmax(logits,dim=-1)
        def merge(acc,x):
            if acc is None:return x
            if acc.shape!=x.shape:raise ValueError("shape mismatch")
            return torch.logaddexp(acc,x)
        total=orchestrate(draws,depth,step,schedules,draw,merge,base_seed,model.sigma_max,model.sigma_min)
        result=total-math.log(draws)
        mass=torch.logsumexp(result,dim=-1)
        if not torch.isfinite(result).all() or not torch.allclose(mass,torch.zeros_like(mass),atol=3e-6,rtol=0):
            raise ValueError("mixture normalization")
        return result

def byte_policy(logp,mode,generator=None):
    # Original AR nucleus T=1 p=.90; apply same to both arms.
    return choose(logp,mode,temperature=1.,top_p=.90,generator=generator)
