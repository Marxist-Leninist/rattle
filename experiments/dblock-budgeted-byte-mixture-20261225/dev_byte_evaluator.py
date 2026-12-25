# Dev-only evaluator for pinned latest byte study. No model load or GPU job on import.
import hashlib,math,time
DEV_SHA="714a24a5de7459876f7cfdc64837e551dd7cde2a51f95b763ee083fff273e307"
TEST_SHA="aca2f46735043bcfd0a44eca981d04627b9cdf74c4c9a04bf0856d04066f58fc"
TRAIN_SHA="c58d555a94ada0882d1e8c0b3dc7ba68e1c269da5ad9e7a057300245d130c4e8"
def require_dev(raw):
    if type(raw) is not bytes or hashlib.sha256(raw).hexdigest()!=DEV_SHA:
        raise ValueError("not exact pinned validation split")
    if len(raw)<=81:raise ValueError("short validation split")
    return raw
def diversity(rows):
    out={}
    for n in (2,3,4):
        all_grams=set();reps=tot=0
        for r in rows:
            seen=set()
            for j in range(len(r)-n+1):
                k=tuple(r[j:j+n]);all_grams.add(k)
                reps+=k in seen;seen.add(k);tot+=1
        out[f"distinct_{n}"]=len(all_grams)/max(1,tot)
        out[f"repeat_{n}"]=reps/max(1,tot)
    return out
def utf8_fraction(rows):
    ok=0
    for r in rows:
        try:bytes(r).decode("utf-8");ok+=1
        except UnicodeDecodeError:pass
    return ok/max(1,len(rows))
def band_mean(losses):
    # losses shape [B,48], actual values nats
    return {f"{a+1}-{b}":float(losses[:,a:b].mean().item())/math.log(2) for a,b in ((0,8),(8,24),(24,48))}
def evaluate_dev(model,teacher,driver,raw_dev,device,is_dblock,draws,depth,deterministic,mode,seed):
    # Call only after separately verified checkpoint and runtime preflight.
    # Actual native driver is needed for the pinned byte denoiser; no CPU fallback claimed.
    import torch
    import torch.nn.functional as F
    from byte_budgeted_mixture import byte_next_logp,byte_policy
    raw_dev=require_dev(raw_dev)
    model.eval();teacher.eval()
    ids=torch.frombuffer(bytearray(raw_dev),dtype=torch.uint8).to(torch.long)
    g=torch.Generator().manual_seed(2026)
    starts=torch.randint(0,len(ids)-32-48-1,(24,),generator=g)
    gold=torch.stack([ids[int(i):int(i)+80] for i in starts]).to(device)
    prompts=gold[:,:32]
    def sync():
        if torch.device(device).type=="cuda":torch.cuda.synchronize(device)
    def lp(ctx,step):
        if is_dblock:
            return byte_next_logp(model,ctx,driver,step,draws,depth,deterministic,True,base_seed=seed)
        logits=model(ctx)[:,-1,:].float()
        return torch.log_softmax(logits,dim=-1)
    with torch.no_grad():
        # True prefix raw categorical score, no target given to model/sampler.
        true_losses=[]
        for step in range(48):
            ctx=gold[:,:32+step][:,-64:];logp=lp(ctx,step)
            y=gold[:,32+step]
            true_losses.append(-logp.gather(-1,y[:,None]).squeeze(-1))
        true_nats=torch.stack(true_losses,dim=1)
        # Free rollout with separate explicit categorical RNG. Reset same
        # seed across arms to enable paired protocol, not shared target.
        sampler=torch.Generator(device=device).manual_seed(seed+1234567)
        seq=prompts.clone()
        if torch.device(device).type=="cuda":torch.cuda.reset_peak_memory_stats(device)
        sync();t0=time.perf_counter()
        for step in range(48):
            logp=lp(seq[:,-64:],step)
            nxt=byte_policy(logp,mode,generator=sampler)
            seq=torch.cat([seq,nxt],dim=1)
        sync();elapsed=time.perf_counter()-t0
        peak=torch.cuda.max_memory_allocated(device) if torch.device(device).type=="cuda" else None
        def teacher_losses(seq):
            logits=teacher(seq[:,:-1])[:,31:,:].float()
            return F.cross_entropy(logits.reshape(-1,256),seq[:,32:].reshape(-1),reduction="none").reshape(-1,48)
        gen=teacher_losses(seq);real=teacher_losses(gold)
        cont=seq[:,32:].cpu().tolist();full=seq.cpu().tolist()
    return dict(split="validation",split_sha=DEV_SHA,starts=starts.tolist(),draws=draws,depth=depth,deterministic=deterministic,mode=mode,seed=seed,
        true_prefix_bpb=float(true_nats.mean().item())/math.log(2),true_prefix_bands=band_mean(true_nats),
        teacher_gen_bpb=float(gen.mean().item())/math.log(2),teacher_real_bpb=float(real.mean().item())/math.log(2),teacher_gen_bands=band_mean(gen),
        utf8_full=utf8_fraction(full),utf8_cont=utf8_fraction(cont),gen_ms_per_byte=elapsed*1000/(24*48),peak_allocated_bytes=peak,
        denoiser_calls_per_output=draws*depth if is_dblock else 0,**diversity(cont))
