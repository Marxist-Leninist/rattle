"""Offline reproducible output-row edit proposal/certification. No live model mutation."""
import hashlib, json
import numpy as np
class Rejected(ValueError):pass
def digest(a):
    a=np.ascontiguousarray(a)
    h=hashlib.sha256();h.update(str(a.dtype).encode());h.update(json.dumps(a.shape).encode());h.update(a.tobytes());return h.hexdigest()
def features(a,d):
    a=np.asarray(a,dtype=np.float64)
    if a.ndim!=2 or a.shape[1]!=d or not np.isfinite(a).all():raise Rejected("invalid features")
    return a
def proposal(retention,targets,margins,max_norm,rtol=1e-9):
    targets=np.asarray(targets,dtype=np.float64)
    if targets.ndim!=2 or not targets.shape[0]:raise Rejected("no target features")
    d=targets.shape[1];targets=features(targets,d);retention=features(retention,d)
    m=np.asarray(margins,dtype=np.float64)
    if m.shape!=(len(targets),) or not np.isfinite(m).all() or np.min(m)<=0:raise Rejected("invalid margins")
    if len(retention):
        _,s,V=np.linalg.svd(retention,full_matrices=False)
        Q=V[s>rtol*s[0]] if s[0]>0 else np.zeros((0,d))
    else:Q=np.zeros((0,d))
    A=targets-(targets@Q.T)@Q
    U,s,V=np.linalg.svd(A,full_matrices=False)
    scale=max(float(np.linalg.norm(targets,ord=2)),1e-20)
    keep=s>rtol*scale
    if not np.any(keep):raise Rejected("target confounded with protected span")
    delta=V[keep].T@((U[:,keep].T@m)/s[keep])
    if np.max(np.abs(A@delta-m))>1e-8*max(1.,float(np.max(m))):raise Rejected("inconsistent constraints")
    if not np.isfinite(delta).all() or np.linalg.norm(delta)>max_norm:raise Rejected("edit norm exceeds budget")
    return delta
def certify(row,delta,targets,minimum,retention,heldout,*,bound,heldout_bound,max_norm,step,expected_step,expected_sha):
    row=np.asarray(row);delta=np.asarray(delta,dtype=np.float64)
    if row.ndim!=1 or row.dtype not in (np.float16,np.float32,np.float64) or delta.shape!=row.shape or not np.isfinite(row).all() or not np.isfinite(delta).all():raise Rejected("invalid row or delta")
    if step!=expected_step or digest(row)!=expected_sha:raise Rejected("stale checkpoint row")
    if not np.isfinite([bound,heldout_bound,max_norm]).all() or min(bound,heldout_bound,max_norm)<0:raise Rejected("invalid limit")
    candidate=(row.astype(np.float64)+delta).astype(row.dtype)
    actual=candidate.astype(np.float64)-row.astype(np.float64)
    if not np.isfinite(candidate).all() or np.linalg.norm(actual)>max_norm:raise Rejected("actual edit norm exceeds budget")
    d=len(row);targets=features(targets,d);retention=features(retention,d);heldout=features(heldout,d)
    m=np.asarray(minimum,dtype=np.float64)
    if m.shape!=(len(targets),) or not len(targets) or not np.isfinite(m).all() or np.min(m)<=0:raise Rejected("invalid minimum")
    gains=targets@actual
    protected=float(np.max(np.abs(retention@actual),initial=0))
    held=float(np.max(np.abs(heldout@actual),initial=0))
    if np.any(gains<m):raise Rejected("target margin failed after storage cast")
    if protected>bound or held>heldout_bound:raise Rejected("retention feature gate failed")
    return candidate,{"step":step,"source_sha256":expected_sha,"delta_sha256":digest(actual),"result_sha256":digest(candidate),"target_gain_min":float(np.min(gains)),"protected_max":protected,"heldout_max":held,"norm":float(np.linalg.norm(actual)),"changed_coordinates":int(np.count_nonzero(candidate!=row)),"scope":"row logit geometry with frozen hidden features, not end-to-end generation"}
def manual_coordinate(target,margins,j):
    """Optional single-coordinate proposal; always use certify afterwards."""
    t=np.asarray(target,dtype=np.float64);m=np.asarray(margins,dtype=np.float64)
    if t.ndim!=2 or not 0<=j<t.shape[1] or np.any(t[:,j]<=0):raise Rejected("coordinate cannot satisfy positive target gains")
    d=np.zeros(t.shape[1]);d[j]=np.max(m/t[:,j]);return d

def screen_coordinates(row,targets,minimum,retention,heldout,**gate):
    """Try minimal signed single-coordinate changes; return independently certified candidates.
    This is a frozen-feature output-path screen, not causal internal-neuron localization.
    """
    t=np.asarray(targets,dtype=np.float64);m=np.asarray(minimum,dtype=np.float64)
    if t.ndim!=2 or m.shape!=(t.shape[0],) or not len(t):raise Rejected("invalid targets")
    if not np.isfinite(t).all() or not np.isfinite(m).all() or np.min(m)<=0:raise Rejected("invalid targets")
    usable=np.all(t>0,axis=0)|np.all(t<0,axis=0)
    candidates=[]
    for j in np.where(usable)[0]:
        sign=1. if t[0,j]>0 else -1.
        proposed=sign*np.max((m+1e-7)/np.abs(t[:,j]))
        if abs(proposed)>gate["max_norm"]:continue
        d=np.zeros(t.shape[1]);d[j]=proposed
        try:c,r=certify(row,d,t,m,retention,heldout,**gate)
        except Rejected:continue
        if r["changed_coordinates"]==1:candidates.append((int(j),r))
    return sorted(candidates,key=lambda x:(x[1]["norm"],x[0]))
