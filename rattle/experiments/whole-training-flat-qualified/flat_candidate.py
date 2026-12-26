"""Candidate: flatten shared-weight batched GEMMs plus scratch reuse; exact parity required."""
import numpy as np,math
import base as b
def softmax_owned(a):
 np.subtract(a,a.max(-1,keepdims=True),out=a)
 np.exp(a,out=a);np.divide(a,a.sum(-1,keepdims=True),out=a);return a
def flatmm(x,w):
 return (x.reshape(-1,x.shape[-1])@w).reshape(*x.shape[:-1],w.shape[-1])
def forward(p,a,grad=False):
 inp=a[:,:-1];target=a[:,1:];x=p['E'][inp];q=flatmm(x,p['Q']);k=flatmm(x,p['K']);v=flatmm(x,p['V'])
 z=(q@k.transpose(0,2,1))/math.sqrt(b.W);z[:,b.MASK]=-1e9;att=softmax_owned(z);mix=att@v
 h=x+flatmm(mix,p['O']);np.tanh(h,out=h)
 z2=flatmm(h,p['Y']);np.add(z2,p['bias'],out=z2);pred=softmax_owned(z2)
 ii=np.arange(len(a))[:,None];jj=np.arange(b.T)[None,:]
 loss=-np.log(np.maximum(pred[ii,jj,target],1e-12)).mean()
 if not grad:return float(loss/math.log(2))
 # pred has no remaining readers after loss; scratch can become d.
 d=pred;d[ii,jj,target]-=1;d/=len(a)*b.T;fl=lambda t:t.reshape(-1,t.shape[-1])
 gr={};gr['Y']=fl(h).T@fl(d);gr['bias']=d.sum((0,1));dh=flatmm(d,p['Y'].T);np.multiply(dh,1-h*h,out=dh);gr['O']=fl(mix).T@fl(dh);dm=flatmm(dh,p['O'].T)
 da=dm@v.transpose(0,2,1);dv=att.transpose(0,2,1)@dm
 # da is dead after its row reduction. Retain multiply and divide order.
 total=(da*att).sum(-1,keepdims=True);np.subtract(da,total,out=da);np.multiply(att,da,out=da);np.divide(da,math.sqrt(b.W),out=da);ds=da
 dq=ds@k;dk=ds.transpose(0,2,1)@q
 dx=dh+flatmm(dq,p['Q'].T)+flatmm(dk,p['K'].T)+flatmm(dv,p['V'].T)
 for key,t in [('Q',dq),('K',dk),('V',dv)]:gr[key]=fl(x).T@fl(t)
 gr['E']=np.zeros_like(p['E']);np.add.at(gr['E'],inp.ravel(),fl(dx))
 return float(loss),gr
