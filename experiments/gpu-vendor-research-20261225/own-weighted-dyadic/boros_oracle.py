"""Independent binary64 native Boros replay smoke of weighted dyad and decay algebra.
Not actual 4.93M training, not FP32 bit parity, not GPU. Native Boros graph worker mandatory."""
import boros as b
import json
def main():
    b.manual_seed(31)
    n,c=8,3;en=b.randn(n,c);target=b.randn(n,c);w=b.tensor([[.1,.2,.3],[.2,.3,.4],[.3,.4,.5]],requires_grad=True);gate=b.randn(n,c,requires_grad=True);decay=b.tensor([-3.0,-4.0],requires_grad=True)
    rows=[]
    for i in range(n):
        x=b.zeros(c)
        for s,d in enumerate((1,2,4)):
            if i>=d:x=x+en[i-d]*w[s]
        rows.append(x)
    mixed=b.stack(rows)
    dyad=(gate.sigmoid()*mixed-target).square().mean()
    age=b.tensor([[max(0,i-j) for j in range(n)] for i in range(n)])
    slope=(1+decay.exp()).log()
    mask=-slope.reshape(2,1,1)*age
    temporal=(mask+.2).square().mean()
    opt=b.optim.AdamW([w,gate,decay],lr=.001)
    with b.session():
        run=opt.run(dyad+temporal,repeat=4)
        assert run.verify()
        head=run.save('boros-dyad-decay-smoke.bgraph')
    print(json.dumps({'losses':run.losses,'replay_verified':True,'head':head}))
if __name__=='__main__':main()
