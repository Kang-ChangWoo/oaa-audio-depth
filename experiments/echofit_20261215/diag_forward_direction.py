"""Post-hoc, train scenes only: does S learn direction? Arguments: asrun|shared, CPU threads."""
import torch, math, time, sys
from experiments.echofit_20261215.echo_features import output_root
from torch import nn
from torch.nn import functional as F
from experiments.echofit_20261215 import forward as fw
from experiments.echofit_20261215.forward import *
from experiments.echofit_20261215.predict import depth_batches
from experiments.echofit_20261215.train import read_echo, read_index
torch.set_num_threads(int(sys.argv[2]))
c=output_root() / "echofit_cache"
z=torch.cat([b for _,b in depth_batches(c,"train")],1)[1].float(); E=read_echo(c,"train","cpu")
samp=read_index(c,False)["samples"]["train"]; scenes=sorted({s for s,_ in samp}); held=set(scenes[::6])
te=torch.tensor([i for i,(s,f) in enumerate(samp) if s in held and (f//4)%2==0]); tr=torch.tensor([i for i,(s,_) in enumerate(samp) if s not in held])
class Shared(EchoForward):
    """Same parts, but the delay network is shared by the 8 channels and has a direct path from each channel's own arrivals."""
    def __init__(s,md):
        super().__init__(md); w=48
        s.window=nn.Conv1d(4,w,5,padding=2); s.out=nn.Conv1d(w,8,1); nn.init.zeros_(s.out.bias); s.skip=nn.Parameter(torch.full((4,1),.5))
    def forward(s,depth,ear=None):
        r=s.ranges(depth); h=s.splat(r,s.ray_energy(r),s.ear_power() if ear is None else ear)
        x=((h+1e-5).log()+8)/4; B=len(x); x=x.reshape(B*8,4,BINS)
        y=F.silu(s.window(x))
        for d,l in zip(DILATIONS,s.late): y=y+F.silu(l(F.pad(y,(4*d,0))))
        o,v=s.out(y).chunk(2,1); o=o+s.skip*x
        return s.train_mean+o.reshape(B,32,BINS), .1+F.softplus(v).reshape(B,32,BINS)
def ev(m):
    with torch.no_grad(): out=[m(d) for d in z[te].split(32)]
    mu=torch.cat([o[0] for o in out]); nll=float(torch.cat([misfit(o,e) for o,e in zip(out,E[te].split(32))]).mean())
    P=mu.view(-1,4,2,4,BINS); O=E[te].view(-1,4,2,4,BINS); k=torch.tensor([samp[i][1]%4 for i in te]); res=[]
    for lo,hi in ((4,10),(10,16),(16,28),(28,48)):
        f=lambda x:(x[:,:,0]-x[:,:,1])[...,lo:hi].mean(-1).mean(-1)
        res.append([round(float(torch.corrcoef(torch.stack([f(P)[k==q].flatten(),f(O)[k==q].flatten()]))[0,1]),2) for q in range(4)])
    ev=1-float(((mu-E[te])**2).sum()/((m.train_mean-E[te])**2).sum())
    return f"held NLL {nll:.4f} expl.var {ev:.3f} ILD corr by range (per front yaw 0..3) {res}"
kind=sys.argv[1]; torch.manual_seed(0)
m=(Shared if kind=="shared" else EchoForward)(10.0); m.train_mean.copy_(E[tr].mean(0,keepdim=True))
print(kind,"params",parameter_count(m),flush=True)
opt=torch.optim.Adam(m.parameters(),lr=.002); g=torch.Generator().manual_seed(0); t=time.time(); n=0
while n<600:
    for ids in tr[torch.randperm(len(tr),generator=g)].split(16):
        loss=misfit(m(z[ids]),E[ids]).mean(); opt.zero_grad(); loss.backward(); opt.step(); n+=1
        if n in (100,300,600): print(kind,n,f"{time.time()-t:.0f}s",ev(m),flush=True)
        if n>=600: break
print(kind,"left coef (degree 1, + = left) ears x bands",m.ear_coeffs[:,:,1].detach().numpy().round(2).tolist())
