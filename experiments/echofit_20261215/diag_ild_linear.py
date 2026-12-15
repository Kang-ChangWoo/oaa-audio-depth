"""Post-hoc, train scenes only: linear check that interaural level follows depth through the physical headings."""
import torch, math, numpy as np
from experiments.echofit_20261215.echo_features import output_root
from experiments.echofit_20261215.forward import *
from experiments.echofit_20261215.predict import depth_batches
from experiments.echofit_20261215.train import read_echo, read_index
torch.set_num_threads(16)
c=output_root() / "echofit_cache"
z=torch.cat([b for _,b in depth_batches(c,"train")],1)[1].float(); E=read_echo(c,"train","cpu")
samp=read_index(c,False)["samples"]["train"]
keep=[i for i,(s,f) in enumerate(samp) if f%4==0]; sc=[samp[i][0] for i in keep]
scenes=sorted(set(sc)); held=set(scenes[::6]); te=torch.tensor([s in held for s in sc]); print("held-out train scenes",held)
D=z[keep]; O=E[keep].view(-1,4,2,4,BINS)
m=EchoForward(10.0); R=m.ranges(D).flatten(1)
from model.oaa import _dir_pe,_sh4_basis,_yaw_rot_inv
u=_dir_pe(*GRID,"cpu")[:,:3]
w=m.area[None]*R.clamp_min(.1)**-2*((R>0)&(R<=10))
groups=[(4,10),(10,16),(16,28),(28,48)]
def feats(heads,perm=None):
    v=u if perm is None else u[perm]
    out=[]
    for yaw in heads:
        Y=_sh4_basis(_yaw_rot_inv(v,math.radians(yaw))[...,[2,0,1]])[:,:16]
        g=[]
        for lo,hi in groups:
            s=w*((R>=lo*BIN_METRES)&(R<hi*BIN_METRES))
            a=s@Y; g.append(a[:,1:]/(a[:,:1]+1e-7))
        out.append(torch.stack(g,1))
    return torch.stack(out,1)            # n,4 slots,groups,15
ild=torch.stack([(O[:,:,0]-O[:,:,1])[...,lo:hi].mean(-1) for lo,hi in groups],2)  # n,4,groups,band
lev=torch.stack([O.mean(2)[...,lo:hi].mean(-1) for lo,hi in groups],2); lev=lev-lev.mean(1,keepdim=True)
def fit(F,y,g):
    X=F[:,:,g]; yy=y[:,:,g]
    xtr,xte=X[~te].flatten(0,1),X[te].flatten(0,1); ytr,yte=yy[~te].flatten(0,1),yy[te].flatten(0,1)
    mu=xtr.mean(0); sd=xtr.std(0)+1e-6; xtr=(xtr-mu)/sd; xte=(xte-mu)/sd; my=ytr.mean(0)
    W=torch.linalg.solve(xtr.T@xtr+10*torch.eye(15),xtr.T@(ytr-my)); p=xte@W
    return [round(float(torch.corrcoef(torch.stack([p[:,b],yte[:,b]]))[0,1]),2) for b in range(4)]
perm=torch.randperm(len(u),generator=torch.Generator().manual_seed(0))
for name,h,pm in (("physical 0/270/180/90",(0,270,180,90),None),("labels 0/90/180/270",(0,90,180,270),None),("permuted dirs",(0,270,180,90),perm)):
    F=feats(h,pm)
    for g,(lo,hi) in enumerate(groups):
        print(f"{name:22s} {lo*BIN_METRES:.1f}-{hi*BIN_METRES:.1f} m  held-out corr: ILD {fit(F,ild,g)}  slot level {fit(F,lev,g)}")
