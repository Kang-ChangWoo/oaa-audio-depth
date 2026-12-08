"""Physical sanity checks for the range-support interface (CPU, raw wavs + depth, no model).
A: first-echo onset range vs nearest-surface (2nd-percentile) depth. B: early-echo ILD vs
log-depth asymmetry between opposite hemispheres, scanned over azimuth, with a permutation null.
  REPLICA_ROOT=<replica_0422 root> python experiments/geoprior_20261208/physcheck_onset_ild.py
"""
import numpy as np, soundfile as sf, glob, os
from scipy.stats import spearmanr
from scipy.signal import hilbert
R=os.environ["REPLICA_ROOT"]; SR=48000; C=343.
scs=["apartment_0","frl_apartment_0","office_0","room_0"]
rows=[]; 
for sc in scs:
    n=len(glob.glob(f"{R}/{sc}/audio_wav/*.wav"))
    for i in range(0,min(n,400),5):
        y,sr=sf.read(f"{R}/{sc}/audio_wav/audio_{i:03d}.wav",frames=2799,dtype="float32",always_2d=True)
        d=np.load(f"{R}/{sc}/erp_depth/erp_depth_{i:03d}.npy")
        rows.append((sc,i,y,d,sr))
print("n",len(rows),"sr",rows[0][4],"wav shape",rows[0][2].shape,"depth",rows[0][3].shape)
pk=[int(np.abs(y).sum(1).argmax()) for _,_,y,_,_ in rows]
ef=[float((y[40:112]**2).sum()/(y**2).sum()) for _,_,y,_,_ in rows]
print("direct peak sample: min/med/max",min(pk),np.median(pk),max(pk)," energy frac in [40:112]: med %.2f min %.2f max %.2f"%(np.median(ef),min(ef),max(ef)))
# Check A: first-echo onset range vs nearest-surface depth
on=[];dmin=[];dmed=[];cent=[]
for sc,i,y,d,_ in rows:
    e=np.abs(hilbert(y.mean(1))); e[:120]=0   # skip direct (120 smp = 0.43 m)
    k=np.argmax(e>0.25*e.max()); on.append(k/SR*C/2)
    t=np.arange(len(e))/SR*C/2; cent.append((t*e**2).sum()/(e**2).sum())
    m=(d>0)&np.isfinite(d); lat=np.linspace(np.pi/2,-np.pi/2,d.shape[0])[:,None]*np.ones((1,d.shape[1]))
    dmin.append(np.percentile(d[m],2)); dmed.append(np.median(np.clip(d[m],0,10)))
print("A: spearman(first-echo onset range, 2nd-pct depth)=%.3f ; onset med %.2f m, depth p2 med %.2f m, median |diff| %.2f m"%(spearmanr(on,dmin)[0],np.median(on),np.median(dmin),np.median(np.abs(np.array(on)-np.array(dmin)))))
print("A2: spearman(energy-centroid range, median depth)=%.3f"%spearmanr(cent,dmed)[0])
# Check B: early-echo ILD (L-R, dB) vs depth asymmetry between opposite hemispheres, scanned over azimuth
ild=[];prof=[]
for sc,i,y,d,_ in rows:
    e=(y[120:1680]**2).sum(0)   # echoes within 0.43..6 m round trip
    ild.append(10*np.log10(e[0]/e[1]))
    dd=np.clip(np.where((d>0)&np.isfinite(d),d,np.nan),0,10)[128:384]  # |lat|<45deg
    prof.append(np.nanmean(np.log(dd).reshape(256,32,32),axis=(0,2)))   # 32 azimuth cells
ild=np.array(ild);prof=np.array(prof)
print("ILD early dB: mean %.2f std %.2f"%(ild.mean(),ild.std()))
res=[]
for s in range(32):
    p=np.roll(prof,-s,1); asym=np.nanmean(p[:,:16],1)-np.nanmean(p[:,16:],1)  # hemisphere starting at col s minus opposite
    res.append(spearmanr(ild,asym)[0])
print("B: spearman(ILD_L-R, log-depth hemi asymmetry) per hemisphere start col (11.25deg steps):"); print(np.round(res,2))
# per-cell: correlation of ILD with single 11.25deg cell depth minus antipodal cell
res2=[spearmanr(ild,prof[:,s]-prof[:,(s+16)%32],nan_policy='omit')[0] for s in range(32)]
print("B2: per-cell (cell minus antipode):");print(np.round(res2,2))
# permutation null: shuffle depth across samples
rng=np.random.default_rng(0);null=[]
for _ in range(200):
    pp=prof[rng.permutation(len(prof))]; null.append(max(abs(spearmanr(ild,np.nanmean(np.roll(pp,-s,1)[:,:16],1)-np.nanmean(np.roll(pp,-s,1)[:,16:],1))[0]) for s in range(0,32,4)))
print("null max|rho| 95pct: %.3f"%np.percentile(null,95))

print("nan cells frac %.3f"%np.isnan(prof).mean())
# within-scene version of A (remove scene confound) and A against hemisphere-agnostic alternatives
on=np.array(on);dmin=np.array(dmin);sc_=np.array([r[0] for r in rows])
for c in scs:
    m=sc_==c; print("A within",c,"rho=%.3f n=%d"%(spearmanr(on[m],dmin[m])[0],m.sum()))
