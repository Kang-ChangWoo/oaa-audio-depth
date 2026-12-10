"""Scale for IPD_MODE=wcoh: std(magnitude plane) / std(raw wcoh planes) on train clips, plus how the
weighting treats quiet bins (CPU). Also re-measures the raw planes for comparison.
  DATA_MODULE=data_0422 python experiments/geoprior_20261208/ipd_wcoh_scale.py [n_clips]"""
import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")); sys.path.insert(0, REPO); os.chdir(REPO)
import torch, data_0422 as D
n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
ds = D._Base("train", "r8"); g = torch.Generator().manual_seed(0); idx = torch.randperm(len(ds), generator=g)[:n].tolist()
mags, raws, ws, wq, wl = [], [], [], [], []
for i in idx:
    sc, fr = ds.samples[i]; wav = D._load_wave1(f"{D.ROOT}/{sc}/audio_wav/audio_{fr:03d}.wav")
    mags.append(D._stft_mag(wav)[0]); D.IPD_MODE = "raw"; raws.append(D._stft_ipd1(wav))
    D.IPD_MODE = "wcoh"; D.IPD_W_SCALE = 1.0; x = D._stft_ipd1(wav); ws.append(x)
    m = mags[-1]; q = m <= m.quantile(0.25); l = m >= m.quantile(0.75)
    a = x.pow(2).sum(0).sqrt(); wq.append(float(a[q].mean())); wl.append(float(a[l].mean()))
M, R, Wc = torch.stack(mags), torch.stack(raws), torch.stack(ws)
print(f"n {n} std mag {M.std():.4f} std raw planes {R.std():.4f} (raw scale already applied) std wcoh {Wc.std():.4f}")
print(f"IPD_W_SCALE = {float(M.std() / Wc.std()):.4f}")
print(f"wcoh |plane| in the quietest 25% of magnitude bins {sum(wq)/n:.4f} vs loudest 25% {sum(wl)/n:.4f}")
print(f"raw |plane| is constant {float(R.pow(2).sum(1).sqrt().mean()):.4f} everywhere")
