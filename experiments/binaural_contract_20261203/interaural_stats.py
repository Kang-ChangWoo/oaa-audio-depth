#!/usr/bin/env python3
"""Interaural-cue statistics, real binaural captures vs Replica training pairs (binaural contract check).

Per (L,R) pair, after placing the direct arrival at sample 49 and cutting WINDOW samples (the training
contract), measures: broadband ILD = 20log10(rms_L/rms_R) [dB]; band ILDs (0.5-2 k, 2-8 k, 8-16 kHz) from the
magnitude spectra of the same window; ITD of the direct arrival from the cross-correlation peak of the first
3 ms [samples @48 k]; and the correlation between the two ears' log-magnitude spectrograms (interaural
coherence of the training input).  Real: data_main*/<capture>/<scene>/mono_audio per-heading ear files
(48 kHz float). Sim: $REPLICA_ROOT/<train scene>/audio_wav/audio_*.wav (stereo, already direct@49).

  DATA_MODULE=data_0422 python3 experiments/binaural_contract_20261203/interaural_stats.py \
      --real cw_realdata/data_main5/hear360_v4_1104 --n-sim 200 --out <dir>
"""
import os, sys, json, glob, argparse
import numpy as np, torch, soundfile as sf
from scipy.signal import butter, sosfiltfilt
ap = argparse.ArgumentParser(); ap.add_argument("--real", required=True); ap.add_argument("--n-sim", type=int, default=200); ap.add_argument("--out", required=True)
A = ap.parse_args(); REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, REPO); os.chdir(REPO)
os.environ.setdefault("DATA_MODULE", "data_0422"); os.environ.setdefault("R0422_SPLIT", "off3")
import data_0422 as D
W = D.WINDOW; FS = 48000; DIRECT_AT = 49
BANDS = [("0.5-2k", 500, 2000), ("2-8k", 2000, 8000), ("8-16k", 8000, 16000)]
SOS = {n: butter(4, [lo, hi], "bandpass", fs=FS, output="sos") for n, lo, hi in BANDS}
def find_direct(x):
    a = np.abs(x); on = int(np.argmax(a > 0.5 * a.max())); return on + int(np.argmax(a[on:on + 48]))
def align(x, pk):
    s = pk - DIRECT_AT
    if s < 0: x = np.concatenate([np.zeros(-s, np.float32), x]); s = 0
    seg = x[s:s + W]; return np.pad(seg, (0, W - len(seg))) if len(seg) < W else seg
def feats(L, R):
    pk = find_direct(L + R)                                     # common onset (training: both ears at 49)
    l, r = align(L, pk), align(R, pk); sc = max(np.abs(l).max(), np.abs(r).max()) + 1e-9; l, r = l / sc, r / sc
    rms = lambda v: np.sqrt((v ** 2).mean() + 1e-12)
    f = dict(ILD=20 * np.log10(rms(l) / rms(r)))
    for n in SOS: f["ILD_" + n] = 20 * np.log10(rms(sosfiltfilt(SOS[n], l)) / rms(sosfiltfilt(SOS[n], r)))
    d0, d1 = max(0, DIRECT_AT - 20), DIRECT_AT + 130                # first ~3 ms around the direct arrival
    cc = np.correlate(l[d0:d1], r[d0:d1], "full"); f["ITD_smp"] = int(np.argmax(cc) - (d1 - d0 - 1))
    mag = D._stft_mag(torch.from_numpy(np.stack([l, r]).astype(np.float32))).numpy()
    lm = np.log(mag + 1e-4); f["coh_logmag"] = float(np.corrcoef(lm[0].ravel(), lm[1].ravel())[0, 1])
    f["tail_direct"] = float(((l[97:] ** 2).sum() + (r[97:] ** 2).sum()) / ((l[:97] ** 2).sum() + (r[:97] ** 2).sum() + 1e-12))
    return {k: (int(v) if isinstance(v, (int, np.integer)) else float(v)) for k, v in f.items()}
real = []
for man in sorted(glob.glob(os.path.join(A.real, "*", "mono_audio", "manifest.json"))):
    sc = man.split("/")[-3]; md = json.load(open(man)); byh = {}
    for e in md: byh.setdefault(e["heading_deg"], {})[e["ear"]] = os.path.join(os.path.dirname(man), e["file"])
    for h, ears in sorted(byh.items()):
        if "left" in ears and "right" in ears:
            L, _ = sf.read(ears["left"], dtype="float32"); R, _ = sf.read(ears["right"], dtype="float32")
            real.append(dict(scene=sc, heading=h, **feats(L[:, 0] if L.ndim > 1 else L, R[:, 0] if R.ndim > 1 else R)))
sim = []; rng = np.random.default_rng(0)
tr = D._index("train"); pick = rng.choice(len(tr), size=min(A.n_sim, len(tr)), replace=False)
for i in pick:
    scn, step = tr[i]; y, _ = sf.read(f"{D.ROOT}/{scn}/audio_wav/audio_{step:03d}.wav", dtype="float32", always_2d=True)
    sim.append(dict(scene=scn, heading=step, **feats(y[:, 0], y[:, 1])))
os.makedirs(A.out, exist_ok=True); json.dump(dict(real=real, sim=sim), open(f"{A.out}/interaural_stats.json", "w"), indent=1)
keys = ["ILD"] + ["ILD_" + n for n, _, _ in BANDS] + ["ITD_smp", "coh_logmag", "tail_direct"]
print(f"{'stat':12s} {'real med':>9s} {'real |med|':>10s} {'real IQR':>9s} | {'sim med':>8s} {'sim |med|':>9s} {'sim IQR':>8s}   n_real={len(real)} n_sim={len(sim)}")
rows = {}
for k in keys:
    a = np.array([x[k] for x in real], float); b = np.array([x[k] for x in sim], float)
    q = lambda v: np.percentile(v, 75) - np.percentile(v, 25)
    rows[k] = dict(real_med=float(np.median(a)), real_absmed=float(np.median(np.abs(a))), real_iqr=float(q(a)), sim_med=float(np.median(b)), sim_absmed=float(np.median(np.abs(b))), sim_iqr=float(q(b)))
    print(f"{k:12s} {np.median(a):9.3f} {np.median(np.abs(a)):10.3f} {q(a):9.3f} | {np.median(b):8.3f} {np.median(np.abs(b)):9.3f} {q(b):8.3f}")
json.dump(rows, open(f"{A.out}/interaural_summary.json", "w"), indent=1)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, len(keys), figsize=(3.2 * len(keys), 3.2))
for ax, k in zip(axes, keys):
    a = [x[k] for x in real]; b = [x[k] for x in sim]
    ax.hist([b, a], bins=25, density=True, label=["sim (Replica train)", "real (3Dio capture)"], alpha=.8); ax.set_title(k, fontsize=9); ax.tick_params(labelsize=7)
axes[0].legend(fontsize=7); fig.suptitle("Interaural cues after the training alignment/normalisation: real binaural capture vs Replica training pairs", fontsize=9)
fig.tight_layout(); fig.savefig(f"{A.out}/fig_interaural.png", dpi=120); print("saved", f"{A.out}/fig_interaural.png")
