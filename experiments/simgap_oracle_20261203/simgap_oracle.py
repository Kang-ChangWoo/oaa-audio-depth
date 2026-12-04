#!/usr/bin/env python3
"""Sim-to-real gap oracle at TEST TIME (no training, CPU-capable): inject the MEASURED real-recording
deviations into simulated test IRs and bound how much each one can cost the paper checkpoints.

Conditions (applied to each binaural pair's waveform before the training STFT, data_0422._stft_mag):
  clean        sanity, must reproduce comparison/compare.json within subset noise
  noise        + white noise, rms 0.0076 x peak      (3dio 2026-10-23 clips: median pre-direct noise; sim 0.0011)
  lp3k         4th-order zero-phase Butterworth low-pass 3 kHz (real direct pulse 0.20 ms vs sim 0.07 ms)
  tdr1.4       tail (after direct, >= sample 97) x sqrt(1.4)  (3dio tail/direct energy ratio 0.89 vs sim 0.62)
  tdr9         tail x 3                                      (September 8-mono-ring rig: ratio ~10 vs 1.1)
  earmean      both ear spectrograms := their mean       (binaural contract: real rig has no head shadow / ILD)
  combo        noise + lp3k + tdr1.4                     (the realistic 3dio stack)
  combo_hp     combo, then the recommended 200 Hz high-pass
  combo2       noise + lp10k + tdr1.4  (realistic 3dio stack; the measured direct-pulse spectrum is broadband to ~20 kHz, so lp3k is a stress test)
  lp<N>k       generic low-pass sweep (lp6k, lp10k)
  eq3dio       measured sim->3Dio magnitude ratio (cw_realdata/aug_3dio_eq.npy, geo-mean normalised, +-10 dB) applied to every channel
  eqrand6      per-sample random smooth EQ (5 log-spaced control points, +-6 dB, fixed seed), same curve on all channels
  sweep3ms     convolve each channel with a 3 ms linear chirp 0.5-20 kHz (un-deconvolved excitation), pair peak-normalised
  floor<N>     add white noise from sample 97 on at -N dB envelope re the pair's direct peak (non-decaying floor)
  sweep3ms_floor20   both (the measured real-capture stack)
  <cond>_std / std   per-frequency (mean, std over channels x time) matched to the train-set statistics
               (cw_realdata/_trainstats_data_0422_r8.npz) after the manipulation -- the --spec-standardize remedy
  hp           200 Hz high-pass on clean sim            (cost of the recommended preprocessing)
  chanshuffle  negative control: the 8 channels permuted (fixed seed) -> should approach the prior
  prior        baseline: train-mean depth map, no model

  OMP_NUM_THREADS=10 DATA_MODULE=data_0422 python3 experiments/simgap_oracle_20261203/simgap_oracle.py \
      --run comparison/oaa_r8_fin --cond noise --every 10 --out <dir>
Writes <out>/<run_basename>__<cond>.json with the per-image cos-weighted metrics (core.metrics) over the subset.
"""
import os, sys, json, argparse, time
ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True); ap.add_argument("--cond", required=True); ap.add_argument("--every", type=int, default=10)
ap.add_argument("--out", required=True); ap.add_argument("--bs", type=int, default=4); ap.add_argument("--device", default="cpu")
ap.add_argument("--ckpt", default="best", help="best | last (file <run>/<ckpt>.pth; 'last' = end of schedule, immune to val-selection contamination)")
ap.add_argument("--save-per-image", action="store_true", help="also write <out>/<run>__<cond>_perimage.json with the subset indices and per-image cos-weighted MAE")
A = ap.parse_args()
os.environ.pop("REPLICA_SPEC_CACHE", None)                       # on-the-fly STFT so the manipulation applies
os.environ.setdefault("DATA_MODULE", "data_0422"); os.environ.setdefault("R0422_SPLIT", "off3")
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, REPO); os.chdir(REPO)
import numpy as np, torch
from scipy.signal import butter, sosfiltfilt
import data_0422 as D
from core.data import get_data_module
from core.ckpt import build
from core.metrics import MetricAccumulator
torch.manual_seed(0); np.random.seed(0)
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8"))); torch.set_num_interop_threads(1)
DIRECT_END = 97; NOISE = 0.0076
SOS_LP = butter(4, 3000, "lowpass", fs=48000, output="sos"); SOS_HP = butter(4, 200, "highpass", fs=48000, output="sos")
_orig = D._stft_mag
_EQ3 = np.load(os.path.join(REPO, "cw_realdata", "aug_3dio_eq.npy")).astype(np.float32); _EQ3 = _EQ3 / np.exp(np.log(_EQ3 + 1e-9).mean())
_CALLS = [0]
def rand_eq(sample_id, db=6.0, k=5):
    g = np.random.default_rng(1000 + sample_id); c = g.uniform(-db, db, k)
    f = np.linspace(0, 1, 256); xp = np.linspace(0, 1, k); return (10 ** (np.interp(f, xp, c) / 20)).astype(np.float32)
TS = np.load(os.path.join(REPO, "cw_realdata", "_trainstats_data_0422_r8.npz")); MU_T, SD_T = TS["mu"].astype(np.float32), TS["sd"].astype(np.float32)
def standardize(x):
    """x (B,C,256,512): per-sample, per-frequency affine match of (mean, std over channels x time) to the train stats."""
    mu = x.mean(dim=(1, 3), keepdim=True); sd = x.std(dim=(1, 3), keepdim=True) + 1e-6
    mt = torch.from_numpy(MU_T).view(1, 1, 256, 1); st = torch.from_numpy(SD_T).view(1, 1, 256, 1)
    return ((x - mu) / sd * st + mt).clamp_min(0)
def filt(w, sos):
    return torch.from_numpy(sosfiltfilt(sos, w.numpy(), axis=-1).astype(np.float32).copy())
from scipy.signal import chirp as _chirp, fftconvolve as _fftconvolve
_SWEEP = None
def sweep():
    global _SWEEP
    if _SWEEP is None:
        t = np.arange(int(0.003 * 48000)) / 48000; sw = _chirp(t, 500, t[-1], 20000, method="linear") * np.hanning(len(t)) ** 0.5
        _SWEEP = (sw / np.abs(sw).max()).astype(np.float32)
    return _SWEEP
def manip(wav2, cond):
    w = wav2.clone()
    import re as _re
    ms_ = _re.match(r"sweep(\d+(?:\.\d+)?)ms", cond)
    if ms_:
        L = float(ms_.group(1)); t = np.arange(max(2, int(L / 1000 * 48000))) / 48000
        sw = _chirp(t, 500, t[-1], 20000, method="linear") * np.hanning(len(t)) ** 0.5; sw = (sw / np.abs(sw).max()).astype(np.float32)
        y = np.stack([_fftconvolve(c.numpy(), sw)[:w.shape[1]] for c in w])
        if cond.endswith("_truedeconv"):                                 # oracle: the recorded source IS known -> Wiener-deconvolve with it
            n = int(2 ** np.ceil(np.log2(y.shape[1] + len(sw)))); S = np.fft.rfft(sw, n); H = np.conj(S) / (np.abs(S) ** 2 + 1e-3 * np.max(np.abs(S) ** 2))
            y = np.stack([np.fft.irfft(np.fft.rfft(c, n) * H, n)[:w.shape[1]] for c in y])
        w = torch.from_numpy((y / (np.abs(y).max() + 1e-12)).astype(np.float32))
    mt = _re.fullmatch(r"tail(\d+)db", cond)                                     # tail (after the direct) raised by +N dB, decay shape kept
    if mt: w[:, DIRECT_END:] *= 10 ** (int(mt.group(1)) / 20); w = w / w.abs().max().clamp_min(1e-8)
    mf = _re.search(r"floor(\d+)", cond)
    if mf:
        lvl = 10 ** (-int(mf.group(1)) / 20) * float(w.abs().max()); nz = torch.randn_like(w) * lvl; nz[:, :97] = 0; w = w + nz
    if cond in ("noise", "combo", "combo_hp", "combo2"): w = w + NOISE * torch.randn_like(w)
    if cond == "combo2": w = filt(w, butter(4, 10000, "lowpass", fs=48000, output="sos"))   # realistic stack: noise + lp10k + tdr1.4 (lp3k was a stress test, see README)
    if cond in ("lp3k", "combo", "combo_hp"): w = filt(w, SOS_LP)
    import re
    m = re.fullmatch(r"lp(\d+)k", cond)                              # generic low-pass sweep: lp6k, lp10k, ...
    if m and cond != "lp3k": w = filt(w, butter(4, 1000 * int(m.group(1)), "lowpass", fs=48000, output="sos"))
    if cond in ("tdr1.4", "combo", "combo_hp", "combo2"): w[:, DIRECT_END:] *= float(np.sqrt(1.4))
    if cond == "tdr9": w[:, DIRECT_END:] *= 3.0
    if cond in ("hp", "combo_hp"): w = filt(w, SOS_HP)
    if cond in ("selfdeconv", "srcmatch"):
        sys.path.insert(0, os.path.join(REPO, "experiments", "deconv_oracle_20261203")); from deconv import deconv_pair
        yl, yr = deconv_pair(w[0].numpy(), w[1].numpy(), 3.5, float(os.environ.get("DECONV_LAM", "1e-2")), srcmatch=(cond == "srcmatch"))
        w = torch.from_numpy(np.stack([yl, yr]))
    mag = _orig(w)
    if cond == "earmean": mag = mag.mean(0, keepdim=True).expand_as(mag).clone()
    base = cond[:-4] if cond.endswith("_std") else cond
    if base == "eq3dio": mag = mag * torch.from_numpy(_EQ3).view(1, -1, 1)
    if base == "eqrand6":
        sid = _CALLS[0] // 4; _CALLS[0] += 1                                  # 4 pose pairs per r8 sample, sequential loader
        mag = mag * torch.from_numpy(rand_eq(sid)).view(1, -1, 1)
    return mag
D._stft_mag = (lambda wav2: manip(wav2, A.cond)) if A.cond not in ("clean", "chanshuffle", "chanshuffle2", "prior", "std") else _orig
assert A.cond in ("clean", "noise", "lp3k", "tdr1.4", "tdr9", "earmean", "combo", "combo_hp", "hp", "chanshuffle", "prior", "combo2", "std", "eq3dio", "eqrand6", "eq3dio_std", "eqrand6_std", "selfdeconv", "srcmatch", "chanshuffle2") or __import__("re").fullmatch(r"(sweep\d+(?:\.\d+)?ms)?(_truedeconv)?(_?floor\d+)?", A.cond) or __import__("re").fullmatch(r"tail\d+db", A.cond) or __import__("re").fullmatch(r"lp\d+k", A.cond), A.cond
DM = get_data_module(); dev = torch.device(A.device)
ld = DM.loader("test", A.bs, False, 0, "r8"); ds = ld.dataset
idx = list(range(0, len(ds), A.every)); sub = torch.utils.data.Subset(ds, idx)
ld = torch.utils.data.DataLoader(sub, batch_size=A.bs, shuffle=False, num_workers=0)
acc = MetricAccumulator(dev); t0 = time.time()
if A.cond == "prior":
    tr = DM.loader("train", 1, False, 0, "r8").dataset
    ids = list(range(0, len(tr), max(1, len(tr) // 300)))
    dep = []; 
    for i in ids:
        s = tr.samples[i]; scene, front = s[0], s[1]
        d, m = D._load_depth(f"{D.ROOT}/{scene}/erp_depth/erp_depth_{front:03d}.npy"); dep.append(d)
    prior = torch.stack(dep).mean(0) * D.MAX_DEPTH
    with torch.no_grad():
        for b in ld: acc.update(prior.unsqueeze(0).expand(b["depth"].shape[0], -1, -1, -1), b["depth"] * D.MAX_DEPTH, b["mask"])
    params = 0.0
else:
    ck = torch.load(os.path.join(REPO, A.run, f"{A.ckpt}.pth"), map_location="cpu", weights_only=False)
    model, dmode, nch, kind, poses = build(ck["args"], DM); model.load_state_dict(ck["state_dict"]); model.to(dev).eval()
    assert kind == "spec" and nch == 8, (kind, nch)
    md = ck["args"].get("max_depth", 10.0); params = sum(p.numel() for p in model.parameters()) / 1e6
    perm = torch.randperm(8, generator=torch.Generator().manual_seed(1))
    PER = []
    with torch.no_grad():
        for b in ld:
            x = b["spec"][:, :nch].to(dev)
            if A.cond == "chanshuffle": x = x[:, perm]
            if A.cond == "chanshuffle2":                                  # strong control: per-sample derangement of the 4 yaw pairs + random L/R swap
                xs = []
                for bi in range(x.shape[0]):
                    g = torch.Generator().manual_seed(10_000 + bi + 7919 * len(xs) + int(acc.n))
                    while True:
                        d = torch.randperm(4, generator=g)
                        if bool((d != torch.arange(4)).all()): break
                    sw = torch.randint(0, 2, (4,), generator=g)
                    order = torch.cat([torch.tensor([2 * int(d[k]) + int(sw[k]), 2 * int(d[k]) + 1 - int(sw[k])]) for k in range(4)])
                    xs.append(x[bi, order])
                x = torch.stack(xs)
            if A.cond == "std" or A.cond.endswith("_std"): x = standardize(x)
            P = (model(x, view_poses=poses) if poses is not None else model(x)).float() * md
            acc.update(P, b["depth"].to(dev) * md, b["mask"].to(dev))
            if A.save_per_image:
                from core.metrics import cos_lat
                wl = cos_lat(P.shape[-2], dev).view(1, 1, -1, 1) * b["mask"].to(dev); err = (P - b["depth"].to(dev) * md).abs()
                PER += ((err * wl).flatten(1).sum(1) / wl.flatten(1).sum(1).clamp_min(1e-6)).tolist()
out = acc.result(); out.update(run=A.run, cond=A.cond, n=len(idx), every=A.every, params_m=params, seconds=time.time() - t0)
os.makedirs(A.out, exist_ok=True); fp = os.path.join(A.out, f"{os.path.basename(A.run)}__{A.cond}" + ("" if A.ckpt == "best" else f"__{A.ckpt}") + ".json")
if A.save_per_image and A.cond != "prior": json.dump(dict(idx=idx, mae=PER), open(fp.replace(".json", "_perimage.json"), "w"))
json.dump(out, open(fp, "w"), indent=1); print(f"{A.run} {A.cond:12s} n={len(idx)} MAE={out['MAE']:.4f} AbsRel={out['AbsRel']:.4f} near={out['near<3']:.3f} mid={out['mid3-6']:.3f} far={out['far>6']:.3f}  ({out['seconds']/60:.1f} min)")
