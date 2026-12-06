#!/usr/bin/env python3
"""Sim-to-real gap oracle at TEST TIME (no training, CPU-capable): inject the MEASURED real-recording
deviations into simulated test IRs and bound how much each one can cost the paper checkpoints.

Conditions (applied to each binaural pair's waveform before the active data module's training STFT):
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
  sweep3ms_selfdeconv  apply the 3 ms chirp, then estimate and invert one source per binaural pair
  floor<N>     add white noise from sample 97 on at -N dB envelope re the pair's direct peak (non-decaying floor)
  sweep3ms_floor20   both (the measured real-capture stack)
  yawshuffle / earswap  audit #10 controls: derange the 4 yaw pairs only (L/R kept) / swap L and R in every pair (yaws kept)
  <cond>_std / std   per-frequency (mean, std over channels x time) matched to the train-set statistics
               (cw_realdata/_trainstats_<data module>_r8.npz) after the manipulation -- the --spec-standardize remedy
  hp           200 Hz high-pass on clean sim            (cost of the recommended preprocessing)
  chanshuffle  negative control: the 8 channels permuted (fixed seed) -> should approach the prior
  prior        baseline: train-mean depth map, no model

  OMP_NUM_THREADS=10 DATA_MODULE=data_0422 python3 experiments/simgap_oracle_20261203/simgap_oracle.py \
      --run comparison/oaa_r8_fin --cond noise --every 10 --out <dir>
Writes <out>/<run_basename>__<cond>.json with the per-image cos-weighted metrics (core.metrics) over the subset.
Use --subset <file> to supply one index from the selected split per line instead of using --every.
"""
import os, sys, json, argparse, re, time
from pathlib import Path

os.environ.pop("REPLICA_SPEC_CACHE", None)  # on-the-fly STFT so the manipulation applies
os.environ.pop("MP3D_SPEC_CACHE", None)
os.environ.setdefault("DATA_MODULE", "data_0422"); os.environ.setdefault("R0422_SPLIT", "off3")
REPO = str(Path(__file__).resolve().parents[2]); sys.path.insert(0, REPO)
import numpy as np, torch
from scipy.signal import butter, chirp, fftconvolve, sosfiltfilt
from core.data import get_data_module
from core.ckpt import build
from core.metrics import MetricAccumulator
D = get_data_module()
DIRECT_END = 97; NOISE = 0.0076
SOS_LP = butter(4, 3000, "lowpass", fs=D.SR, output="sos"); SOS_HP = butter(4, 200, "highpass", fs=D.SR, output="sos")
_EQ3 = np.load(os.path.join(REPO, "cw_realdata", "aug_3dio_eq.npy")).astype(np.float32); _EQ3 = _EQ3 / np.exp(np.log(_EQ3 + 1e-9).mean())
def rand_eq(sample_id, db=6.0, k=5):
    g = np.random.default_rng(1000 + sample_id); c = g.uniform(-db, db, k)
    f = np.linspace(0, 1, 256); xp = np.linspace(0, 1, k); return (10 ** (np.interp(f, xp, c) / 20)).astype(np.float32)
TRAINSTATS = os.environ.get("TRAINSTATS", f"cw_realdata/_trainstats_{D.__name__}_r8.npz")
TS = np.load(os.path.join(REPO, TRAINSTATS))   # audit #7: TRAINSTATS=<npz> selects the scene-balanced file
MU_T, SD_T = TS["mu"].astype(np.float32), TS["sd"].astype(np.float32)
def standardize(x):
    """x (B,C,256,512): per-sample, per-frequency affine match of (mean, std over channels x time) to the train stats."""
    mu = x.mean(dim=(1, 3), keepdim=True); sd = x.std(dim=(1, 3), keepdim=True) + 1e-6
    mt = torch.from_numpy(MU_T).view(1, 1, 256, 1); st = torch.from_numpy(SD_T).view(1, 1, 256, 1)
    return ((x - mu) / sd * st + mt).clamp_min(0)
def filt(w, sos):
    return torch.from_numpy(sosfiltfilt(sos, w.numpy(), axis=-1).astype(np.float32).copy())


def gaussian_noise(shape, sample_id, pair_id, stream):
    rng = np.random.default_rng([sample_id, pair_id, stream])
    return torch.from_numpy(rng.standard_normal(shape, dtype=np.float32))


def manip(wav2, cond, sample_id, pair_id):
    w = wav2.clone()
    ms_ = re.match(r"sweep(\d+(?:\.\d+)?)ms", cond)
    if ms_:
        L = float(ms_.group(1)); t = np.arange(max(2, int(L / 1000 * D.SR))) / D.SR
        sw = chirp(t, 500, t[-1], 20000, method="linear") * np.hanning(len(t)) ** 0.5; sw = (sw / np.abs(sw).max()).astype(np.float32)
        y = np.stack([fftconvolve(c.numpy(), sw)[:w.shape[1]] for c in w])
        if cond.endswith("_truedeconv"):                                 # oracle: the recorded source IS known -> Wiener-deconvolve with it
            n = int(2 ** np.ceil(np.log2(y.shape[1] + len(sw)))); S = np.fft.rfft(sw, n); H = np.conj(S) / (np.abs(S) ** 2 + 1e-3 * np.max(np.abs(S) ** 2))
            y = np.stack([np.fft.irfft(np.fft.rfft(c, n) * H, n)[:w.shape[1]] for c in y])
        w = torch.from_numpy((y / (np.abs(y).max() + 1e-12)).astype(np.float32))
    mt = re.fullmatch(r"tail(\d+)db", cond)                                     # tail (after the direct) raised by +N dB, decay shape kept
    if mt: w[:, DIRECT_END:] *= 10 ** (int(mt.group(1)) / 20); w = w / w.abs().max().clamp_min(1e-8)
    mf = re.search(r"floor(\d+)", cond)
    if mf:
        lvl = 10 ** (-int(mf.group(1)) / 20) * float(w.abs().max())
        nz = gaussian_noise(w.shape, sample_id, pair_id, stream=1) * lvl
        nz[:, :DIRECT_END] = 0
        w = w + nz
    if cond in ("noise", "combo", "combo_hp", "combo2"):
        w = w + NOISE * gaussian_noise(w.shape, sample_id, pair_id, stream=0)
    if cond == "combo2": w = filt(w, butter(4, 10000, "lowpass", fs=D.SR, output="sos"))   # realistic stack: noise + lp10k + tdr1.4 (lp3k was a stress test, see README)
    if cond in ("lp3k", "combo", "combo_hp"): w = filt(w, SOS_LP)
    m = re.fullmatch(r"lp(\d+)k", cond)                              # generic low-pass sweep: lp6k, lp10k, ...
    if m and cond != "lp3k": w = filt(w, butter(4, 1000 * int(m.group(1)), "lowpass", fs=D.SR, output="sos"))
    if cond in ("tdr1.4", "combo", "combo_hp", "combo2"): w[:, DIRECT_END:] *= float(np.sqrt(1.4))
    if cond == "tdr9": w[:, DIRECT_END:] *= 3.0
    if cond in ("hp", "combo_hp"): w = filt(w, SOS_HP)
    if cond in ("selfdeconv", "srcmatch", "sweep3ms_selfdeconv"):
        from experiments.deconv_oracle_20261203.deconv import deconv_pair
        yl, yr = deconv_pair(w[0].numpy(), w[1].numpy(), 3.5, float(os.environ.get("DECONV_LAM", "1e-2")), srcmatch=(cond == "srcmatch"))
        w = torch.from_numpy(np.stack([yl, yr]))
    mag = D._stft_mag(w)
    if cond == "earmean": mag = mag.mean(0, keepdim=True).expand_as(mag).clone()
    base = cond[:-4] if cond.endswith("_std") else cond
    if base == "eq3dio": mag = mag * torch.from_numpy(_EQ3).view(1, -1, 1)
    if base == "eqrand6":
        mag = mag * torch.from_numpy(rand_eq(sample_id)).view(1, -1, 1)
    return mag


class OracleSubset(torch.utils.data.Dataset):
    def __init__(self, dataset, indices, condition):
        self.dataset, self.indices, self.condition = dataset, indices, condition

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        sample_id = self.indices[position]  # same full-dataset index RotSet emits as "idx"

        def spec1(scene, step, dual=False):
            if dual:
                raise ValueError("capture-defect scoring requires the single-resolution spectrogram")
            wave = D._load_wave1(f"{D.ROOT}/{scene}/audio_wav/audio_{step:03d}.wav")
            return manip(wave, self.condition, sample_id, step % 4)

        original_spec1 = D._spec1
        D._spec1 = spec1
        try:
            sample = self.dataset[sample_id]
        finally:
            D._spec1 = original_spec1
        assert sample["idx"] == sample_id
        return sample


def shuffle_order(sample_id, yaw_only=False, ear_only=False):
    """chanshuffle2: per-sample derangement of the 4 yaw pairs + random L/R swap per pair.
    audit #10 controls: yawshuffle = derangement only (ear identity kept); earswap = L/R swapped in every pair (yaw kept)."""
    rng = torch.Generator().manual_seed(10_000 + sample_id)
    if ear_only:
        return torch.stack((2 * torch.arange(4) + 1, 2 * torch.arange(4)), dim=1).flatten()
    while True:
        yaw = torch.randperm(4, generator=rng)
        if (yaw != torch.arange(4)).all():
            break
    swap = torch.zeros(4, dtype=torch.long) if yaw_only else torch.randint(0, 2, (4,), generator=rng)
    return torch.stack((2 * yaw + swap, 2 * yaw + 1 - swap), dim=1).flatten()


def read_subset(path, size):
    indices = [int(line) for line in path.read_text().splitlines()]
    if not indices or len(set(indices)) != len(indices) or any(not 0 <= i < size for i in indices):
        raise ValueError("expected unique split indices within the dataset")
    return indices


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--cond", required=True); ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--subset", type=Path, help="file with one index from the selected split per line; overrides --every")
    ap.add_argument("--split", default="test", choices=["val", "test"], help="dataset split to score (val for development gates, test for final numbers)")
    ap.add_argument("--out", required=True); ap.add_argument("--bs", type=int, default=4); ap.add_argument("--device", default="cpu")
    ap.add_argument("--ckpt", default="best", help="best | last (file <run>/<ckpt>.pth; 'last' = end of schedule, immune to val-selection contamination)")
    ap.add_argument("--save-per-image", action="store_true", help="also write <out>/<run>__<cond>_perimage.json with the subset indices and per-image cos-weighted MAE")
    A = ap.parse_args()

    if A.subset:
        A.subset = A.subset.resolve()
    elif A.every < 1:
        ap.error("--every must be positive")

    os.chdir(REPO)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    torch.set_num_interop_threads(1)
    intact = ("clean", "chanshuffle", "chanshuffle2", "yawshuffle", "earswap", "prior", "std")
    named = intact + ("noise", "lp3k", "tdr1.4", "tdr9", "earmean", "combo", "combo_hp", "hp",
                      "combo2", "eq3dio", "eqrand6", "eq3dio_std", "eqrand6_std", "selfdeconv",
                      "srcmatch", "sweep3ms_selfdeconv")
    pattern = r"(sweep\d+(?:\.\d+)?ms(?:_truedeconv)?(?:_?floor\d+)?|floor\d+|tail\d+db|lp\d+k)"
    # cycle 21: <cond>_selfstd = standardise the PERTURBED spectrograms to the manifest's OWN per-frequency statistics
    # (label-free, training-free "test-device standardisation" baseline); clean_selfstd = the same on clean inputs.
    selfstd = A.cond.endswith("_selfstd"); base_cond = A.cond[:-len("_selfstd")] if selfstd else A.cond
    if base_cond not in named and not re.fullmatch(pattern, base_cond):
        ap.error(f"unknown condition: {A.cond}")
    dev = torch.device(A.device)
    ds = D.loader(A.split, A.bs, False, 0, "r8").dataset
    try:
        idx = read_subset(A.subset, len(ds)) if A.subset else list(range(0, len(ds), A.every))
    except (OSError, ValueError) as exc:
        ap.error(f"invalid subset {A.subset}: {exc}")
    sub = torch.utils.data.Subset(ds, idx) if base_cond in intact else OracleSubset(ds, idx, base_cond)
    ld = torch.utils.data.DataLoader(sub, batch_size=A.bs, shuffle=False, num_workers=0)
    if selfstd:                                                      # pre-pass: manifest's own per-frequency mean/std
        global MU_T, SD_T
        n = 0; s1 = torch.zeros(256, dtype=torch.float64); s2 = torch.zeros(256, dtype=torch.float64)
        for b in ld:
            v = b["spec"][:, :8].double().permute(2, 0, 1, 3).reshape(256, -1)   # (freq, B*C*T)
            s1 += v.sum(1); s2 += (v ** 2).sum(1); n += v.shape[1]
        mu = s1 / n; sd = (s2 / n - mu ** 2).clamp_min(1e-12).sqrt()
        MU_T, SD_T = mu.float().numpy(), sd.float().numpy()
        print(f"[selfstd] manifest stats from {n} (freq-row) samples: mu mean {mu.mean():.4f} sd mean {sd.mean():.4f}")
    acc = MetricAccumulator(dev); t0 = time.time()
    if A.cond == "prior":
        tr = D.loader("train", 1, False, 0, "r8").dataset
        ids = list(range(0, len(tr), max(1, len(tr) // 300)))
        # Replica exposes the dataset depth reader; MP3D reads radial depth by (scene, front).
        load_depth = getattr(tr, "_depth", D._load_depth)
        dep = []
        for i in ids:
            depth, _ = load_depth(*tr.samples[i])
            dep.append(depth)
        prior = torch.stack(dep).mean(0) * D.MAX_DEPTH
        with torch.no_grad():
            for b in ld: acc.update(prior.unsqueeze(0).expand(b["depth"].shape[0], -1, -1, -1), b["depth"] * D.MAX_DEPTH, b["mask"])
        params = 0.0
    else:
        ck = torch.load(os.path.join(REPO, A.run, f"{A.ckpt}.pth"), map_location="cpu", weights_only=False)
        model, dmode, nch, kind, poses = build(ck["args"], D); model.load_state_dict(ck["state_dict"]); model.to(dev).eval()
        assert kind == "spec" and nch == 8, (kind, nch)
        md = ck["args"].get("max_depth", 10.0); params = sum(p.numel() for p in model.parameters()) / 1e6
        perm = torch.randperm(8, generator=torch.Generator().manual_seed(1))
        PER = []
        with torch.no_grad():
            for b in ld:
                x = b["spec"][:, :nch].to(dev)
                if A.cond == "chanshuffle": x = x[:, perm]
                if A.cond == "chanshuffle2":                                  # strong control: per-sample derangement of the 4 yaw pairs + random L/R swap
                    x = torch.stack([sample[shuffle_order(sample_id)] for sample, sample_id in zip(x, b["idx"].tolist())])
                if A.cond == "yawshuffle":                                    # audit #10: yaw assignment destroyed, ear identity kept
                    x = torch.stack([sample[shuffle_order(sample_id, yaw_only=True)] for sample, sample_id in zip(x, b["idx"].tolist())])
                if A.cond == "earswap":                                       # audit #10: ear identity swapped in every pair, yaw kept
                    x = torch.stack([sample[shuffle_order(sample_id, ear_only=True)] for sample, sample_id in zip(x, b["idx"].tolist())])
                if A.cond == "std" or A.cond.endswith("_std") or selfstd: x = standardize(x)
                P = (model(x, view_poses=poses) if poses is not None else model(x)).float() * md
                acc.update(P, b["depth"].to(dev) * md, b["mask"].to(dev))
                if A.save_per_image:
                    from core.metrics import cos_lat
                    wl = cos_lat(P.shape[-2], dev).view(1, 1, -1, 1) * b["mask"].to(dev); err = (P - b["depth"].to(dev) * md).abs()
                    PER += ((err * wl).flatten(1).sum(1) / wl.flatten(1).sum(1).clamp_min(1e-6)).tolist()
    out = acc.result(); out.update(run=A.run, cond=A.cond, n=len(idx), every=None if A.subset else A.every, subset=A.subset.name if A.subset else None, split=A.split, params_m=params, seconds=time.time() - t0)
    if A.cond == "std" or A.cond.endswith("_std"): out["trainstats"] = os.path.basename(TRAINSTATS)
    os.makedirs(A.out, exist_ok=True); fp = os.path.join(A.out, f"{os.path.basename(A.run)}__{A.cond}" + ("" if A.ckpt == "best" else f"__{A.ckpt}") + (f"__{os.path.splitext(os.path.basename(os.environ['TRAINSTATS']))[0].split('_')[-1]}" if (A.cond == "std" or A.cond.endswith("_std")) and os.environ.get("TRAINSTATS") else "") + ".json")
    if A.save_per_image and A.cond != "prior": json.dump(dict(idx=idx, mae=PER), open(fp.replace(".json", "_perimage.json"), "w"))
    json.dump(out, open(fp, "w"), indent=1); print(f"{A.run} {A.cond:12s} n={len(idx)} MAE={out['MAE']:.4f} AbsRel={out['AbsRel']:.4f} near={out['near<3']:.3f} mid={out['mid3-6']:.3f} far={out['far>6']:.3f}  ({out['seconds']/60:.1f} min)")


if __name__ == "__main__":
    main()
