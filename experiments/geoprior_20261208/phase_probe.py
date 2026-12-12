"""H-d gate (CPU): does weighted inter-channel phase carry DIRECTION information that a linear probe can read?
Per binaural pair (one heading of one sample), features = planes pooled to 16 frequency x 8 time bands;
targets = depth asymmetry about that heading, from the sample's GT panorama (cos-latitude x mask weighted):
  lr = mean depth right half - left half, fb = front half - back half (relative to the heading).
The dataset yaw sign convention is ambiguous for the 90/270 headings, so both are tried and the one with
the better TRAIN fit is used (selection on train only). Ridge regression fit on train clips, R^2 and
Spearman on scene-disjoint val clips. Controls: the same probe on train targets shuffled across pairs
(no information), and constant features (R^2 = 0 by construction, not run).
  DATA_MODULE=data_0422 python experiments/geoprior_20261208/phase_probe.py [n_train] [n_val] > out.json
"""
import os, sys, json, math
if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    sys.path.insert(0, REPO)
    os.chdir(REPO)
import numpy as np, torch, torch.nn.functional as F
import data_0422 as D
from scipy.stats import spearmanr
W_SCALE = 1.6837


def pool(x, output_size=(16, 8)):
    return F.adaptive_avg_pool2d(x.unsqueeze(0), output_size)[0].flatten().numpy()


def weighted_phase_nearest(wav, output_size=(16, 8)):
    D.IPD_MODE = "wcohn"
    D.IPD_W_SCALE = W_SCALE
    return pool(D._stft_ipd1(wav), output_size)


def magnitude_lr(wav, output_size=(16, 8)):
    return pool(torch.log1p(D._stft_mag(wav)), output_size)


def feats(wav):
    out = {}
    D.IPD_MODE = "raw"; out["raw_phase"] = pool(D._stft_ipd1(wav))
    out["weighted_phase_nearest"] = weighted_phase_nearest(wav)
    D.IPD_MODE = "wcoh"; out["weighted_phase_bilinear"] = pool(D._stft_ipd1(wav))
    out["magnitude_LR"] = magnitude_lr(wav)
    return out


def targets(dep, m, yaw):
    Hh, Ww = dep.shape[-2:]
    az = (torch.arange(Ww) + 0.5) / Ww * 2 * math.pi - math.pi
    el = (torch.arange(Hh) + 0.5) / Hh * math.pi - math.pi / 2
    w = (torch.cos(el).view(-1, 1) * m.view(Hh, Ww)).float(); d = dep.view(Hh, Ww).float()
    rel = torch.remainder(az - yaw + math.pi, 2 * math.pi) - math.pi          # azimuth relative to the heading
    mean = lambda k: float((d * w * k).sum() / (w * k).sum().clamp_min(1e-6))
    right, front = (rel > 0).float().view(1, -1), (rel.abs() < math.pi / 2).float().view(1, -1)
    return [mean(right) - mean(1 - right), mean(front) - mean(1 - front)]


def sample_indices(ds, n):
    g = torch.Generator().manual_seed(0)
    return torch.randperm(len(ds), generator=g)[:n].tolist()


def collect(split, n):
    ds = D._Base(split, "r8")
    idx = sample_indices(ds, n); X, Y = {}, {+1: [], -1: []}
    for i in idx:
        sc, fr = ds.samples[i]; dep, m = ds._depth(sc, fr)
        for o, st in zip(range(4), D._group_steps(fr, range(4))):
            wav = D._load_wave1(f"{D.ROOT}/{sc}/audio_wav/audio_{st:03d}.wav")
            for k, v in feats(wav).items(): X.setdefault(k, []).append(v)
            for sgn in (+1, -1): Y[sgn].append(targets(dep, m, sgn * o * math.pi / 2))
    return {k: np.stack(v) for k, v in X.items()}, {s: np.array(v) for s, v in Y.items()}


def ridge(Xtr, Ytr, Xva, lam=10.0):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; A, B = (Xtr - mu) / sd, (Xva - mu) / sd
    ym = Ytr.mean(0); Wt = np.linalg.solve(A.T @ A + lam * len(A) * np.eye(A.shape[1]) / 100, A.T @ (Ytr - ym))
    return A @ Wt + ym, B @ Wt + ym


r2 = lambda y, p: 1 - ((y - p) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)


def main():
    nt = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    nv = int(sys.argv[2]) if len(sys.argv) > 2 else 250
    Xtr, Ytr = collect("train", nt); Xva, Yva = collect("val", nv)
    res = {"n_train_pairs": len(Ytr[1]), "n_val_pairs": len(Yva[1]), "targets": ["lr", "fb"], "probe": {}}
    sets = dict(Xtr); sets["magnitude_LR+weighted_phase_nearest"] = None
    for k in sets:
        xt = Xtr[k] if k in Xtr else np.hstack([Xtr["magnitude_LR"], Xtr["weighted_phase_nearest"]])
        xv = Xva[k] if k in Xva else np.hstack([Xva["magnitude_LR"], Xva["weighted_phase_nearest"]])
        best = max((+1, -1), key=lambda s: r2(Ytr[s], ridge(xt, Ytr[s], xt)[0]).mean())
        _, pv = ridge(xt, Ytr[best], xv)
        perm = np.random.RandomState(0).permutation(len(xt)); _, ps = ridge(xt, Ytr[best][perm], xv)
        res["probe"][k] = {"yaw_sign": best, "val_r2": r2(Yva[best], pv).round(4).tolist(),
                           "val_spearman": [round(float(spearmanr(Yva[best][:, j], pv[:, j])[0]), 4) for j in range(2)],
                           "shuffled_target_control_val_r2": r2(Yva[best], ps).round(4).tolist()}
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
