"""Where, in azimuthal order, is the reference audio model's depth error, and where does it beat a prior?

Registered in README.md of this folder ("T-D") before any number. Eval only (reference checkpoints).
Error maps e = (prediction - GT) * valid mask, in metres, on the 256x512 ERP grid of the front heading.
Each row is expanded in azimuth (FFT); energy of order m is cos-latitude weighted over rows, so the bands
sum to the weighted mean squared error. Gates as in the layout-prior scorers (INVALID file + exit 3).

  DATA_MODULE=data_0422 CUDA_VISIBLE_DEVICES=<n> python experiments/sph_20261214/azimuth_spectrum.py \
      --prior <layout_prior_learned_s0.pth> comparison_geoprior/geoF_ctrlw4_det_s0 comparison_geoprior/geoF_ctrlw4_det_s1
"""
import argparse, json, os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
GEO = REPO / "experiments" / "geoprior_20261208"
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(GEO)); os.chdir(REPO)
import numpy as np
import torch
from core.data import get_data_module
from core.metrics import cos_lat
from layout_prior_audio_check import predict, audio_gate, mean_gate, finish
from layout_prior_learned import Prior, sector_means, load_split

BANDS = {"m0": (0, 0), "m1": (1, 1), "m2-3": (2, 3), "m4-7": (4, 7), "m8-15": (8, 15), "m16+": (16, 256)}
OBSERVABLE = ("m0", "m1", "m2-3")            # orders the 4-heading rig carries (observability.json: |m| >= 4 share <= 1.4 %)


def band_energy(err):
    """err (N,256,512) metres, zero where invalid -> (N, n_bands) energies in m^2; bands sum to the weighted MSE."""
    H, W = err.shape[-2:]
    w = cos_lat(H, "cpu").double(); w = w / w.sum()
    p = torch.fft.rfft(err.double(), dim=-1).abs() ** 2 / W ** 2           # (N,H,W/2+1)
    p[..., 1:W // 2] *= 2
    e = (p * w[None, :, None]).sum(1)                                      # (N, W/2+1)
    return torch.stack([e[:, lo:hi + 1].sum(1) for lo, hi in BANDS.values()], 1).numpy()


def parity_energy(err):
    """Energy of the parts symmetric / antisymmetric under up <-> down about the horizon."""
    w = cos_lat(err.shape[-2], "cpu").double(); w = (w / w.sum())[None, :, None]
    e = err.double(); f = e.flip(1)
    return np.stack([((((e + f) / 2) ** 2) * w).sum(1).mean(1).numpy(), ((((e - f) / 2) ** 2) * w).sum(1).mean(1).numpy()], 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--prior", required=True)
    a = ap.parse_args()
    if os.environ.get("DATA_MODULE") != "data_0422" or os.environ.get("R0422_SPLIT", "off3") != "off3":
        raise SystemExit("Source env.local.sh and set DATA_MODULE=data_0422 for the off3 split.")
    dev = "cuda"
    DM = get_data_module()
    train, val = DM._Base("train", "r8"), DM._Base("val", "r8")
    scenes = np.array([s for s, _ in val.samples]); names = sorted(set(scenes))
    md = float(DM.MAX_DEPTH)
    preds, gates, gt = {}, [], None
    for rd in a.runs:
        pred, depth, mask, ids, run_md = predict(rd, DM, dev)
        assert ids == list(range(1200)) and run_md == md
        if gt is None:
            gt = (depth, mask)
        assert torch.equal(gt[0], depth)
        from layout_prior_audio_check import native_mae
        gates.append(audio_gate(rd, native_mae(pred, depth, mask, md)))
        preds[rd] = pred
    depth, mask = gt
    # references: train mean map, and the saved learned prior fed the held-out GT sector means (upper bound of a 24-mean layout)
    td, tm = load_split(train)
    num = torch.zeros(1, 256, 512, dtype=torch.float64); den = torch.zeros_like(num)
    for i in range(0, len(td), 256):
        m = tm[i:i + 256].double(); num += (td[i:i + 256].double() * m).sum(0); den += m.sum(0)
    template = (num / den.clamp_min(1)).float()
    del td, tm
    lat = cos_lat(256, dev).view(1, 1, -1, 1)
    prior = Prior().to(dev); prior.load_state_dict(torch.load(a.prior, map_location="cpu")["state_dict"]); prior.eval()
    with torch.no_grad():
        oracle = torch.cat([prior(*sector_means(depth[i:i + 64].to(dev), mask[i:i + 64].to(dev) * lat)).cpu()
                            for i in range(0, 1200, 64)])
    stored = json.load(open(GEO / "results" / "layout_prior_learned_val_s0.json"))["oracle_prior"]["mae_m"]
    gates.append(mean_gate("saved learned prior seed 0 reproduces its stored oracle-fed val score",
                           native_mae(oracle, depth, mask, md).mean(), stored))

    def energies(p):
        err = ((p - depth) * mask * md)[:, 0]
        return band_energy(err), parity_energy(err)

    def table(be, pe, ref_be, ref_pe):
        def one(sel):
            b, rb, p, rp = be[sel].sum(0), ref_be[sel].sum(0), pe[sel].sum(0), ref_pe[sel].sum(0)
            obs = [list(BANDS).index(k) for k in OBSERVABLE]; hid = [i for i in range(len(BANDS)) if i not in obs]
            return {"energy_share_by_band": {k: float(b[i] / b.sum()) for i, k in enumerate(BANDS)},
                    "skill_by_band": {k: float(1 - b[i] / rb[i]) for i, k in enumerate(BANDS)},
                    "energy_share_orders_ge4": float(b[hid].sum() / b.sum()),
                    "skill_orders_le3": float(1 - b[obs].sum() / rb[obs].sum()),
                    "skill_orders_ge4": float(1 - b[hid].sum() / rb[hid].sum()),
                    "skill_up_down_symmetric": float(1 - p[0] / rp[0]), "skill_up_down_antisymmetric": float(1 - p[1] / rp[1]),
                    "energy_share_up_down_antisymmetric": float(p[1] / p.sum()),
                    "weighted_rmse_m": float(np.sqrt(b.sum() / sel.sum()))}
        return {"all": one(np.ones(1200, bool)), **{s: one(scenes == s) for s in names}}

    tb, tp = energies(template.expand_as(depth))
    ob, op = energies(oracle)
    out = {"prereg": "experiments/sph_20261214/README.md (T-D)", "split": "val", "n_val": 1200,
           "bands_azimuthal_order": {k: list(v) for k, v in BANDS.items()}, "observable_bands": list(OBSERVABLE),
           "skill": "1 - error energy / error energy of the train mean depth map, same band",
           "mean_map": table(tb, tp, tb, tp), "oracle_fed_learned_prior_s0": table(ob, op, tb, tp), "runs": {}}
    for rd, pred in preds.items():
        ab, apar = energies(pred)
        sb, sp = energies(pred.roll(4, 0))                 # control: prediction of the next position (same scene except at scene ends)
        out["runs"][rd] = {"audio": table(ab, apar, tb, tp), "wrong_position_control": table(sb, sp, tb, tp)}
    out = finish(out, gates, HERE / "results" / "azimuth_spectrum_val.json")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
