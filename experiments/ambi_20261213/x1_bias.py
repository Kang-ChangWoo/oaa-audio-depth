"""Review item (2026-12-13): where does the X1 energy-centroid range sit? Per order: predicted range mean /
median / std over the 16x32 directions of val, the truth, and the signed bias, next to the window centre."""
import json, os, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1]))
import x1_acoustic_image as x
data = x.data
def main():
    ambi_root, cache_root = Path(os.environ["AMBI_ROOT"]), Path(os.environ["AMBI_CACHE"])
    conv = json.loads(x.CONVENTION_JSON.read_text()); axis = np.asarray(conv["axis_sh_to_zero_yaw_erp"]); est = conv["x1_estimator"]
    wl = np.cos(np.deg2rad((np.arange(x.GRID[0]) + 0.5) / x.GRID[0] * 180 - 90))[:, None] * np.ones(x.GRID)
    wl = wl.ravel()
    P = {o: [] for o in range(1, 6)}; T = []; Wt = []
    samples = data._index("val")
    for scene in data._scenes("val"):
        audio = x.load_cache(cache_root, scene, "ambi5"); depth = x.load_cache(cache_root, scene, "depth")
        rot = x.step_rotations(ambi_root, scene); per_slot = []
        for r in rot[:4]:
            rays = x.directions_in_sh(x.RAYS, axis, conv["frame"], r)
            full = x.beam_matrix(rays, normalization=conv["normalization"]).astype(np.float32)
            per_slot.append([np.ascontiguousarray(full[:, :(o + 1) ** 2]) for o in range(1, 6)])
        for name, step in samples:
            if name != scene or step % 4 != 0 and (step // 4) % 2: continue      # 750 of 1200 images
            pred = x.predict_image(np.array(audio[step]), per_slot[step % 4], est)      # (5, 512) range in m
            z = x.coarse_depth(np.array(depth[step]) * data.MAX_DEPTH).ravel(); rng = z / x.Z_FACTOR
            for o in range(1, 6): P[o].append(pred[o - 1])
            T.append(rng); Wt.append(wl * (z > 0))
    T = np.concatenate(T); Wt = np.concatenate(Wt)
    def wstat(v):
        m = np.average(v, weights=Wt); s = np.sqrt(np.average((v - m) ** 2, weights=Wt))
        idx = np.argsort(v); c = np.cumsum(Wt[idx]); med = v[idx][np.searchsorted(c, c[-1] / 2)]
        return {"mean": round(float(m), 4), "median": round(float(med), 4), "std": round(float(s), 4)}
    out = {"split": "off3/val", "n_images": len(P[1]), "estimator": est, "unit": "range in metres, cos-latitude weighted over 16x32 directions, valid pixels",
           "window_centre_range_m": round(x.WINDOW / 2 * x.METRES_PER_SAMPLE, 4), "window_end_range_m": round(x.WINDOW * x.METRES_PER_SAMPLE, 4),
           "truth": wstat(T), "orders": {}}
    for o in range(1, 6):
        p = np.concatenate(P[o]); st = wstat(p)
        st["bias_pred_minus_truth"] = round(float(np.average(p - T, weights=Wt)), 4)
        st["mean_abs_err"] = round(float(np.average(np.abs(p - T), weights=Wt)), 4)
        near = T < np.median(T)
        st["bias_near_half"] = round(float(np.average((p - T)[near], weights=Wt[near])), 4)
        st["bias_far_half"] = round(float(np.average((p - T)[~near], weights=Wt[~near])), 4)
        st["slope_pred_on_truth"] = round(float(np.polyfit(T, p, 1, w=np.sqrt(Wt))[0]), 4)
        out["orders"][f"order_{o}"] = st
    (HERE / "results" / "x1_bias_val.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
main()
