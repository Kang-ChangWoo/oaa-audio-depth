"""Decisive experiment 2 (HQ_QUEUE 2026-12-08): does the model read the acoustics?

Scores ONE checkpoint on the off3 test split under four input conditions:
  correct   - the sample's own echo (reference)
  samescene - another sample's echo from the SAME scene (plausible room, wrong geometry)
  silence   - zero spectrograms
  poseperturb - correct echo, every declared view yaw rotated by +15 deg

A model that truly reads acoustic geometry degrades sharply on samescene/silence and measurably
on poseperturb; "plausible room generation" keeps its score. Usage:
  DATA_MODULE=data_0422 EVAL_BS=8 CUDA_VISIBLE_DEVICES=<n> python \
      experiments/geoprior_20261208/decisive2_probe.py --run comparison_geoprior/geoA_a3_p01_s0 \
      [--ckpt best] [--out probe.json]
"""
import os, sys, json, math, argparse, random

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO); os.chdir(REPO)
import torch
from core.data import get_data_module
from core.ckpt import load_run
from core.metrics import cos_lat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run dir, e.g. comparison_geoprior/geoA_a3_p01_s0")
    ap.add_argument("--ckpt", default="best")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    DM = get_data_module()
    bs = int(os.environ.get("EVAL_BS", 8))
    model, dmode, nch, kind, poses, ck = load_run(a.run, DM, a.ckpt, "cuda")
    md = ck["args"].get("max_depth", 10.0)
    nv = ck["args"]["nviews"]

    # scene of each test sample, in dataset order (data_0422._index is deterministic)
    import importlib
    dmod = importlib.import_module(os.environ.get("DATA_MODULE", "data_0422"))
    scene_of = [sc for (sc, _st) in dmod._index("test")]
    by_scene = {}
    for i, sc in enumerate(scene_of):
        by_scene.setdefault(sc, []).append(i)
    rng = random.Random(0)
    # same-scene partner that is a different sample (fixed map, seed 0)
    partner = list(range(len(scene_of)))
    for sc, idxs in by_scene.items():
        if len(idxs) > 1:
            shuffled = idxs[:]
            while True:                               # derangement within the scene
                rng.shuffle(shuffled)
                if all(x != y for x, y in zip(idxs, shuffled)):
                    break
            for x, y in zip(idxs, shuffled):
                partner[x] = y

    # cache test specs once (CPU) so the samescene condition can cross-index batches
    ld = DM.loader("test", bs, False, 5, dmode)
    specs, depths, masks = [], [], []
    for b in ld:
        specs.append(b["spec"][:, :nch]); depths.append(b["depth"]); masks.append(b["mask"])
    specs = torch.cat(specs); depths = torch.cat(depths); masks = torch.cat(masks)
    n = specs.shape[0]
    assert n == len(scene_of), f"loader order mismatch: {n} vs {len(scene_of)}"

    pp = None
    if poses is not None:
        pp = [(y + math.radians(15.0), e) for (y, e) in poses]

    def score(cond):
        wl = None; se = wsum = 0.0; per = []
        with torch.no_grad():
            for i0 in range(0, n, bs):
                sl = slice(i0, min(i0 + bs, n))
                x = specs[sl].cuda()
                if cond == "silence":
                    x = torch.zeros_like(x)
                elif cond == "samescene":
                    x = specs[[partner[i] for i in range(sl.start, sl.stop)]].cuda()
                vp = pp if cond == "poseperturb" else poses
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    P = (model(x, view_poses=vp) if vp is not None else model(x)).float() * md
                if wl is None:
                    wl = cos_lat(P.shape[-2], "cuda").view(1, 1, -1, 1)
                w = wl * masks[sl].cuda()
                err = (P - depths[sl].cuda() * md).abs()
                per += ((err * w).flatten(1).sum(1) / w.flatten(1).sum(1).clamp_min(1e-6)).tolist()
        return per

    out = {"run": a.run, "ckpt": a.ckpt, "n": n, "conditions": {}}
    conds = ["correct", "samescene", "silence"] + (["poseperturb"] if pp is not None else [])
    for c in conds:
        per = score(c)
        out["conditions"][c] = {"mae_m": sum(per) / len(per), "per_image": per}
        print(f"{c:12s} MAE {out['conditions'][c]['mae_m']:.4f} m", flush=True)
    ref = out["conditions"]["correct"]["mae_m"]
    for c in conds[1:]:
        print(f"  delta {c}: {out['conditions'][c]['mae_m'] - ref:+.4f} m", flush=True)
    dst = a.out or os.path.join(a.run, f"decisive2_{a.ckpt}.json")
    json.dump(out, open(dst, "w"))
    print("saved", dst, flush=True)


if __name__ == "__main__":
    main()
