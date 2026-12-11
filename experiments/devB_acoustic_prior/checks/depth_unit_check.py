#!/usr/bin/env python3
"""Which quantity does a stored equirectangular depth file hold: range along the ray ("radial") or cubemap
z-depth (perpendicular distance to the axis-aligned cube-face plane)?  CPU only, GT depth only.

Conventions (both data modules): array (H, W) in metres, row 0 = +90 deg elevation, column c -> azimuth
(c + 0.5) / W * 360 deg. For a unit view direction v = (cos e cos a, cos e sin a, sin e):
    range = z / max(|v_x|, |v_y|, |v_z|)          (z = cubemap z-depth; factor 1 .. 1.732)

Three independent tests, each reported per panorama and summarised:
  T1 floor flatness (elev < -60 deg, inside the bottom cube face): under the z reading the stored value
     is the camera height (constant); under the radial reading d * sin(-e) is constant. Robust CV of each.
  T2 face alignment: for the z reading, which azimuth offset of the cube (0..75 deg) best separates the
     floor-valued pixels into the predicted bottom face (only meaningful if T1 says z).
  T3 planarity (independent of the floor): fixed 16x16-point patches near the horizon (|elev| < 22.5 deg);
     a plane satisfies 1/range = b . v; fit b on half of the points, score the median relative error on
     the other half, under (radial) and (z, axis-aligned) and (z, cube rotated 45 deg).
Usage (from the repo root, `source env.local.sh` first):
  python experiments/devB_acoustic_prior/checks/depth_unit_check.py --dataset replica --n 40 --out <json>
  python experiments/devB_acoustic_prior/checks/depth_unit_check.py --dataset mp3d    --n 40 --out <json>
"""
import os, glob, json, argparse, math
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", choices=["replica", "mp3d"], required=True)
ap.add_argument("--n", type=int, default=40); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="")
A = ap.parse_args()
if A.dataset == "replica":
    root, sub = os.environ["REPLICA_ROOT"], "erp_depth"
else:
    root, sub = os.environ["MP3D_ROOT"], "erp_depth_radial"
files = sorted(glob.glob(f"{root}/*/{sub}/erp_depth_*.npy"))
assert files, f"no depth files under {root}/*/{sub}"
rng = np.random.RandomState(A.seed)
pick = [files[i] for i in rng.choice(len(files), min(A.n, len(files)), replace=False)]


def dirs(H, W, off=0.0):
    e = (0.5 - (np.arange(H) + 0.5) / H) * np.pi; a = (np.arange(W) + 0.5) / W * 2 * np.pi + off
    E, Az = np.meshgrid(e, a, indexing="ij")
    return E, np.cos(E) * np.cos(Az), np.cos(E) * np.sin(Az), np.sin(E)


def rcv(x):
    x = x[np.isfinite(x)]; med = np.median(x); return float(np.median(np.abs(x - med)) / med) if x.size else np.nan


per = []
for f in pick:
    d = np.load(f).astype(np.float64); H, W = d.shape; ok = np.isfinite(d) & (d > 0)
    E, vx, vy, vz = dirs(H, W)
    floor = ok & (np.degrees(E) < -60)
    t1_z, t1_r = rcv(d[floor]), rcv(d[floor] * np.sin(-E[floor]))
    # T2: alignment (fraction of floor-valued pixels in the predicted bottom face, minus outside), band -60..-30 deg
    h = np.median(d[ok & (np.degrees(E) < -70)]) if (ok & (np.degrees(E) < -70)).any() else np.nan
    band = ok & (np.degrees(E) > -60) & (np.degrees(E) < -30); t2 = {}
    for off in range(0, 90, 15):
        _, ax, ay, az_ = dirs(H, W, math.radians(off)); bot = -az_ > np.maximum(np.abs(ax), np.abs(ay))
        a_in, a_out = band & bot, band & ~bot
        t2[off] = float(np.mean(np.abs(d[a_in] - h) / h < 0.03) - np.mean(np.abs(d[a_out] - h) / h < 0.03)) if a_in.sum() > 50 and a_out.sum() > 50 else np.nan
    # T3: planarity in inverse range near the horizon
    q_rad = np.ones_like(d); q_z0 = np.maximum(np.maximum(np.abs(vx), np.abs(vy)), np.abs(vz))
    _, wx, wy, wz = dirs(H, W, math.pi / 4); q_z45 = np.maximum(np.maximum(np.abs(wx), np.abs(wy)), np.abs(wz))
    V = np.stack([vx, vy, vz], -1); errs = {"radial": [], "z_axis": [], "z_rot45": []}
    sr, sc = max(1, H // 128), max(1, W // 256)
    for top in range(int(H * (0.5 - 22.5 / 180)), int(H * (0.5 + 22.5 / 180)) - 16 * sr, 16 * sr):
        for left in range(0, W - 16 * sc, 16 * sc):
            rr = top + sr * np.arange(16); cc = left + sc * np.arange(16); R_, C_ = np.meshgrid(rr, cc, indexing="ij")
            m = ok[R_, C_]; even = ((np.arange(16)[:, None] + np.arange(16)[None, :]) % 2 == 0)
            tr, te = m & even, m & ~even
            if tr.sum() < 96 or te.sum() < 96: continue
            for name, q in (("radial", q_rad), ("z_axis", q_z0), ("z_rot45", q_z45)):
                rng_ = d[R_, C_] / q[R_, C_]; inv = 1.0 / rng_; Vp = V[R_, C_]
                b = np.linalg.lstsq(Vp[tr], inv[tr], rcond=None)[0]
                errs[name].append(float(np.median(np.abs((Vp[te] @ b) * rng_[te] - 1))))
    per.append({"file": os.path.relpath(f, root), "shape": [H, W], "T1_cv_z_reading": t1_z, "T1_cv_radial_reading": t1_r,
                "T2_alignment_score_by_offset_deg": t2, "T3_median_rel_err": {k: (float(np.median(v)) if v else np.nan) for k, v in errs.items()},
                "T3_patches": len(errs["radial"])})

def med(key, sub=None):
    vals = [p[key] if sub is None else p[key][sub] for p in per]; vals = [v for v in vals if v == v]
    return float(np.median(vals)) if vals else np.nan

summ = {"dataset": A.dataset, "subdir": sub, "n": len(per), "seed": A.seed,
        "T1_median_cv": {"z_reading": med("T1_cv_z_reading"), "radial_reading": med("T1_cv_radial_reading")},
        "T1_panoramas_flatter_under_z": int(sum(p["T1_cv_z_reading"] < p["T1_cv_radial_reading"] for p in per)),
        "T2_mean_score_by_offset_deg": {str(o): float(np.nanmean([p["T2_alignment_score_by_offset_deg"][o] for p in per])) for o in range(0, 90, 15)},
        "T3_median_rel_err": {k: med("T3_median_rel_err", k) for k in ("radial", "z_axis", "z_rot45")},
        "T3_panoramas_won_by_z_axis_over_radial": int(sum(p["T3_median_rel_err"]["z_axis"] < p["T3_median_rel_err"]["radial"] for p in per))}
zt1 = summ["T1_panoramas_flatter_under_z"] > len(per) / 2; zt3 = summ["T3_panoramas_won_by_z_axis_over_radial"] > len(per) / 2
summ["verdict"] = "cubemap z-depth" if (zt1 and zt3) else ("range along the ray (radial)" if (not zt1 and not zt3) else "inconclusive (T1 and T3 disagree)")
print(json.dumps(summ, indent=1))
if A.out:
    os.makedirs(os.path.dirname(A.out) or ".", exist_ok=True); json.dump({"summary": summ, "per_panorama": per}, open(A.out, "w"), indent=1)
