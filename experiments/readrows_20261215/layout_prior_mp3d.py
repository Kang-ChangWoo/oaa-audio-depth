"""Row 11: layout prior fed by the audio output, MP3D test. Prior functions of layout_prior_check.py / layout_prior_audio_check.py, unchanged.
  --prepare : pool all train maps to 64x128 (CPU); without it: score the checkpoints given in --rule and --extra (GPU)."""
import argparse, json, os, sys
from pathlib import Path
import numpy as np, torch
os.environ["DATA_MODULE"] = "data_mp3d"
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]; GEO = HERE.parent / "geoprior_20261208"; DIAG = HERE.parent / "diagrows_20261215"
sys.path[:0] = [str(REPO), str(GEO), str(DIAG)]; sys.path.append(os.environ["CKPT_ROOT"])      # last: only for aug3dio (disabled here)
import layout_prior_audio_check as L
from diag_score import CKPT_ROOT, DepthOnly, predictor
from core.data import get_data_module
from core.metrics import cos_lat
prior = L.prior; FLOOR, TOL, MIN_SCENES = 0.0186, 0.002, 7; OUT = Path(os.environ["ROWS_OUT"]); LIB = OUT / "mp3d_train_maps_64x128.npz"

def reference(name):
    if name.startswith("hop160_fin_r8_mp3d_"): return json.loads((DIAG / "results/readings_row4.json").read_text())["K1_repeats"][name.split("_")[-1]]["mae"]
    p = DIAG / "results" / f"mp3d_test_{name}.json"
    return json.loads(p.read_text())["mean_m"]["mae"] if p.exists() else json.loads((DIAG / "results/readings_row4.json").read_text())["K3"][name]["mae"]

def prepare(DM):
    s = list(DM._Base("train", "r8").samples); D, M = [], []
    for k, (d, m) in enumerate(torch.utils.data.DataLoader(DepthOnly(DM, s), 64, num_workers=16)):
        a, c = L.pool(d, m); D.append(a); M.append(c)
        if k % 50 == 0: print("train maps", k * 64, len(s), flush=True)
    D, M = np.concatenate(D), np.concatenate(M); keep = M.sum((1, 2)) > 0
    np.savez(LIB, depth=D[keep], mask=M[keep], n_all=len(s), scenes=np.unique([x[0] for x in s])); print("library", int(keep.sum()), "of", len(s))

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--prepare", action="store_true"); ap.add_argument("--rule", nargs="*", default=[]); ap.add_argument("--extra", nargs="*", default=[])
    a = ap.parse_args(); DM = get_data_module(); assert DM.__name__ == "data_mp3d"
    if a.prepare: return prepare(DM)
    z = np.load(LIB); td, tm = z["depth"], z["mask"]; lat = cos_lat(prior.HEIGHT, "cpu").numpy()[None, :, None]
    cols = prior.column_sums(td, tm * lat); desc, _ = prior.descriptor(cols); tmpl = prior.mean_map(td, tm); md = DM.MAX_DEPTH
    samples = list(DM._Base("test", "r8").samples); sc = np.array([s for s, _ in samples]); assert not set(sc) & set(z["scenes"])
    knn = lambda q: prior.knn_predictions(td, tm, tmpl, cols, desc, q)[1]
    D = M = O = None; gates, runs = [], {}
    for run in a.rule + a.extra:
        path = Path(run) if "/" in run else CKPT_ROOT / "comparison_mp3d" / run; name = path.name
        it, _ = predictor(path, DM, "test", 8, "cuda", 12); P, G, K, ids = [], [], [], []
        for p, b in it:
            P.append((p / md).cpu()); ids += [int(i) for i in b["idx"]]
            if D is None: G.append(b["depth"]); K.append(b["mask"])
        assert ids == list(range(len(samples))), "sample order"
        if D is None: D, M = torch.cat(G), torch.cat(K); has = M.flatten(1).sum(1).numpy() > 0; assert has.all(), f"{(~has).sum()} test images without valid pixels"
        P = torch.cat(P); A = L.native_mae(P, D, M, md)
        def fed(x, mask):
            c, cover = L.pool(x, mask); q, _ = prior.descriptor(prior.column_sums(c, cover * lat)); return L.native_mae(L.upsample(knn(q), 256, 512), D, M, md)
        if O is None: O = fed(D, M); T = L.native_mae(L.upsample(np.broadcast_to(tmpl, (len(D), *tmpl.shape)).copy(), 256, 512), D, M, md)
        F, Fm = fed(P, torch.ones_like(M)), fed(P, M); ref = reference(name)
        def d(x):
            by = {s: float(x[sc == s].mean()) for s in sorted(set(sc))}; return {**L.boot(x, np.random.default_rng(0)), "by_scene": by, "scenes_positive": sum(v > 0 for v in by.values())}
        f1, f2 = d(F - A), d(Fm - A); good = lambda r: bool(r["ci95"][0] > FLOOR and r["scenes_positive"] >= MIN_SCENES)
        gates.append({"run": name, "now": float(A.mean()), "archived": ref, "passed": bool(abs(A.mean() - ref) <= TOL)})
        runs[name] = {"in_rule": run in a.rule, "audio_mae_m": float(A.mean()), "prior_mae_m": float(F.mean()), "prior_gtmask_mae_m": float(Fm.mean()), "prior_minus_audio": f1,
                      "prior_gtmask_minus_audio": f2, "oracle_minus_audio": d(O - A), "mean_map_minus_audio": d(T - A), "rule_all_pixels": good(f1), "rule_gtmask": good(f2)}
        np.savez_compressed(OUT / f"row11_{name}.npz", audio=A, prior=F, prior_gtmask=Fm, oracle=O, mean_map=T, scene=sc); print(json.dumps({name: runs[name], "gate": gates[-1]}), flush=True)
    ok = all(g["passed"] for g in gates); R = [r for r in runs.values() if r["in_rule"]]
    res = {"status": "VALID" if ok else "INVALID", "gates": gates, "n_train_maps": len(td), "n_train_all": int(z["n_all"]), "n_test": len(samples), "floor_m": FLOOR, "oracle_prior_mae_m": float(O.mean()),
           "mean_map_mae_m": float(T.mean()), "valid_fraction": float(M.mean()), "supported_on_mp3d": len(R) == 2 and all(r["rule_all_pixels"] and r["rule_gtmask"] for r in R), "runs": runs}
    (HERE / "results" / f"row11{'' if ok else '_INVALID'}.json").write_text(json.dumps(res, indent=1) + "\n"); print(res["status"], "supported on MP3D:", res["supported_on_mp3d"])
    if not ok: raise SystemExit(3)

if __name__ == "__main__": main()
