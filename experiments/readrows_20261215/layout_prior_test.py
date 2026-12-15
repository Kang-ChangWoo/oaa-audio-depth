"""Row 8: layout prior fed by the audio output, Replica test (val rerun as gate). Functions of layout_prior_audio_check.py, unchanged."""
import json, os, sys
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]; GEO = HERE.parent / "geoprior_20261208"
sys.path[:0] = [str(REPO), str(GEO)]; os.chdir(REPO)
import layout_prior_audio_check as L
from core.data import get_data_module
from core.metrics import cos_lat
prior = L.prior; RUNS = ("geoF_ctrlw4_det_s0", "geoF_ctrlw4_det_s1"); TOL = 0.001

@torch.no_grad()
def predict(run, DM, split):
    model, mode, nch, _, poses, ck = L.load_run(Path(os.environ["CKPT_ROOT"]) / "comparison_geoprior" / run, DM, "best", "cuda"); inp = L.prepare(DM, ck["args"]); P, D, M, ids = [], [], [], []
    for b in DM.loader(split, 8, False, 5, mode):
        with torch.autocast("cuda", dtype=torch.bfloat16): p = model(inp(b, nch, mode, "cuda"), view_poses=poses).float()
        P.append(p.cpu()); D.append(b["depth"]); M.append(b["mask"]); ids += [int(i) for i in b["idx"]]
    assert ids == list(range(1200)); return map(torch.cat, (P, D, M))

def main():
    DM = get_data_module(); train = DM._Base("train", "r8"); md = DM.MAX_DEPTH
    td, tm = prior.load_maps(train); lat = cos_lat(prior.HEIGHT, "cpu").numpy()[None, :, None]
    cols = prior.column_sums(td, tm * lat); desc, _ = prior.descriptor(cols); tmpl = prior.mean_map(td, tm)
    knn = lambda q: prior.knn_predictions(td, tm, tmpl, cols, desc, q)[1]
    old = json.loads((GEO / "results" / "layout_prior_audio_check_val.json").read_text()); gates, out = [], {}
    for split in ("val", "test"):
        sc = np.array([s for s, _ in DM._Base(split, "r8").samples]); O = None; out[split] = {}
        scenes = lambda x: {s: float(x[sc == s].mean()) for s in sorted(set(sc))}
        for run in RUNS:
            P, D, M = predict(run, DM, split); A = L.native_mae(P, D, M, md)
            def fed(x, mask):
                c, cover = L.pool(x, mask); q, _ = prior.descriptor(prior.column_sums(c, cover * lat)); return L.native_mae(L.upsample(knn(q), 256, 512), D, M, md)
            if O is None: O = fed(D, M)
            F, Fm = fed(P, torch.ones_like(M)), fed(P, M); d = lambda x: {**L.boot(x, np.random.default_rng(0)), "by_scene": scenes(x)}
            ref = json.loads((GEO / "results" / f"{run}__perimage_{split}_best.json").read_text())["mae_m"]; checks = [("audio archive", A.mean(), ref)]
            if split == "val":
                o = old["runs"][f"comparison_geoprior/{run}"]; checks += [("prior val archive", F.mean(), o["audio_fed_prior"]["mae_m"])]
            gates += [{"run": run, "split": split, "what": w, "now": float(n), "archived": float(r), "passed": bool(abs(n - r) <= TOL)} for w, n, r in checks]
            x = d(F - A); out[split][run] = {"audio_mae_m": float(A.mean()), "prior_mae_m": float(F.mean()), "prior_gtmask_mae_m": float(Fm.mean()), "oracle_prior_mae_m": float(O.mean()),
                "prior_minus_audio": x, "prior_gtmask_minus_audio": d(Fm - A), "oracle_minus_audio": d(O - A), "rule1": x["ci95"][0] > .014 and min(x["by_scene"].values()) > 0,
                "per_image": {"audio": A.tolist(), "prior": F.tolist(), "prior_gtmask": Fm.tolist(), "oracle": O.tolist()}}
            print(split, run, {k: v for k, v in out[split][run].items() if k != "per_image"}, flush=True)
    ok = all(g["passed"] for g in gates); res = {"status": "VALID" if ok else "INVALID", "gates": gates, "supported_on_test": all(out["test"][r]["rule1"] for r in RUNS), **out}
    (HERE / "results").mkdir(exist_ok=True); (HERE / "results" / f"row8{'' if ok else '_INVALID'}.json").write_text(json.dumps(res) + "\n")
    print(res["status"], gates, "supported on test:", res["supported_on_test"])
    if not ok: raise SystemExit(3)

if __name__ == "__main__": main()
