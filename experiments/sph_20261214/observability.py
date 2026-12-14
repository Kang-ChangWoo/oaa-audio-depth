"""Which spherical-harmonic components of the incoming sound field does the 8-channel binaural rig observe?

CPU only. The order-5 Ambisonic responses rendered at the same poses are used ONLY as a reference to
estimate each ear's directional response; they are not a model input.

Model (per frequency f): ear signal at heading k   b_{e,k}(f) = sum_n G_{e,n}(f) a^{head_k}_n(f) + direct_e(f)
where a^{head_k} are the field's orthonormal (N3D) SH coefficients in the head frame of heading k
(polar axis = up, azimuth from the front). G_e is fitted on TRAIN scenes by instrumental-variable least
squares: the regressor is the Ambisonic render of heading k, the instrument is the independent render of
the next heading at the same position (the stored Ambisonic frame is world-fixed), so ray-tracing noise in
the regressor does not shrink the estimate. The four headings of one position then give the 8 x 36
observation matrix M(f) = [G_e^T R_z(k * 90 deg)], whose row space is what the rig can observe linearly.

  AMBI_ROOT=... AMBI_CACHE=... REPLICA_ROOT=... python experiments/sph_20261214/observability.py
"""
import json, os, sys
from pathlib import Path
import numpy as np
import soundfile as sf
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO)); os.chdir(REPO)
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import data_0422 as replica
from experiments.ambi_20261213.sh import beam_matrix

ORDER, NCH, NT, SR = 5, 36, 4096, 48000
CONV = json.load(open(REPO / "experiments/ambi_20261213/convention.json"))
AXIS = np.asarray(CONV["axis_sh_to_zero_yaw_erp"], dtype=np.float64)
DEG = np.repeat(np.arange(ORDER + 1), 2 * np.arange(ORDER + 1) + 1)                    # degree l per ACN channel
MM = np.concatenate([np.arange(-l, l + 1) for l in range(ORDER + 1)])                 # order m per ACN channel
BANDS_HZ = [(100, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000), (8000, 12000), (12000, 16000), (16000, 24000)]


def quadrature(n=64):
    """Directions in front-ERP coordinates (x right, y up, z forward) with weights summing to 1."""
    s, w = np.polynomial.legendre.leggauss(n)                    # s = sin(elevation)
    az = (np.arange(2 * n) + 0.5) * (np.pi / n)
    r = np.sqrt(1 - s[:, None] ** 2)
    d = np.stack((r * np.sin(az), np.broadcast_to(s[:, None], r.shape + ()) * np.ones_like(az), r * np.cos(az)), -1)
    return d.reshape(-1, 3), np.repeat(w / (4 * n), 2 * n)


QD, QW = quadrature()


def head_basis(d_erp):
    """Orthonormal real SH in the head frame: x front, y left, z up (polar axis vertical)."""
    v = np.stack((d_erp[:, 2], -d_erp[:, 0], d_erp[:, 1]), -1)
    return beam_matrix(v, ORDER, "N3D")


def stored_to_head(yaw):
    """36x36 map from stored SN3D channels (world-fixed frame) to head-frame N3D coefficients at this yaw."""
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    ys = beam_matrix(QD @ rot.T @ AXIS, ORDER, "N3D")           # stored-frame basis at the same physical directions
    t = (head_basis(QD) * QW[:, None]).T @ ys                    # orthogonal up to quadrature error
    return t * np.sqrt(2 * DEG + 1)[None, :]                     # SN3D channel -> N3D coefficient


def world_yaws(scene, count):
    rows = json.loads((Path(os.environ["AMBI_ROOT"]) / scene / "locations.json").read_bytes())
    q = np.array([row["rotation"] for row in rows])
    assert [row["step_idx"] for row in rows] == list(range(count)) and np.allclose(q[:, [1, 3]], 0, atol=1e-7)
    pos = np.array([row.get("position", row.get("location", [0, 0, 0])) for row in rows], dtype=np.float64)
    return -2 * np.arctan2(q[:, 2], q[:, 0]), pos


def taper(x):
    fade = 0.5 * (1 + np.cos(np.linspace(0, np.pi, 256)))
    x = x.copy(); x[..., -256:] *= fade
    return x


def scene_spectra(scene):
    """-> X (N,37,F) head-frame coefficients of each step's own render (+ constant), Z same from the next
    heading's render, B (N,2,F) ear spectra."""
    amb = np.load(Path(os.environ["AMBI_CACHE"]) / f"{scene}_ambi5.npy", mmap_mode="r")
    n = amb.shape[0]
    yaws, pos = world_yaws(scene, n)
    assert n % 4 == 0 and np.allclose(pos.reshape(-1, 4, 3), pos.reshape(-1, 4, 3)[:, :1], atol=1e-6), "steps are not 4-heading groups"
    rel = np.round(np.degrees((yaws.reshape(-1, 4) - yaws.reshape(-1, 4)[:, :1]) % (2 * np.pi))).astype(int) % 360
    assert (np.sort(rel, 1) == np.array([0, 90, 180, 270])).all(), "headings are not 90-degree steps"
    maps = {round(float(y % (2 * np.pi)), 9): None for y in yaws}
    for y in maps:
        maps[y] = stored_to_head(y)
    F = NT // 2 + 1
    X = np.empty((n, NCH + 1, F), np.complex64); Z = np.empty_like(X); B = np.empty((n, 2, F), np.complex64)
    for i in range(n):
        j = 4 * (i // 4) + (i % 4 + 1) % 4                       # independent render, same position
        t = maps[round(float(yaws[i] % (2 * np.pi)), 9)]
        for dst, src in ((X, i), (Z, j)):
            a = np.array(amb[src], dtype=np.float64); a[:, 0] = 0.0   # the co-located direct arrival goes to the constant term
            dst[i, :NCH] = np.fft.rfft(t @ taper(a), axis=-1)
            dst[i, NCH] = 1.0
        w, sr = sf.read(f"{replica.ROOT}/{scene}/audio_wav/audio_{i:03d}.wav", frames=NT, dtype="float64")
        assert sr == SR and w.shape == (NT, 2)
        B[i] = np.fft.rfft(taper(w.T), axis=-1)
    return X, Z, B, rel


def rz(deg):
    """Head-frame coefficients after turning the head by `deg` about the vertical: a^{head_k} = rz a^{head_0}."""
    return stored_to_head(np.radians(deg)) @ np.linalg.inv(stored_to_head(0.0))


def main():
    split = replica._SPLITS["off3"]
    scenes = sorted(d for d in os.listdir(replica.ROOT) if os.path.isdir(os.path.join(replica.ROOT, d)) and d != "logs")
    train = [s for s in scenes if s not in split["val"] + split["test"]]
    assert len(train) == 12
    F = NT // 2 + 1
    # normal equations per half of the train scenes (alternating), so noise in the two fits is independent
    zx = np.zeros((2, F, NCH + 1, NCH + 1), np.complex128); zb = np.zeros((2, F, NCH + 1, 2), np.complex128)
    sign = None
    coh_num = np.zeros((F, NCH), np.complex128); coh_x = np.zeros((F, NCH)); coh_z = np.zeros((F, NCH))
    for i, s in enumerate(train):
        X, Z, B, rel = scene_spectra(s)
        zx[i % 2] += np.einsum("nif,njf->fij", Z.conj(), X); zb[i % 2] += np.einsum("nif,nef->fie", Z.conj(), B)
        coh_num += np.einsum("nif,nif->fi", X[:, :NCH], Z[:, :NCH].conj())
        coh_x += (np.abs(X[:, :NCH]) ** 2).sum(0).T; coh_z += (np.abs(Z[:, :NCH]) ** 2).sum(0).T
        sign = rel[0] if sign is None else sign
        assert (rel == sign).all(), "heading order differs between positions"
        print(f"accumulated {s}", file=sys.stderr, flush=True)
    G = np.linalg.solve(zx.sum(0), zb.sum(0))                    # (F, 37, 2): [36 SH coefficients, direct term] per ear
    GA, GB = (np.linalg.solve(zx[h], zb[h])[:, :NCH, :] for h in (0, 1))
    # held-out check on val scenes, for the model truncated at each degree
    keep = {L: np.r_[np.flatnonzero(DEG <= L), NCH] for L in range(ORDER + 1)}
    GL = {}
    for L, idx in keep.items():
        g = np.zeros_like(G); g[:, idx, :] = np.linalg.solve(zx.sum(0)[:, idx][:, :, idx], zb.sum(0)[:, idx, :]); GL[L] = g
    num = {L: np.zeros((F, 2)) for L in keep}; den = np.zeros((F, 2))
    for s in split["val"]:
        X, Z, B, _ = scene_spectra(s)
        den += (np.abs(B - G[None, :, NCH, :].transpose(0, 2, 1)) ** 2).sum(0).T      # ear signal minus the direct term
        for L in keep:
            num[L] += (np.abs(B - np.einsum("nif,fie->nef", X, GL[L])) ** 2).sum(0).T
    freqs = np.fft.rfftfreq(NT, 1 / SR)
    turn = np.stack([rz(float(d)) for d in sign])                # (4,36,36), actual heading order of a group
    obs = lambda g: np.einsum("fne,knm->fkem", g, turn).reshape(F, 8, NCH)   # rows: heading x ear
    MA, MB = obs(GA), obs(GB)
    odd = (DEG + MM) % 2 == 1                                    # antisymmetric under up <-> down
    out = {"what": "linear observability of order-5 field SH coefficients by the 8-channel rig (4 headings x 2 ears)",
           "fit": {"train_scenes": len(train), "val_scenes": split["val"], "estimator": "instrumental-variable LS per FFT bin",
                   "noise_handling": "energies and Gram matrices are cross-products of two fits on disjoint halves of the train scenes (unbiased; can be slightly negative)",
                   "window_samples": NT, "heading_order_deg": [int(x) for x in sign]},
           "counts": {"coefficients": NCH, "up_down_symmetric": int((~odd).sum()), "up_down_antisymmetric": int(odd.sum()),
                      "channels": 8},
           "bands": []}
    for lo, hi in BANDS_HZ:
        b = (freqs >= lo) & (freqs < hi)
        g2 = np.real(GA[b].conj() * GB[b]).sum((0, 2))                                  # reliable ear-response energy per coefficient
        raw = (np.abs(G[b, :NCH]) ** 2).sum((0, 2))
        K = 0.5 * (np.einsum("fkn,fjn->kj", MA[b], MB[b].conj()) + np.einsum("fkn,fjn->kj", MB[b], MA[b].conj()))
        ev = np.sort(np.linalg.eigvalsh(K))[::-1]
        c = np.real(np.einsum("fkn,fkn->n", MA[b].conj(), MB[b]))                       # reliable observed energy per field coefficient
        # convention-free version: weight each field coefficient by its measured energy, so shares are shares of
        # the EAR SIGNAL (a wrong SN3D / N3D assumption rescales G and the field oppositely and cancels here)
        fe = coh_x[b]                                                                    # (f,36) field energy per coefficient
        sig = np.real(np.einsum("fkn,fkn,fn->n", MA[b].conj(), MB[b], fe))
        Ks = np.einsum("fkn,fn,fjn->kj", MA[b], fe, MB[b].conj()); Ks = 0.5 * (Ks + Ks.conj().T)
        evs = np.sort(np.linalg.eigvalsh(Ks))[::-1]
        fdeg = np.array([fe[:, DEG == l].mean() for l in range(ORDER + 1)])
        coh = np.abs(coh_num[b].sum(0)) ** 2 / (coh_x[b].sum(0) * coh_z[b].sum(0))
        out["bands"].append({
            "hz": [lo, hi],
            "val_explained_fraction_by_max_degree": {str(L): float(1 - num[L][b].sum() / den[b].sum()) for L in keep},
            "render_to_render_coherence2_by_degree": [float(coh[DEG == l].mean()) for l in range(ORDER + 1)],
            "ear_response_reliable_energy_by_degree": [float(g2[DEG == l].sum() / g2.sum()) for l in range(ORDER + 1)],
            "ear_response_raw_energy_by_degree": [float(raw[DEG == l].sum() / raw.sum()) for l in range(ORDER + 1)],
            "ear_response_reliable_energy_up_down_antisymmetric": float(g2[odd].sum() / g2.sum()),
            "ear_response_reliable_energy_top": [[int(DEG[i]), int(MM[i]), float(g2[i] / g2.sum())] for i in np.argsort(-g2)[:5]],
            "observation_gram_eigenvalues_rel": [float(x / ev[0]) for x in ev],
            "observed_energy_by_degree": [float(c[DEG == l].sum() / c.sum()) for l in range(ORDER + 1)],
            "observed_energy_by_abs_m": [float(c[np.abs(MM) == m].sum() / c.sum()) for m in range(ORDER + 1)],
            "observed_energy_up_down_antisymmetric": float(c[odd].sum() / c.sum()),
            "field_energy_per_coefficient_by_degree_rel": [float(x / fdeg[0]) for x in fdeg],
            "signal_gram_eigenvalues_rel": [float(x / evs[0]) for x in evs],
            "signal_share_by_degree": [float(sig[DEG == l].sum() / sig.sum()) for l in range(ORDER + 1)],
            "signal_share_by_abs_m": [float(sig[np.abs(MM) == m].sum() / sig.sum()) for m in range(ORDER + 1)],
            "signal_share_up_down_antisymmetric": float(sig[odd].sum() / sig.sum()),
            "field_energy_share_up_down_antisymmetric": float(fe[:, odd].sum() / fe.sum()),
            "observed_energy_per_coefficient_acn": [float(x / c.sum()) for x in c]})
    leak = max(float(np.abs(t * (np.abs(MM)[:, None] != np.abs(MM)[None, :])).max()) for t in turn)
    out["checks"] = {"turn_matrix_max_mixing_across_abs_m": leak,
                     "stored_to_head_orthogonality_error": float(np.abs(rz(90.0) @ rz(90.0).T - np.eye(NCH)).max())}
    (HERE / "results").mkdir(exist_ok=True)
    np.savez_compressed(HERE / "results" / "ear_response_sh.npz", G=G.astype(np.complex64), freqs=freqs, heading_order_deg=sign)
    (HERE / "results" / "observability.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    brief = [{k: v for k, v in b.items() if k != "observed_energy_per_coefficient_acn"} for b in out["bands"]]
    print(json.dumps({"checks": out["checks"], "bands": brief}, indent=1))


if __name__ == "__main__":
    main()
