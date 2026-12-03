#!/usr/bin/env python3
"""Scene specificity of simple directional features on paired real captures.

For each feature, build the 4-direction vector (ear azimuths of a heading ring, both ears averaged) and compare
  same position, re-recorded (base 45-ring vs rotated 0-ring; rotated heading 0 == physical 45)   -> retest r
  different position, same room                                                                   -> cross-pos r
  different room                                                                                  -> cross-room r
A feature that carries geometry needs retest r >> cross-pos r. Features: log tail/direct energy; first-reflection
distance with the search starting >= 4 / 8 ms after the direct (the 0.2 m rig reflection is skipped) at -12/-20 dB.
  python3 experiments/physics_baseline_20261203/scene_specificity.py --capture <dir> [--mono-subdir mono_audio]"""
import os, json, argparse, itertools, numpy as np, soundfile as sf
from scipy.signal import hilbert
ap = argparse.ArgumentParser(); ap.add_argument("--capture", required=True); ap.add_argument("--mono-subdir", default="mono_audio"); A = ap.parse_args()
FS = 48000; C = 343.0
def find_direct(x):
    a = np.abs(x); on = int(np.argmax(a > 0.5 * a.max())); return on + int(np.argmax(a[on:on + 48]))
def envelope(x):
    e = np.abs(hilbert(x)); k = int(0.0003 * FS); return np.convolve(e, np.ones(k) / k, mode="same")
def first_echo(x, thr_db, start_ms):
    pk = find_direct(x); e = envelope(x); e = e / (e[pk] + 1e-12); t0 = pk + int(start_ms / 1000 * FS); t1 = pk + int(0.06 * FS); seg = e[t0:t1]; thr = 10 ** (thr_db / 20)
    for i in range(1, len(seg) - 1):
        if seg[i] >= thr and seg[i] >= seg[i - 1] and seg[i] >= seg[i + 1]: return C * ((t0 + i - pk) / FS) / 2
    return C * ((t1 - pk) / FS) / 2
def tail_direct(x):
    pk = find_direct(x); d1 = pk + 48; return float((x[d1:d1 + 2700] ** 2).sum() / ((x[max(0, pk - 24):d1] ** 2).sum() + 1e-12))
def load_scene(sd):
    md = json.load(open(os.path.join(sd, A.mono_subdir, "manifest.json"))); out = {}
    for e in md:
        y, _ = sf.read(os.path.join(sd, A.mono_subdir, e["file"]), dtype="float32"); out[(e["heading_deg"], e["ear"])] = y[:, 0] if y.ndim > 1 else y
    return out
def dirvals(clips, headings, fn):
    v = {}
    for h in headings:
        for ear, off in (("left", 90), ("right", 270)):
            x = clips.get((h, ear))
            if x is not None: v.setdefault((h + off) % 360, []).append(fn(x))
    return {a: float(np.mean(b)) for a, b in v.items()}
scenes = sorted(d for d in os.listdir(A.capture) if os.path.isdir(os.path.join(A.capture, d)) and not d.endswith("rotated") and os.path.exists(os.path.join(A.capture, d, A.mono_subdir, "manifest.json")))
room = lambda s: s.split("_", 1)[1]
B = {s: load_scene(os.path.join(A.capture, s)) for s in scenes}; R = {s: load_scene(os.path.join(A.capture, s + "_45rotated")) for s in scenes}
feats = {"log tail/direct": lambda x: np.log(tail_direct(x) + 1e-6), "echo>=4ms -12dB": lambda x: first_echo(x, -12, 4), "echo>=4ms -20dB": lambda x: first_echo(x, -20, 4), "echo>=8ms -20dB": lambda x: first_echo(x, -20, 8)}
print(f"[{A.mono_subdir}]  {'feature':18s} {'retest r':>8s} {'cross-pos r':>11s} {'cross-room r':>12s} {'specificity':>11s}")
res = {}
for name, fn in feats.items():
    V45 = {s: dirvals(B[s], [45, 135, 225, 315], fn) for s in scenes}; VR = {s: dirvals(R[s], [0, 90, 180, 270], fn) for s in scenes}
    va = lambda d: np.array([d[k] for k in (45, 135, 225, 315)]); vr = lambda d: np.array([d[k] for k in (0, 90, 180, 270)])
    r = lambda a, b: float(np.corrcoef(va(V45[a]), vr(VR[b]))[0, 1])
    same = np.mean([r(s, s) for s in scenes]); xpos = np.mean([r(a, b) for a, b in itertools.permutations(scenes, 2) if room(a) == room(b)]); xroom = np.mean([r(a, b) for a, b in itertools.permutations(scenes, 2) if room(a) != room(b)])
    res[name] = dict(retest=same, cross_pos=xpos, cross_room=xroom, specificity=same - xpos)
    print(f"{'':{len(A.mono_subdir)+4}s}{name:18s} {same:8.2f} {xpos:11.2f} {xroom:12.2f} {same-xpos:11.2f}")
json.dump(res, open(os.path.join(A.capture, f"_scene_specificity_{A.mono_subdir}.json"), "w"), indent=1)
