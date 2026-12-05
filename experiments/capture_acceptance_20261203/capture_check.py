#!/usr/bin/env python3
"""Acceptance checks for a real binaural capture BEFORE any model is run on it (outcome of cycles 1-6, 2026-12-03).

Input: a capture directory laid out like data_main*/<capture>/<scene>[_<deg>rotated]/mono_audio/{manifest.json, *.wav}
(48 kHz, one file per heading and ear, direct arrival near the clip start). Reports, per the thresholds that the
simulated training IRs meet, whether the recordings can carry resolvable, rotation-consistent geometry:

  A. direct-pulse width (20 % of peak)            target <= 0.10 ms  (sim 0.07; 3 ms sweep responses give 0.17)
  B. near band 0.3-0.6 m round trip, dB re direct target <= -25      (sim -31; un-deconvolved sweep gives -15)
  C. rig reflection: first envelope peak < 0.4 m  target: absent      (current rig: 0.21-0.27 m in every clip)
  D. tail decay 1-2 m -> 8-10 m                   target >= 8 dB      (sim 12 dB; current captures 4 dB)
  D2. late envelope at 8-10 m, dB re direct      target <= -24.30   (Replica median -31.18, p90 -24.30)
  D3. envelope at 9.5-10.5 m (~60 ms)           target <= -26.17   (Replica median -31.67, p90 -24.31; median +5.5 dB)
  D2/D3 use this checker's band estimator on 60 off3 Replica training IRs (left ear, seed 0, as in rt60_compare).
  D2 measures the total late envelope, including room decay; D3 keeps the +5.5 dB cycle-15 tolerance.
  D3 is MODEL-DEPENDENT: -26.17 dB is the paper checkpoint's line. The AUG_TAIL_DB fine-tune (cycle 16-D, 3 seeds)
  keeps f 0.19 at +12 dB tail gain, so for that model the line sits near the training median + 12 dB = -20 dB;
  pass --d3-max to score a capture against another deployed model.
  E. if <scene>_<deg>rotated exists: directional tail/direct vectors must be *more* similar for the same position
     re-recorded than across positions (specificity >= 0.3); the current captures give 0.00 (pure rig signature)
  F. if a `geometry.json` with wall distances per azimuth exists, it is reported for the LEARNED model's horizon,
     not for a physics baseline: in simulation no per-direction feature exceeds r 0.35 against GT (cycle 10), so
     "first reflection vs wall" is not a usable gate. This script only checks that geometry.json is present and
     well-formed; score the model with experiments/realdata_rotoracle_20261203 tools plus the geometry.

  python3 experiments/capture_acceptance_20261203/capture_check.py --capture <dir> [--mono-subdir mono_audio]
"""
import os, sys, json, glob, argparse, itertools, numpy as np, soundfile as sf
from scipy.signal import hilbert
ap = argparse.ArgumentParser(); ap.add_argument("--capture", required=True); ap.add_argument("--mono-subdir", default="mono_audio")
ap.add_argument("--d3-max", type=float, default=None, help="override the D3 line (dB re direct) for a model with a different reverberation tolerance; default = paper checkpoint"); A = ap.parse_args()
FS = 48000; C = 343.0
D2_MAX_DB = -24.302281148  # Replica training p90
D3_MAX_DB = A.d3_max if A.d3_max is not None else -26.167698939  # Replica training median + 5.5 dB (paper ckpt); AUG_TAIL_DB fine-tune ~ -20
def find_direct(x):
    a = np.abs(x); on = int(np.argmax(a > 0.5 * a.max())); return on + int(np.argmax(a[on:on + 48]))
def env_db(x):
    pk = find_direct(x); e = np.abs(hilbert(x)); k = int(0.0003 * FS); e = np.convolve(e, np.ones(k) / k, "same"); e = e / (e[pk] + 1e-12)
    return pk, 20 * np.log10(e + 1e-6)
def width_ms(x):
    pk = find_direct(x); a = np.abs(x) / (np.abs(x[pk]) + 1e-12); l = r = pk
    while l > 0 and a[l] > 0.2: l -= 1
    while r < len(a) - 1 and a[r] > 0.2: r += 1
    return (r - l) / FS * 1000
def first_peak_m(x, start_ms=0.6, thr_db=-15):
    pk, e = env_db(x); t0 = pk + int(start_ms / 1000 * FS); t1 = pk + int(0.06 * FS); seg = e[t0:t1]
    for i in range(1, len(seg) - 1):
        if seg[i] >= thr_db and seg[i] >= seg[i - 1] and seg[i] >= seg[i + 1]: return C * ((t0 + i - pk) / FS) / 2
    return np.inf
def tail_direct(x):
    pk = find_direct(x); d1 = pk + 48; return float((x[d1:d1 + 2700] ** 2).sum() / ((x[max(0, pk - 24):d1] ** 2).sum() + 1e-12))
def band(x, lo, hi):
    pk, e = env_db(x); d = C * np.arange(len(x) - pk) / FS / 2; seg = e[pk:]; return float(np.median(seg[(d >= lo) & (d < hi)]))
def load_scene(sd):
    md = json.load(open(os.path.join(sd, A.mono_subdir, "manifest.json"))); out = {}
    for e in md:
        y, sr = sf.read(os.path.join(sd, A.mono_subdir, e["file"]), dtype="float32"); assert sr == FS, sr; out[(e["heading_deg"], e["ear"])] = y[:, 0] if y.ndim > 1 else y
    return out
scenes = sorted(os.path.basename(d) for d in glob.glob(os.path.join(A.capture, "*")) if os.path.exists(os.path.join(d, A.mono_subdir, "manifest.json")))
base = [s for s in scenes if "rotated" not in s]; clips = {s: load_scene(os.path.join(A.capture, s)) for s in scenes}
allx = [x for s in base for x in clips[s].values()]
W = np.median([width_ms(x) for x in allx]); NB = np.median([band(x, 0.3, 0.6) for x in allx]); FP = np.median([first_peak_m(x) for x in allx])
DEC = np.median([band(x, 1, 2) - band(x, 8, 10) for x in allx])
ok = lambda c: "PASS" if c else "FAIL"
print(f"capture: {A.capture}  scenes: {len(base)} base, {len(scenes)-len(base)} rotated, clips: {len(allx)}")
print(f"A direct width      {W:6.2f} ms   target <= 0.10   {ok(W <= 0.10)}")
print(f"B near band 0.3-0.6 {NB:6.1f} dB   target <= -25    {ok(NB <= -25)}")
print(f"C first env. peak   {FP:6.2f} m    target >= 0.40   {ok(FP >= 0.40)}   (a peak below 0.4 m is the rig)")
print(f"D tail decay 1-2 -> 8-10 m {DEC:4.1f} dB target >= 8   {ok(DEC >= 8)}")
FL = np.median([band(x, 8, 10) for x in allx]); print(f"D2 late band 8-10 m  {FL:6.1f} dB   target <= {D2_MAX_DB:.2f}   {ok(FL <= D2_MAX_DB)}")
L60 = np.median([band(x, 9.5, 10.5) for x in allx]); print(f"D3 level at 60 ms    {L60:6.1f} dB   target <= {D3_MAX_DB:.2f}   {ok(L60 <= D3_MAX_DB)}")
pairs = [(s, r) for s in base for r in scenes if r.startswith(s + "_") and r.endswith("rotated")]
if pairs:
    import re
    def dv(cl, hs):
        v = {}
        for h in hs:
            for ear, off in (("left", 90), ("right", 270)):
                x = cl.get((h, ear));
                if x is not None: v.setdefault((h + off) % 360, []).append(np.log(tail_direct(x) + 1e-6))
        return v
    same, xpos = [], []
    for s, r in pairs:
        deg = int(re.search(r"_(\d+)rotated$", r).group(1)); hb = sorted({h for h, _ in clips[s]}); hr = sorted({h for h, _ in clips[r]})
        ring = [h for h in hb if (h - deg) % 360 in hr or (h + deg) % 360 in hr]       # base headings that coincide with rotated ones
        a = dv(clips[s], [(h) for h in hb if (h - deg) % 90 == 45 or True]); b = dv(clips[r], hr)
        # match physical ear azimuths: rotated az k == physical k+deg (verified on the 2026-11 captures)
        ks = [k for k in b if (k + deg) % 360 in a]
        if len(ks) >= 3:
            va = np.array([np.mean(a[(k + deg) % 360]) for k in ks]); vb = np.array([np.mean(b[k]) for k in ks]); same.append(np.corrcoef(va, vb)[0, 1])
            for s2, r2 in pairs:
                if s2 != s and s2.split("_", 1)[1] == s.split("_", 1)[1]:
                    a2 = dv(clips[s2], sorted({h for h, _ in clips[s2]})); k2 = [k for k in ks if (k + deg) % 360 in a2]
                    if len(k2) >= 3: xpos.append(np.corrcoef([np.mean(a2[(k + deg) % 360]) for k in k2], [np.mean(b[k]) for k in k2])[0, 1])
    if same and xpos:
        spec = np.mean(same) - np.mean(xpos)
        print(f"E rotated-pair specificity (retest r {np.mean(same):.2f} - cross-position r {np.mean(xpos):.2f}) = {spec:.2f}  target >= 0.3  {ok(spec >= 0.3)}")
    elif same:
        print(f"E rotated-pair retest r {np.mean(same):.2f}, but no second position in the same room -> specificity n/a (record >= 2 positions per room)")
geo = os.path.join(A.capture, "geometry.json")
if os.path.exists(geo):
    G = json.load(open(geo)); xs, ys = [], []
    for s in base:
        if s not in G: continue
        for (h, ear), x in clips[s].items():
            az = (h + (90 if ear == "left" else 270)) % 360
            if str(az) in G[s]: xs.append(first_peak_m(x, start_ms=4.0, thr_db=-20)); ys.append(G[s][str(az)])
    if len(xs) >= 6:
        m = np.isfinite(xs); r = np.corrcoef(np.array(xs)[m], np.array(ys)[m])[0, 1]
        print(f"F geometry.json present ({m.sum()} directions). Physics first-reflection vs wall r = {r:.2f} (informational only; sim ceiling ~0.2-0.35). Score the learned model's horizon against these distances.")
else:
    print("F geometry.json absent -> no ground-truth check possible (add {scene: {azimuth_deg: distance_m}})")
