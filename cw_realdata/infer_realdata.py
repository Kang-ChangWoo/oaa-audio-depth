#!/usr/bin/env python3
"""Real-recording inference with the campaign-best 8ch model (0820_sslam_llrd_r8vd_rep).

Input: cw_realdata/clipped_audio/mono_{45..360}deg_clip_1s.wav
       8 mono clips, 44.1 kHz, 1 s, one per rig azimuth (45-degree ring).

The model was trained on SoundSpaces Replica IRs with a very specific input contract
(data_0422.py); this script maps the real recordings onto that contract, making every
assumption explicit:

1) RIG MAPPING. Training "r8" is NOT an 8-mic ring: it is a binaural (L/R ear, +-y) pair
   at 4 yaws (0/90/180/270 deg), channel order [(0,L),(0,R),(90,L),(90,R),(180,L),(180,R),
   (270,L),(270,R)]. Assuming L ear sits at yaw+90 and R at yaw-90 (azimuth CCW, 0=front),
   the eight channels' nominal ear azimuths are [90,270,180,0,270,90,0,180] - four cardinal
   azimuths visited twice. We assign each channel the real mic closest to its nominal
   azimuth, using the 45-degree-offset mics for the duplicate visits so every real mic is
   used exactly once (each within 45 deg of nominal). The real rig's azimuth zero /
   handedness vs. the model frame is unknown, so the output panorama is defined only up to
   a global rotation (multiple of 45 deg) and a possible mirror - we save a mirrored
   (L/R-swapped) variant as well, since L/R handedness was a known ambiguity in training.
2) TIME ORIGIN. Training IRs have the direct spike at sample 49 (48 kHz) in every channel.
   Real clips are independently trimmed (peaks at 4-10 ms), so absolute sync is lost anyway;
   we place each channel's strongest peak (assumed direct) at sample 49, matching training.
3) RESAMPLING. 44.1 kHz -> 48 kHz polyphase (160/147), then cut WINDOW=2799 samples
   (10 m round trip - the model physically cannot see anything beyond ~10 m).
4) AMPLITUDE. Training normalises each stereo pair file so the louder ear peaks at 1.0
   (verified on train wavs); echo-to-direct amplitude ratio is a key cue (report S6/G).
   We therefore keep each channel's internal ratio and normalise per mapped yaw-pair.
5) SPECTROGRAM. Identical to data_0422._stft_mag: n_fft 512 / win 400 / hop 160, magnitude,
   nearest-resize to (256,512).

Outputs (this directory): pred_depth.npy / pred_depth_mirror.npy (metres, ERP HxW),
pred_depth.png (visualisation incl. both variants + input sanity panel).

Run from the repo root:
  REPLICA_ROOT=/root/local2/replica_0422_lite R0422_SPLIT=off3 DATA_MODULE=data_0422 \
  CUDA_VISIBLE_DEVICES=<gpu> python3 cw_realdata/infer_realdata.py
"""
import os, sys, glob, wave, argparse
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="0820_sslam_llrd_r8vd_rep",
                help="checkpoint dir under comparison_0820 (e.g. 0820_eatllrd_r8novd_mp3d)")
ap.add_argument("--data-module", default="data_0422", help="data_0422 (Replica) or data_mp3d")
ap.add_argument("--tag", default="", help="output filename suffix (e.g. _mp3d)")
ap.add_argument("--audio-dir", default="", help="dir (under cw_realdata) with mono_{deg}deg_clip_1s.wav")
ap.add_argument("--scene", default="room", help="scene under data/ (room|corner|hall): sets audio-dir=data/<scene>/clipped_audio, out-dir=results/<scene>")
ap.add_argument("--out-dir", default="", help="output dir (under cw_realdata; default cw_realdata itself)")
ap.add_argument("--highpass", type=float, default=0.0, help="if >0, 4th-order Butterworth high-pass at this Hz (removes real-recording LF wobble absent in sim)")
ap.add_argument("--save-wav48", action="store_true", help="also dump the aligned 48k (8,4000) waveforms (pre pair-norm) to <out-dir>/extra/_wav48.npy for infer_realdata_eco.py")
ap.add_argument("--tta-rot", action="store_true", help="test-time ensemble over the 8 physical rig rotations (mic assignment shifted by k*45 deg, prediction rolled back by k*64 px, averaged); also prints inter-rotation horizon agreement")
ap.add_argument("--erp-circular", action="store_true", help="rebuild the decoder with circular azimuth padding (same weights; diagnoses the 0/360 seam of checkpoints trained with zero padding)")
ap.add_argument("--match-tdr", type=float, default=0.0, help="if >0, rescale the tail (after direct) so tail/direct energy ratio equals this target (sim mean ~1.1) — sim-to-real amplitude correction experiment")
ARGS = ap.parse_args()
if not ARGS.audio_dir:
    ARGS.audio_dir = os.path.join("data", ARGS.scene, "clipped_audio")
    if not ARGS.out_dir: ARGS.out_dir = os.path.join("results", ARGS.scene)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
os.environ.setdefault("REPLICA_ROOT", "/root/local2/replica_0422_lite")
os.environ.setdefault("MP3D_ROOT", "/root/local1/changwoo/matterport3d_0303renew")
os.environ.setdefault("R0422_SPLIT", "off3")
os.environ["DATA_MODULE"] = ARGS.data_module

from scipy.signal import resample_poly, butter, sosfiltfilt
from core.data import get_data_module
from core.ckpt import build

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
RUN = os.path.join(REPO, ARGS.run) if "/" in ARGS.run else os.path.join(REPO, "comparison_0820", ARGS.run)
DIRECT_AT = 49          # training direct-spike sample index @48k

# channel order = data_0422 r8; nominal ear azimuth assuming L = yaw+90, R = yaw-90
# assignment: exact-azimuth mic on first visit, +45-offset mic on the duplicate visit
CH2MIC = {  # (yaw_slot, ear) -> real mic file azimuth ("360" = 0 deg)
    (0, "L"): 90,  (0, "R"): 270,
    (1, "L"): 180, (1, "R"): 360,
    (2, "L"): 315, (2, "R"): 135,
    (3, "L"): 45,  (3, "R"): 225,
}

ROT = 0                 # current rig rotation (deg, multiple of 45) for --tta-rot

def load_mono(deg):
    deg = (deg + ROT - 1) % 360 + 1                                    # rotate assignment; keeps 360 for 0 deg
    fp = os.path.join(HERE, ARGS.audio_dir, f"mono_{deg}deg_clip_1s.wav")
    if not os.path.exists(fp) and deg == 225:                       # hall scene names this mic 215deg
        fp = os.path.join(HERE, ARGS.audio_dir, "mono_215deg_clip_1s.wav")
    w = wave.open(fp)
    assert w.getframerate() == 44100 and w.getnchannels() == 1 and w.getsampwidth() == 2
    x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    return x

def find_direct(x48):
    """Direct-arrival index: global argmax is WRONG in halls where a late reflection can
    exceed the direct (observed: hall/215deg peak at 25 ms vs true onset 3.6 ms). Use the
    first crossing of 50% of the global max, then the local peak within the next 1 ms."""
    a = np.abs(x48)
    onset = int(np.argmax(a > 0.5 * a.max()))
    return onset + int(np.argmax(a[onset:onset + 48]))

def to_training_window(x44, WINDOW):
    x48 = resample_poly(x44, 160, 147).astype(np.float32)          # 44.1k -> 48k
    if ARGS.highpass > 0:
        sos = butter(4, ARGS.highpass, "highpass", fs=48000, output="sos")
        x48 = sosfiltfilt(sos, x48).astype(np.float32)
    pk = find_direct(x48)
    lead = DIRECT_AT
    start = pk - lead
    if start < 0:
        x48 = np.concatenate([np.zeros(-start, np.float32), x48]); start = 0
    seg = x48[start:start + WINDOW]
    if len(seg) < WINDOW:
        seg = np.pad(seg, (0, WINDOW - len(seg)))
    return seg

def apply_tdr(chans, order):
    if ARGS.match_tdr > 0:                                          # tame the real recordings' ~9x tail/direct energy excess
        for ch in order:
            x = chans[ch]; d1 = DIRECT_AT + 48
            ed = float((x[:d1] ** 2).sum()); et = float((x[d1:] ** 2).sum())
            if ed > 0 and et > 0:
                x[d1:] *= np.sqrt(ARGS.match_tdr / (et / ed))
    return chans

def build_inputs(WINDOW, stft):
    """8 channels in r8 order, per-pair peak normalisation (training contract) -> (wav8, spec)."""
    order = [(o, e) for o in (0, 1, 2, 3) for e in ("L", "R")]
    chans = {ch: to_training_window(load_mono(CH2MIC[ch]), WINDOW) for ch in order}
    for o in (0, 1, 2, 3):                                          # per yaw-pair norm to peak 1.0
        pk = max(np.abs(chans[(o, "L")]).max(), np.abs(chans[(o, "R")]).max())
        chans[(o, "L")] /= pk; chans[(o, "R")] /= pk
    chans = apply_tdr(chans, order)
    wav8 = torch.from_numpy(np.stack([chans[ch] for ch in order]))  # (8, WINDOW)
    return order, wav8, stft(wav8).unsqueeze(0)                     # spec (1, 8, 256, 512)

def main():
    global ROT
    DM = get_data_module()
    WINDOW, stft = DM.WINDOW, DM._stft_mag   # 2799 (Replica) or 2823 (MP3D legacy cut)
    order, wav8, spec = build_inputs(WINDOW, stft)
    if ARGS.save_wav48:                                             # aligned waveforms for the eco env: extra/_wav48{,_hp,_tdr}.npy (pre pair-norm)
        ex = os.path.join(HERE, ARGS.out_dir, "extra"); os.makedirs(ex, exist_ok=True)
        c4k = apply_tdr({ch: to_training_window(load_mono(CH2MIC[ch]), 4000) for ch in order}, order)
        # audit #15: the export carries --tag so tagged runs do not overwrite each other's wav48 files. Caveat kept as is:
        # the TDR rescale here is estimated on the 4000-sample export crop, the model input on WINDOW samples.
        nm = "_wav48%s%s.npy" % ("_tdr" if ARGS.match_tdr > 0 else "_hp" if ARGS.highpass > 0 else "", ARGS.tag)
        np.save(os.path.join(ex, nm), np.stack([c4k[ch] for ch in order]).astype(np.float32)); print("saved", os.path.join(ex, nm))

    # ---- model
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(os.path.join(RUN, "best.pth"), map_location="cpu", weights_only=False)
    if ARGS.erp_circular: ck["args"]["erp_circular"] = True
    model, dmode, nch, kind, poses = build(ck["args"], DM)
    assert dmode == "r8" and nch == 8
    model.load_state_dict(ck["state_dict"]); model.to(dev).eval()
    max_depth = ck["args"].get("max_depth", 10.0)

    x = spec if kind == "spec" else wav8.unsqueeze(0)          # echoscan consumes raw waveform
    fwd = (lambda z: model(z, view_poses=poses)) if poses is not None else model
    idx = [1, 0, 3, 2, 5, 4, 7, 6]                                 # mirrored variant: swap L/R within each pair (handedness unknown)
    with torch.no_grad():
        pred = (fwd(x.to(dev)).float() * max_depth).squeeze().cpu().numpy()
        pred_m = (fwd(x[:, idx].to(dev)).float() * max_depth).squeeze().cpu().numpy()
        if ARGS.tta_rot:
            # rotate the physical rig by k*45 deg: the scene appears rotated in the model frame, so the
            # prediction comes back rolled by +-k*64 px (512 px = 360 deg). The sign of the roll depends on
            # the (unknown) rig handedness; it is picked as the one that agrees best with the k=0 pass.
            preds, preds_m = [pred], [pred_m]
            for k in range(1, 8):
                ROT = 45 * k
                _, w8k, spk = build_inputs(WINDOW, stft)
                xk = spk if kind == "spec" else w8k.unsqueeze(0)
                preds.append((fwd(xk.to(dev)).float() * max_depth).squeeze().cpu().numpy())
                preds_m.append((fwd(xk[:, idx].to(dev)).float() * max_depth).squeeze().cpu().numpy())
            ROT = 0
            def unroll(ps, sign):
                return [np.roll(p, sign * k * (p.shape[1] // 8), axis=1) for k, p in enumerate(ps)]
            def agree(ps):
                h = np.stack([p[p.shape[0]//2-8:p.shape[0]//2+8].mean(0) for p in ps])
                return np.mean([np.corrcoef(h[0], h[k])[0, 1] for k in range(1, len(ps))])
            sign = max((+1, -1), key=lambda sg: agree(unroll(preds, sg)))
            al, al_m = unroll(preds, sign), unroll(preds_m, sign)
            print("tta-rot: roll sign %+d, mean horizon agreement with k=0: canonical r=%.3f mirrored r=%.3f, per-rot std of horizon median %.2f m"
                  % (sign, agree(al), agree(al_m), np.std([np.median(p[p.shape[0]//2-8:p.shape[0]//2+8].mean(0)) for p in al])))
            pred, pred_m = np.mean(al, 0), np.mean(al_m, 0)

    OUT = os.path.join(HERE, ARGS.out_dir) if ARGS.out_dir else HERE
    os.makedirs(OUT, exist_ok=True)
    np.save(os.path.join(OUT, "pred%s.npy" % ARGS.tag), pred)
    np.save(os.path.join(OUT, "pred_mirror%s.npy" % ARGS.tag), pred_m)
    print("pred shape", pred.shape, "range %.2f..%.2f m mean %.2f" % (pred.min(), pred.max(), pred.mean()))
    print("mirror     range %.2f..%.2f m mean %.2f" % (pred_m.min(), pred_m.max(), pred_m.mean()))

    # ---- visualisation
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(13, 8.5))
    ax = fig.add_subplot(2, 2, 1); im = ax.imshow(pred, cmap="turbo", vmin=0, vmax=max_depth, aspect="auto")
    ax.set_title("predicted ERP depth (m) — canonical mapping"); fig.colorbar(im, ax=ax, shrink=.8)
    ax.set_xlabel("azimuth (panorama x)"); ax.set_ylabel("elevation")
    ax = fig.add_subplot(2, 2, 2); im = ax.imshow(pred_m, cmap="turbo", vmin=0, vmax=max_depth, aspect="auto")
    ax.set_title("mirrored (L/R-swapped) variant"); fig.colorbar(im, ax=ax, shrink=.8)
    ax = fig.add_subplot(2, 2, 3)
    mid = pred[pred.shape[0]//2 - 2: pred.shape[0]//2 + 3].mean(0)
    midm = pred_m[pred_m.shape[0]//2 - 2: pred_m.shape[0]//2 + 3].mean(0)
    azx = np.linspace(0, 360, len(mid), endpoint=False)
    ax.plot(azx, mid, label="canonical"); ax.plot(azx, midm, label="mirrored", alpha=.7)
    ax.set_xlabel("azimuth (deg, model frame)"); ax.set_ylabel("horizon depth (m)"); ax.legend(); ax.grid(alpha=.3)
    ax.set_title("horizon profile (middle 5 rows)")
    ax = fig.add_subplot(2, 2, 4)
    t = np.arange(wav8.shape[1]) / 48000 * 1000
    for k, ch in enumerate(order):
        ax.plot(t, wav8[k].numpy() * 0.8 + k, lw=.4)
    ax.set_yticks(range(8)); ax.set_yticklabels([f"y{o*90} {e} (mic{CH2MIC[(o,e)]})" for o, e in order], fontsize=7)
    ax.set_xlabel("time (ms)"); ax.set_title("model inputs after alignment/normalisation")
    fig.suptitle(f"cw_realdata → {ARGS.run} · panorama defined up to 45° rotation + mirror")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "pred%s.png" % ARGS.tag), dpi=110)
    print("saved", os.path.join(OUT, "pred%s.png" % ARGS.tag))

if __name__ == "__main__":
    main()
