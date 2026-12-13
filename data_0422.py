"""Replica (replica_0422_lite) data module — on-the-fly STFT, scene-disjoint splits.

Drop-in replacement for data.py (same `loader` / `wave_loader` / `IN_CH` interface) selected at
runtime via `DATA_MODULE=data_0422`. MP3D's data.py is left untouched (both coexist).

Dataset: $REPLICA_ROOT/<scene>/{audio_wav,erp_depth}/*  (18 scenes,
400 poses each: audio_NNN.wav stereo 48k, erp_depth_NNN.npy (512,1024) float32 metres).

Split policy (env `R0422_SPLIT`, default "off3" = MP3D-style scene-disjoint, one scene/family
held out; location-level splits leak train<->val neighbours so are NOT used):
  train 12 / val {apartment_1, frl_apartment_4, office_3} / test {apartment_2, frl_apartment_5, office_4}

Spec recipe (matches MP3D's data.py so the model input format is identical across datasets):
  wav[:WINDOW] per channel, torch.stft(n_fft=512, win=400, hop=160, |.|=magnitude) -> (257,T),
  nearest-resized to (256,512). WINDOW = round-trip window for MAX_DEPTH (279.9 samples/m @48k at
  343 m/s; =2799 at 10 m. MP3D keeps its legacy 2823-sample window). Depth (512,1024) is nearest-resized to (256,512); mask = depth>0 & finite.
"""
import os, json, glob, math
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

ROOT = os.environ.get("REPLICA_ROOT", "data/replica_0422_lite")     # set REPLICA_ROOT to the dataset root
SR = 48000
MAX_DEPTH = 10.0                                  # same as MP3D (data.py); depth >10 m clamped to 1.0
# Input crop length is env-overridable (STFT_WINDOW, in samples) for the context ablation. The
# source wavs are far longer than the released crop -- Replica 1641 ms, MP3D >=1147 ms -- so a longer
# context needs no re-rendering. 210 ms (10080) at hop 160 yields exactly 64 STFT frames, matching
# the released crop at hop 44, which is what makes "denser sampling" separable from "longer acoustic
# support". A non-default value disables the spec cache and is recorded in the checkpoint args.
WINDOW = int(os.environ.get("STFT_WINDOW", 2799))   # ~2799 samples (= MP3D's ~2823 @10 m round-trip)
H, W = 256, 512
# STFT hop is env-overridable (STFT_HOP) for the input-resolution study: the released recipe
# (hop 160 = 3.33 ms @ 48 kHz) yields only ~18 real frames over the 58 ms clip, which the cache then
# nearest-upsamples to 512 columns -- a 28x replicated time axis. A smaller hop puts real information
# on the axis that encodes distance. Any value other than the default disables the pre-built spec
# cache (it was rendered at hop 160) and is recorded in the checkpoint args so eval can refuse a
# mismatch. Frequency content is untouched: only the sampling of the time axis changes.
# N_FFT / WIN are env-overridable (STFT_NFFT / STFT_WIN) alongside STFT_HOP, for the
# input-resolution study. They are NOT the same axis:
#   hop  = how densely the time axis is SAMPLED. The released 160 already satisfies hop <= win/2,
#          so 44 is ~4.5x oversampling and adds little genuinely new information.
#   win  = what the time axis can RESOLVE. win 400 (8.33 ms) is a 143 cm round-trip distance
#          resolution -- coarse for a task whose errors are ~25 cm. Shortening the window is the
#          only way to actually sharpen time; a smaller n_fft additionally cuts the frequency bin
#          count, so vary WIN alone (zero-padded STFT) to keep the two axes separable.
# Any non-default value disables the prebuilt spec cache and is recorded in the checkpoint args.
N_FFT = int(os.environ.get("STFT_NFFT", 512))
WIN   = int(os.environ.get("STFT_WIN", 400))
HOP   = int(os.environ.get("STFT_HOP", 160))

# Replica poses come in groups of 4 consecutive steps = same position, yaws 0/90/180/270
# (verified). A sample is indexed by a "front" step; extra views are group-relative yaw slots
# stacked as [L,R] pairs. Relative to the front, poses are always the MP3D _POOL8 encoding, so
# OAA's pose geometry transfers unchanged.
#   r2 = front binaural            [0L,0R]                          2ch
#   fb = front + back              [0L,0R,180L,180R]  (best 4ch)    4ch
#   r6 = front,+90,+270            [0L,0R,90L,90R,270L,270R]        6ch
#   r8 = all four yaws             [0..270 L/R] (= MP3D _POOL8)     8ch
_OFFS = {"r2": (0,), "fb": (0, 2), "fs": (0, 1), "r6": (0, 1, 3), "r8": (0, 1, 2, 3)}  # group-relative yaw slots (each adds L,R)
# Channel-level specs: list of (yaw-slot, ear) with ear 0=L, 1=R. Pair modes derive from _OFFS;
# mixed-ear modes (single ear per extra yaw) are listed explicitly — e.g. cb = MP3D champion cB.
_CH = {m: [(o, e) for o in offs for e in (0, 1)] for m, offs in _OFFS.items()}
_CH["cb"] = [(0, 0), (0, 1), (1, 1), (3, 0)]
_CH["cB"] = _CH["cb"]        # eval.py _NV2MODE fallback uses the cache module's capitalisation        # [0L, 0R, 90R, 270L] 4ch
MODES = tuple(_CH)
IN_CH = {m: len(ch) for m, ch in _CH.items()}       # r2:2, fb/fs/cb:4, r6:6, r8:8
# OAA view_poses per mode (yaw rad, ear sign -1=L/+1=R), relative to the front frame:
_HALF, _PI, _3H = math.pi / 2, math.pi, 3 * math.pi / 2
POSES = {m: [(o * _HALF, (-1.0, 1.0)[e]) for o, e in ch] for m, ch in _CH.items()}

_SPLITS = {
    "off3": {
        "val": ["apartment_1", "frl_apartment_4", "office_3"],
        "test": ["apartment_2", "frl_apartment_5", "office_4"],
    }
}


def _scenes(split):
    policy = os.environ.get("R0422_SPLIT", "off3")
    spec = _SPLITS[policy]
    allsc = sorted(d for d in os.listdir(ROOT)
                   if os.path.isdir(os.path.join(ROOT, d)) and d != "logs")
    if split == "val":
        return spec["val"]
    if split == "test":
        return spec["test"]
    held = set(spec["val"]) | set(spec["test"])
    return [s for s in allsc if s not in held]      # train = remainder (12 scenes)


def _index(split):
    """List of (scene, front_step) samples. Each scene has poses in groups of 4 (yaw 0/90/180/270);
    any step can be the 'front', extra views are pulled from its group (see _OFFS)."""
    samples = []
    for sc in _scenes(split):
        n = len(glob.glob(f"{ROOT}/{sc}/audio_wav/audio_*.wav"))
        n -= n % 4                                     # keep whole 4-yaw groups
        samples += [(sc, i) for i in range(n)]
    return samples


def _group_steps(front, offs):
    """Group-relative view steps for a front step (front=slot 0 of its 4-yaw group)."""
    base, k = 4 * (front // 4), front % 4
    return [base + (k + o) % 4 for o in offs]


_HANN = torch.hann_window(WIN)


def _stft_mag_unaugmented(wave, n_fft, win, hop, window):
    s = torch.stft(wave, n_fft=n_fft, hop_length=hop, win_length=win, window=window,
                   center=True, return_complex=True).abs()
    return F.interpolate(s.unsqueeze(0), size=(H, W), mode="nearest")[0]


def _stft_mag(wav2):
    """wav2 (2, WINDOW) float32 -> magnitude STFT (2, 256, 512)."""
    try:
        import aug3dio                                      # optional 3DIO domain aug, external to the public clone
    except ModuleNotFoundError as exc:
        if exc.name != "aug3dio" or os.environ.get("AUGMENT_3DIO") == "1":
            raise
        aug3dio = None
    if aug3dio is not None and aug3dio.enabled(): wav2 = aug3dio.aug_wave(wav2)
    import augcapture                                       # capture-defect aug (sweep excitation + noise floor), env-gated (AUG_CAPTURE=1); off -> no-op
    if augcapture.enabled(): wav2 = augcapture.aug_wave(wav2)
    import excnorm                                          # excitation-normalised input (pair-wise direct deconvolution), env-gated (EXC_NORM=1); off -> no-op
    if excnorm.enabled() and wav2.shape[0] == 2: wav2 = excnorm.norm_pair(wav2)
    mag = _stft_mag_unaugmented(wav2, N_FFT, WIN, HOP, _HANN)
    return aug3dio.aug_mag(mag) if aug3dio is not None and aug3dio.enabled() else mag


# env-gated direct-sound removal (experiment: force the model onto echo/reverberant cues). The
# simulated direct arrival is a clean spike at sample 49 (verified across Replica wavs), so zeroing
# [45 : 45+DROP_DIRECT] removes the direct and keeps only the tail. DROP_DIRECT=0 (default) -> no-op,
# the reference pipeline is byte-identical. Applied in training AND eval for a consistent comparison.
_DROP_DIRECT = int(os.environ.get("DROP_DIRECT", "0"))
_DIRECT_LO = 45
# DIRECT_GAIN_DB (unset = no-op): scale the same 15-sample direct window [45:60] by this gain in dB
# instead of zeroing it (e.g. -6 -> half amplitude). Used for the eval-only partial-suppression sweep.
_DIRECT_GAIN_DB = float(os.environ["DIRECT_GAIN_DB"]) if os.environ.get("DIRECT_GAIN_DB") else None


def _load_wave1(wpath):
    import soundfile as sf
    y, _ = sf.read(wpath, frames=WINDOW, dtype="float32", always_2d=True)   # (<=WINDOW, 2)
    if y.shape[0] < WINDOW:
        y = np.pad(y, ((0, WINDOW - y.shape[0]), (0, 0)))
    if _DROP_DIRECT > 0:
        y[_DIRECT_LO:_DIRECT_LO + _DROP_DIRECT] = 0.0
    if _DIRECT_GAIN_DB is not None:                                          # partial suppression (eval-time sweep)
        y[_DIRECT_LO:_DIRECT_LO + 15] *= 10.0 ** (_DIRECT_GAIN_DB / 20.0)
    return torch.from_numpy(y.T.copy())                                     # (2, WINDOW)


def _load_wave(scene, front, mode):
    """Stacked waveform (len(_CH[mode]), WINDOW), channels in _CH[mode] order."""
    chans = _CH[mode]
    offs = sorted({o for o, _ in chans})
    step = dict(zip(offs, _group_steps(front, offs)))
    wav = {o: _load_wave1(f"{ROOT}/{scene}/audio_wav/audio_{step[o]:03d}.wav") for o in offs}
    return torch.cat([wav[o][e:e + 1] for o, e in chans], 0)


_AUG_PAIRED = os.environ.get("AUG_PAIRED", "0") == "1"   # cycle 19: emit spec_clean next to the augmented spec (train items)
_SPEC_CACHE = os.environ.get("REPLICA_SPEC_CACHE", "") if (HOP, WIN, N_FFT, WINDOW) == (160, 400, 512, 2799) else ""   # output of tools/build_spec_cache_replica.py (fp32, bit-identical to on-the-fly)
assert not (_SPEC_CACHE and (os.environ.get("AUG_CAPTURE", "0") == "1" or os.environ.get("EXC_NORM", "0") == "1")), "AUG_CAPTURE/EXC_NORM with REPLICA_SPEC_CACHE: cached specs bypass _stft_mag, the waveform transform would silently vanish"


def _spec1(scene, step):
    """Binaural spec (2,256,512) for one step: load from cache if present, else compute on the fly."""
    if _SPEC_CACHE:
        p = f"{_SPEC_CACHE}/{scene}/spec_{step:03d}.npy"
        if os.path.exists(p):
            return torch.from_numpy(np.load(p))
    return _stft_mag(_load_wave1(f"{ROOT}/{scene}/audio_wav/audio_{step:03d}.wav"))


_LOG1P = float(os.environ.get("SPEC_LOG1P", "0") or 0)


def _spec(scene, front, mode):
    """Assemble step caches in the mode's channel order (identical to _stft_mag(_load_wave(...)))."""
    chans = _CH[mode]
    offs = sorted({o for o, _ in chans})
    step = dict(zip(offs, _group_steps(front, offs)))
    sp = {o: _spec1(scene, step[o]) for o in offs}
    if _EAR_MEAN:                                   # interaural-cue ablation: both ears := (L+R)/2 per pose
        sp = {o: s.mean(0, keepdim=True).expand(2, -1, -1) for o, s in sp.items()}
    out = torch.cat([sp[o][e:e + 1] for o, e in chans], 0)
    # SPEC_LOG1P=<gain> (unset -> off, byte-identical): amplitude compression log1p(gain * |STFT|) applied in training
    # AND evaluation. The raw magnitude is heavy-tailed (the direct arrival is ~20-200x the late echoes), 2026-11-19.
    return torch.log1p(_LOG1P * out) if _LOG1P > 0 else out


# EAR_MEAN=1 (default off -> byte-identical): replace both ear spectrograms of every pose by their mean, in training
# AND evaluation, i.e. a model trained without any interaural level/spectral difference (rebuttal C5WK, interaural cues).
_EAR_MEAN = os.environ.get("EAR_MEAN", "") == "1"


# ---- --pair-feat ipd / ildipd (2026-11-02, ported from data_gibson.py 2026-11-01): interaural PHASE
# planes. The magnitude spec above discards phase, so these are computed from the waveform with the
# SAME STFT and the SAME nearest resize, following E135 (/root/local1/changwoo/e135/data_0422_bin.py
# cue_channels): dphi = angle(S_L * conj(S_R)) on the raw (257, T) STFT, planes cos(dphi)*IPD_SCALE and
# sin(dphi)*IPD_SCALE, resized AFTER cos/sin. Per channel the sin plane is ear-signed (+ for L, - for R)
# so each observation sees phi_own - phi_other. IPD_SCALE = E135's measured Replica-train value
# (results/cue_scale.json: std(mag)/std(cos IPD) = 0.6476), same env knob E135_SCALE_IPD. EMIT_IPD
# defaults to False: the trainer / evaluator set it for pair_feat in (ipd, ildipd); every other path
# returns the plain batch dict, unchanged. Phase planes are never cached (the spec cache holds
# magnitudes) and bypass aug3dio (which only touches _stft_mag).
IPD_SCALE = float(os.environ.get("E135_SCALE_IPD", "0.6476"))
EMIT_IPD = False
# IPD_MODE (2026-12-10, env, default "raw" = the planes above, unchanged): "wcoh" = magnitude- and
# coherence-weighted phase. The cross-spectrum S_L conj(S_R) and both powers are averaged over a 3x3
# (frequency x frame) neighbourhood; the complex coherence C / sqrt(P_L P_R) (|.| <= 1, angle = IPD) is
# multiplied by an energy gate e / (e + median_clip(e)), e = sqrt(P_L P_R), so silent / noise-only bins
# go to ~0 instead of entering at full variance; time is resampled bilinearly (no frame replication).
# Planes [Re, Im] * IPD_W_SCALE (std matched to the magnitude plane on train clips, ipd_wcoh_scale.py).
IPD_MODE = os.environ.get("IPD_MODE", "raw")
IPD_W_SCALE = float(os.environ.get("IPD_W_SCALE", "1.0"))


def _wcoh_planes(S):
    k = torch.ones(1, 1, 3, 3) / 9.0
    sm = lambda x: F.conv2d(x.unsqueeze(0).unsqueeze(0), k, padding=1)[0, 0]
    C = S[0] * torch.conj(S[1])
    cr, ci = sm(C.real), sm(C.imag)
    pl, pr = sm(S[0].abs() ** 2), sm(S[1].abs() ** 2)
    e = (pl * pr).clamp_min(0).sqrt()
    coh_r, coh_i = cr / (e + 1e-12), ci / (e + 1e-12)
    g = e / (e + e.median() + 1e-12)
    x = torch.stack([coh_r * g, coh_i * g]) * IPD_W_SCALE
    # "wcoh" (the arm run on 2026-12-10) resamples bilinearly; "wcohn" uses nearest like the raw planes,
    # so that "wcohn" vs raw isolates the weighting (review 2026-12-10: wcoh confounds weighting and resize)
    return F.interpolate(x.unsqueeze(0), size=(H, W), mode=("nearest" if IPD_MODE == "wcohn" else "bilinear"),
                         **({} if IPD_MODE == "wcohn" else {"align_corners": False}))[0]


def _stft_ipd1(wav2):
    S = torch.stft(wav2, n_fft=N_FFT, hop_length=HOP, win_length=WIN, window=_HANN,
                   center=True, return_complex=True)                      # (2, 257, T) complex, L then R
    if IPD_MODE in ("wcoh", "wcohn"):
        return _wcoh_planes(S)
    dphi = torch.angle(S[0] * torch.conj(S[1]))
    x = torch.stack([torch.cos(dphi), torch.sin(dphi)]) * IPD_SCALE        # (2, 257, T) [cos, sin], L-relative
    return F.interpolate(x.unsqueeze(0), size=(H, W), mode="nearest")[0]   # same resize as _stft_mag


def _ipd1(scene, step):
    return _stft_ipd1(_load_wave1(f"{ROOT}/{scene}/audio_wav/audio_{step:03d}.wav"))


_IPD_SIGN = {0: torch.tensor([1.0, 1.0]).view(2, 1, 1), 1: torch.tensor([1.0, -1.0]).view(2, 1, 1)}


def _ipd(scene, front, mode):
    """(N, 2, H, W): per channel of _CH[mode] the planes [cos, sgn_ear * sin] of the pair at that slot."""
    chans = _CH[mode]
    offs = sorted({o for o, _ in chans})
    step = dict(zip(offs, _group_steps(front, offs)))
    ip = {o: _ipd1(scene, step[o]) for o in offs}
    return torch.stack([ip[o] * _IPD_SIGN[e] for o, e in chans], 0)


# ---- --pair-feat dualres (2026-11-19): a second magnitude STFT of the SAME waveform at a short window
# (DUAL_STFT = n_fft/win/hop, default 512/64/16), resized to the same (H, W) grid so the two planes are
# aligned in time and frequency. The long window resolves frequency, the short one resolves arrival
# time. Scaled by WIN / win2 so both planes share one amplitude scale (Hann window sum ratio).
# EMIT_DUAL defaults to False -> the batch dict is unchanged.
DUAL_STFT = tuple(int(x) for x in os.environ.get("DUAL_STFT", "512/64/16").split("/"))
EMIT_DUAL = False
_HANN2 = torch.hann_window(DUAL_STFT[1])


def _stft_mag2(wav2):
    s = torch.stft(wav2, n_fft=DUAL_STFT[0], hop_length=DUAL_STFT[2], win_length=DUAL_STFT[1], window=_HANN2,
                   center=True, return_complex=True).abs() * (WIN / DUAL_STFT[1])
    return F.interpolate(s.unsqueeze(0), size=(H, W), mode="nearest")[0]


def _spec2(scene, front, mode):
    chans = _CH[mode]
    offs = sorted({o for o, _ in chans})
    step = dict(zip(offs, _group_steps(front, offs)))
    sp = {o: _stft_mag2(_load_wave1(f"{ROOT}/{scene}/audio_wav/audio_{step[o]:03d}.wav")) for o in offs}
    out = torch.cat([sp[o][e:e + 1] for o, e in chans], 0)
    return torch.log1p(_LOG1P * out) if _LOG1P > 0 else out


def _load_depth(dpath):
    d = np.load(dpath).astype(np.float32)                                   # (512, 1024)
    t = torch.from_numpy(d)[None, None]
    t = F.interpolate(t, size=(H, W), mode="nearest")[0]                    # (1, 256, 512)
    valid = torch.isfinite(t) & (t > 0)
    t = torch.where(valid, t, torch.zeros_like(t))
    return (t / MAX_DEPTH).clamp(0, 1), valid.float()


class _Base(Dataset):
    def __init__(self, split, mode="r2"):
        self.split = split
        assert mode in _CH, f"unknown mode {mode}; have {tuple(_CH)}"
        self.mode = mode
        self.samples = _index(split)

    def __len__(self):
        return len(self.samples)

    def _depth(self, scene, front):
        return _load_depth(f"{ROOT}/{scene}/erp_depth/erp_depth_{front:03d}.npy")


class RotSet(_Base):
    """Multi-view magnitude-STFT spec (2*len(views) ch) + depth/mask."""

    def __getitem__(self, i):
        import augcapture; augcapture._ACTIVE = (getattr(self, "split", "train") == "train")   # augment train items only
        sc, front = self.samples[i]
        depth, mask = self._depth(sc, front)
        d = {"spec": _spec(sc, front, self.mode), "depth": depth, "mask": mask, "idx": i}
        if _AUG_PAIRED and augcapture._ACTIVE and augcapture.enabled():
            # cycle 19 (clean-anchored training): the same item once more with the augmentation off, so the trainer can
            # put a GT loss on the clean view and a consistency term between the two views. Train items only; env off
            # (default) leaves the dict and the RNG stream unchanged.
            augcapture._ACTIVE = False
            try: d["spec_clean"] = _spec(sc, front, self.mode)
            finally: augcapture._ACTIVE = True
        if EMIT_IPD:                      # --pair-feat ipd / ildipd only; default False -> the dict above, unchanged
            d["ipd"] = _ipd(sc, front, self.mode)
        if EMIT_DUAL:
            d["spec2"] = _spec2(sc, front, self.mode)
        return d


class WaveSet(_Base):
    """Multi-view raw waveform (2*len(views), WINDOW) + depth/mask, for EchoScan / EchoDiffusion."""

    def __getitem__(self, i):
        import augcapture; augcapture._ACTIVE = (getattr(self, "split", "train") == "train")   # augment train items only
        sc, front = self.samples[i]
        depth, mask = self._depth(sc, front)
        return {"wave": _load_wave(sc, front, self.mode), "depth": depth, "mask": mask}


class SpecWaveSet(_Base):
    """Both spec AND raw waveform + depth/mask, for EchoDiffusion (needs spec + wave)."""

    def __getitem__(self, i):
        import augcapture; augcapture._ACTIVE = (getattr(self, "split", "train") == "train")   # augment train items only
        sc, front = self.samples[i]
        wave = _load_wave(sc, front, self.mode)
        depth, mask = self._depth(sc, front)
        return {"spec": _stft_mag(wave), "wave": wave, "depth": depth, "mask": mask, "idx": i}


def loader(split, batch_size, shuffle, num_workers, mode="r2", *_ignore, **_kw):
    # only the two determinism kwargs are forwarded (train_oaa.py --deterministic); anything else
    # is still swallowed, so every existing caller builds the exact same DataLoader as before
    return DataLoader(RotSet(split, mode), batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, drop_last=shuffle, pin_memory=True,
                      **{k: v for k, v in _kw.items() if k in ("worker_init_fn", "generator")})


def wave_loader(split, batch_size, shuffle, num_workers, mode="r2"):
    return DataLoader(WaveSet(split, mode), batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, drop_last=shuffle, pin_memory=True)


def spec_wave_loader(split, batch_size, shuffle, num_workers, mode="r2"):
    return DataLoader(SpecWaveSet(split, mode), batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, drop_last=shuffle, pin_memory=True)
