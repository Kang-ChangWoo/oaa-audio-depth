"""Run the Amendment 4 acoustic gate. Exit 3 on a failed gate."""

import json
import os
import sys
from pathlib import Path

# Import first to establish the CPU-only environment before loading numerical libraries.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.ambi_20261213.synth_binaural import (
    BATCH, CONVENTION, HERE, MANIFEST, REPO, Synthesizer, ear_response,
    file_md5, r8_steps, replica_splits, sha256, write_json,
)

import numpy as np
import torch
from scipy.fft import irfft, next_fast_len, rfft, rfftfreq

import data_0422 as replica
import data_ssyn

BANDS = ((500, 1000), (1000, 2000), (2000, 4000), (4000, 8000), (8000, 16000))
LAG_BANDS = ((0, 1500), (500, 1000), (1000, 1500))
CONTROL_SLOTS = {"lr_swapped": [0, 1, 2, 3], "reversed_rotation": [1, 3],
                 "offset_180": [0, 1, 2, 3]}
RESULT = HERE / "results/ssyn_gate.json"

# Compact the nearest-resized model STFT along time without changing the correlation.
FRAMES = 1 + data_ssyn.WINDOW // data_ssyn.HOP
_, COLS, REPEATS = np.unique(np.arange(data_ssyn.W) * FRAMES // data_ssyn.W,
                             return_index=True, return_counts=True)
STFT_FREQS = (np.arange(data_ssyn.H) * (1 + data_ssyn.N_FFT // 2) // data_ssyn.H
              * replica.SR / data_ssyn.N_FFT)


def bands_at(freqs, bands):
    return [(freqs >= lo) & (freqs < hi) for lo, hi in bands]


def features(waves):
    """Model magnitude planes, full-window band ILD and L-minus-R cross-correlation lag signs."""
    chans = torch.from_numpy(waves.reshape(-1, data_ssyn.WINDOW).copy())
    spec = replica._stft_mag_unaugmented(chans, data_ssyn.N_FFT, data_ssyn.WIN,
                                        data_ssyn.HOP, data_ssyn._HANN)
    mag = spec[..., COLS].numpy().reshape(*waves.shape[:-1], data_ssyn.H, FRAMES)
    window_freqs = rfftfreq(data_ssyn.WINDOW, 1 / replica.SR)
    power = abs(rfft(waves, axis=-1)) ** 2
    energy = np.stack([power[..., band].sum(axis=-1, dtype=np.float64)
                       for band in bands_at(window_freqs, BANDS)], axis=-1)
    ild = 10 * np.log10(energy[..., 0, :] / energy[..., 1, :])
    nt = data_ssyn.WINDOW
    nfft = next_fast_len(2 * nt - 1)
    fft = rfft(waves.astype(np.float64), nfft, axis=-1)
    cross = fft[..., 0, :] * fft[..., 1, :].conj()
    lags = []
    for band in bands_at(rfftfreq(nfft, 1 / replica.SR), LAG_BANDS):
        corr = irfft(cross * band, nfft, axis=-1)
        corr = np.concatenate([corr[..., -(nt - 1):], corr[..., :nt]], axis=-1)
        lags.append(np.sign(corr.argmax(axis=-1) - (nt - 1)))
    return mag, ild, np.stack(lags, axis=-1)


def mag_correlations(x, y):
    out = []
    for band in bands_at(STFT_FREQS, BANDS):
        p, q = x[..., band, :].astype(np.float64), y[..., band, :].astype(np.float64)
        n = band.sum() * REPEATS.sum()
        p = p - (p.sum(axis=-2) @ REPEATS)[..., None, None] / n
        q = q - (q.sum(axis=-2) @ REPEATS)[..., None, None] / n
        pq = (p * q).sum(axis=-2) @ REPEATS
        pp, qq = (p ** 2).sum(axis=-2) @ REPEATS, (q ** 2).sum(axis=-2) @ REPEATS
        out.append(pq / np.sqrt(pp * qq))
    return np.stack(out, axis=-1)


def select(features_, slots, swap=False):
    mag, ild, lag = features_
    if swap:
        return mag[:, slots, ::-1], -ild[:, slots], -lag[:, slots]
    return mag[:, slots], ild[:, slots], lag[:, slots]


def measure(left, right):
    mag, ild, lag = left
    ref_mag, ref_ild, ref_lag = right
    return mag_correlations(mag, ref_mag), ild, ref_ild, lag, ref_lag


def summarize(chunks):
    mag, ild, ref_ild, lag, ref_lag = [np.concatenate(parts) for parts in zip(*chunks, strict=True)]
    u, v = ild - ild.mean(axis=0), ref_ild - ref_ild.mean(axis=0)
    ild_r = (u * v).sum(axis=0) / np.sqrt((u ** 2).sum(axis=0) * (v ** 2).sum(axis=0))
    return {"samples": len(ild), "headings_per_sample": ild.shape[1],
            "mag_stft_r": mag.mean(axis=(0, 1, 2)).tolist(),
            "ild_r": ild_r.mean(axis=0).tolist(),
            "lag_sign_agreement": (lag == ref_lag).mean(axis=(0, 1)).tolist(),
            "lag_sign_both_zero": ((lag == 0) & (ref_lag == 0)).mean(axis=(0, 1)).tolist()}


def validation(synth, cache, manifest, counts):
    names = ("synth_vs_render", "ceiling", "correct_independent_slots", "correct_quarter_turns",
             "own_render_vs_render", *CONTROL_SLOTS)
    metrics = {name: [] for name in names}
    for scene, count in counts.items():
        print(f"gate: {scene}", flush=True)
        path = cache / f"{scene}_ssyn8.npy"
        if file_md5(path) != manifest["scenes"][scene]["md5"]:
            raise ValueError(f"{scene}: synthesis checksum mismatch")
        cached = data_ssyn.scene_cache(cache, scene, count)
        amb, yaws = synth.scene(scene, count, manifest["ear_response"]["heading_order_deg_erp"])
        correct = cached.reshape(count, 4, 2, data_ssyn.WINDOW)
        own = np.concatenate([synth.synthesize(amb[i:i + BATCH], yaws[i:i + BATCH, None])[:, 0]
                              for i in range(0, count, BATCH)])
        np.testing.assert_array_equal(correct[:, 0], own)
        rendered = np.stack([replica._load_wave1(f"{replica.ROOT}/{scene}/audio_wav/audio_{i:03d}.wav").numpy()
                             for i in range(count)])
        for start in range(0, count, BATCH):
            stop = min(start + BATCH, count)
            steps = r8_steps(range(start, stop))
            x, y, z = (features(waves) for waves in (correct[start:stop], rendered[steps], own[steps]))
            comparisons = {
                "synth_vs_render": (x, y),
                "ceiling": (select(x, [1, 2, 3]), select(z, [1, 2, 3])),
                "correct_independent_slots": (select(x, [1, 2, 3]), select(y, [1, 2, 3])),
                "correct_quarter_turns": (select(x, [1, 3]), select(y, [1, 3])),
                "own_render_vs_render": (select(z, [0]), select(y, [0])),
                "lr_swapped": (select(x, [0, 1, 2, 3], swap=True), y),
                "reversed_rotation": (select(x, [3, 1]), select(y, [1, 3])),
                "offset_180": (select(x, [2, 3, 0, 1]), y),
            }
            for name, (left, right) in comparisons.items():
                metrics[name].append(measure(left, right))
    return {name: summarize(chunks) for name, chunks in metrics.items()}


def amplitude():
    sbin, ssyn = replica.RotSet("train", "r8"), data_ssyn.RotSet("train", "r8")
    assert sbin.samples == ssyn.samples
    indices = np.linspace(0, len(sbin) - 1, 64, dtype=int)
    out = {"indices": indices.tolist(), "split": "train", "n": len(indices), "echo_only_start_column": 40}
    for name, dataset in (("sbin8", sbin), ("ssyn8", ssyn)):
        x = np.stack([dataset[int(i)]["spec"].numpy() for i in indices])
        out[name] = {"mean": float(x.mean(dtype=np.float64)), "std": float(x.std(dtype=np.float64)),
                     "ch_mean": x.mean(axis=(0, 2, 3), dtype=np.float64).tolist(),
                     "ch_std": x.std(axis=(0, 2, 3), dtype=np.float64).tolist(),
                     "median": float(np.median(x)), "max": float(x.max()),
                     "mean_echo_only": float(x[..., 40:].mean(dtype=np.float64)),
                     "planes": int(x.shape[1])}
        del x
    out["ratio_ssyn8_over_sbin8"] = out["ssyn8"]["mean"] / out["sbin8"]["mean"]
    prior = json.loads((HERE / "results/input_amplitude_check.json").read_text())
    out["amendment_3_sbin8_mean"] = next(arm["mean"] for arm in prior["arms"] if arm["arm"] == "sbin8")
    return out


def verdict(scores, amp):
    correct = scores["synth_vs_render"]
    ratios = [r / c for r, c in zip(correct["mag_stft_r"], scores["ceiling"]["mag_stft_r"], strict=True)]
    criteria = {"ceiling_ratio_at_least_0_85_by_band": {
        f"{lo}-{hi}": ratios[i] >= 0.85 for i, (lo, hi) in enumerate(BANDS[:3])
    }}
    controls = {}
    for name, slots in CONTROL_SLOTS.items():
        baseline = scores["correct_quarter_turns"] if name == "reversed_rotation" else correct
        gains = {key: float(np.mean(np.array(baseline[key][:3]) - scores[name][key][:3]))
                 for key in ("mag_stft_r", "ild_r")}
        controls[name] = {"relative_heading_slots": slots, "mean_correct_minus_control": gains,
                          "mag_stft_margin_passed": gains["mag_stft_r"] >= 0.10,
                          "ild_margin_passed": gains["ild_r"] >= 0.10,
                          "passed": max(gains.values()) >= 0.10}
    criteria["correct_beats_each_wrong_control"] = controls
    criteria["lag_sign_beats_lr_swapped"] = correct["lag_sign_agreement"][0] > scores["lr_swapped"]["lag_sign_agreement"][0]
    criteria["input_amplitude_within_factor_3"] = 1 / 3 < amp["ratio_ssyn8_over_sbin8"] < 3
    passed = (all(criteria["ceiling_ratio_at_least_0_85_by_band"].values())
              and all(c["passed"] for c in controls.values())
              and criteria["lag_sign_beats_lr_swapped"] and criteria["input_amplitude_within_factor_3"])
    return ratios, criteria, passed


def main():
    torch.set_num_threads(1)
    if any(os.environ.get(k) for k in ("DROP_DIRECT", "DIRECT_GAIN_DB", "AUGMENT_3DIO", "AUG_CAPTURE",
                                       "AUG_PAIRED", "EXC_NORM", "SPEC_LOG1P", "EAR_MEAN")):
        raise ValueError("the registered gate requires the unaugmented sbin8 input and direct sound")
    cache = Path(os.environ["AMBI_CACHE"])
    manifest_path = cache / MANIFEST
    manifest = json.loads(manifest_path.read_bytes())
    ear_path = REPO / manifest["ear_response"]["response_file"]
    g, source = ear_response(ear_path)
    if source != manifest["ear_response"] or sha256(CONVENTION) != manifest["convention_sha256"]:
        raise ValueError("ear fit or SH convention differs from synthesis provenance")
    counts = replica_splits()["val"]
    scores = validation(Synthesizer(g), cache, manifest, counts)
    amp = amplitude()
    ratios, criteria, passed = verdict(scores, amp)
    sibling_result = ear_path.with_name("observability.json")
    sibling = json.loads(sibling_result.read_text())
    write_json(RESULT, {
        "status": "pass" if passed else "clean R2 not obtainable with this ear model",
        "passed": passed, "criteria": criteria, "val_scenes": counts,
        "bands_hz": BANDS, "lag_bands_hz": LAG_BANDS,
        "method": {
            "mag_stft_r": "Pearson across band pixels of each resized STFT plane; mean over samples, slots and ears.",
            "ild_r": "Pearson across samples of 10 log10(left / right window-FFT band energy), then mean across slots.",
            "lag_sign": "Sign of the maximum L vs R cross-correlation after band-limiting; zero is a separate sign. "
                        "Only 0–1500 Hz enters the gate; subbands are descriptive.",
            "ceiling": "Same heading, two independent Ambisonic renders: front step vs target step. "
                       "Slots 1–3 only; slot 0 would compare a render to itself.",
            "synth_vs_render": "All four relative headings of each front step, including slot 0.",
            "own_render_vs_render": "Each step synthesized from its own capture at its own yaw, counted once.",
        },
        "ear_response": source, "direct": manifest["direct"], "convention_sha256": manifest["convention_sha256"],
        "cache_manifest_sha256": sha256(manifest_path), "correlations": scores,
        "mag_stft_ceiling_ratio": ratios, "amplitude": amp,
        "sibling_render_coherence": {
            "reported_range_0_5_to_4_khz": [0.60, 0.88],
            "source": str(sibling_result.relative_to(REPO)),
            "bands": [{"hz": b["hz"], "coherence2_by_degree": b["render_to_render_coherence2_by_degree"]}
                      for b in sibling["bands"] if b["hz"][0] >= 500 and b["hz"][1] <= 4000],
        },
    })
    print(f"{RESULT.name}: {'PASS' if passed else 'FAIL'}", flush=True)
    if not passed:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
