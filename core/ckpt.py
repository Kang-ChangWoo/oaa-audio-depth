"""Rebuild a model from the args saved in its checkpoint (`{"state_dict", "args"}`) and locate run dirs.

build(args, DM) -> (model, dmode, nch, kind, poses)
    kind  "spec" | "wave" (EchoScan consumes the raw waveform)
    dmode the data-module channel mode (r2 / cB / fb / r6 / r8 / ...), nch = channels the model expects
    poses OAA view poses [(yaw, ear)] for that mode (None for other models)
EchoDiffusion checkpoints are not handled here (isolated env; see eval_echodiffusion.py).
"""
import json
import os
import torch

from model.oaa import OAAv2Depth
from core import pairfeat
from model.batvision import RotDepth
from model import PretrainedResNet, PretrainedViT, BeyondI2DDepth, EchoScanDepth

_BASE_SPEC = {"resnet": PretrainedResNet, "vit": PretrainedViT, "beyond": BeyondI2DDepth}   # train_baseline.py ckpts
_NV2MODE = {2: "r2", 4: "cB", 6: "r6", 8: "r8"}   # fallback when no mode is stored


def build(args, DM):
    """Reconstruct the model from a checkpoint's saved args; DM = data module (core.data.get_data_module())."""
    IN_CH = DM.IN_CH
    poses_for = lambda md: getattr(DM, "POSES", {}).get(md)
    name = args.get("model")
    if name in _BASE_SPEC:
        mode = args.get("mode") or _NV2MODE[args.get("in_ch", 4)]
        in_ch = IN_CH[mode]
        m = _BASE_SPEC[name](in_ch=in_ch, pretrained=False) if name in ("resnet", "vit") \
            else BeyondI2DDepth(in_ch=in_ch, pretrained_material=False)
        return m, mode, in_ch, "spec", None
    if name == "echoscan":
        mode = args.get("mode", "r2")
        return EchoScanDepth(in_ch=IN_CH[mode], fs=args.get("fs", 48000)), mode, IN_CH[mode], "wave", None
    if "feat_c" in args or ("mode" in args and "model" not in args):         # batvision
        mode = args.get("mode", "cB")
        m = RotDepth(in_ch=IN_CH[mode], feat_c=args.get("feat_c", 32), ngf=args.get("ngf", 64))
        return m, mode, IN_CH[mode], "spec", None
    # ---- OAA
    nv = args.get("nviews", 4)
    dmode = args.get("data_mode") or _NV2MODE[nv]
    # --pair-feat stereo/stereoild (2026-11-04): pairfeat.build() collapses each (L,R) pair into ONE
    # observation, so train_oaa.py (295-300) built the model with HALF the observations and solved the
    # pose list the same way. The loader still has to hand over all `nv` channels -- the fold happens
    # after the slice in core/evaluate.py -- so `nv` (returned as nch) stays full and only the model
    # and the pose list halve. Without this a stereo cell fails strict load and eval drops the row.
    _mviews = pairfeat.fold_to(args.get("pair_feat") or "none", nv)   # stackall -> 1, stereo -> nv//2
    if args.get("data_module") and args["data_module"] != DM.__name__:        # checkpoints that recorded their dataset
        raise RuntimeError(f"checkpoint was trained with DATA_MODULE={args['data_module']} but {DM.__name__} is loaded")
    if "stack_planes" in args:
        if (args.get("pair_feat") != "stackall" or nv != args["stack_planes"]
                or IN_CH.get(dmode) != nv or len(poses_for(dmode) or ()) != 1):
            raise RuntimeError("checkpoint stack_planes, data mode or pose count do not match")
    if getattr(DM, "__name__", None) == "data_ambi":
        for key, value in DM.checkpoint_input(dmode).items():
            if args.get(key) != value:
                raise RuntimeError(f"checkpoint {key}={args.get(key)} != loaded data_ambi {value}")
    for key, env, dflt in (("stft_hop", "HOP", 160), ("stft_win", "WIN", 400), ("stft_nfft", "N_FFT", 512),
                           ("stft_window", "WINDOW", getattr(DM, "WINDOW", 0))):
        want = args.get(key, dflt)                # input-resolution study; the released recipe is 160/400/512
        if want != getattr(DM, env, dflt):
            raise RuntimeError(f"checkpoint was trained with {key.upper()}={want} but the loaded "
                               f"{DM.__name__} uses {getattr(DM, env, dflt)} — re-run with "
                               f"STFT_{env.replace('N_FFT','NFFT')}={want}")
    # The released model is the full-resolution multi-scale OAA with AdaLN conditioning; refuse checkpoints
    # trained with research-only options that this code base no longer implements.
    for k, want in (("cond_mode", "adaln"), ("full_res_enc", True), ("multi_scale_lift", True)):
        assert args.get(k, want) == want, f"unsupported checkpoint: {k}={args.get(k)}"
    for k in ("rope", "full_res_gated"):
        assert not args.get(k), f"unsupported checkpoint option: {k}"
    assert (args.get("ctx_mode") or "none") == "none", "unsupported checkpoint option: ctx_mode"
    # NOTE: checkpoints without `rounds_wired` were trained before rounds/lift reached the model; they are
    # rounds=2 / 16x32 regardless of the stored args (load_state_dict(strict) guards the mismatch).
    wired = args.get("rounds_wired", False)
    if args.get("audio_backbone") and args["audio_backbone"] != "cnn":     # 0820 AFM-encoder runs
        from model.audio_backbones_0820 import build_afm_model
        m = build_afm_model(args, pretrained=False)        # weights come from the checkpoint state_dict
        poses = poses_for(dmode)
        if args.get("yaw_flip") and poses:
            poses = [(-y, e) for (y, e) in poses]
        return m, dmode, nv, "spec", poses
    m = OAAv2Depth(C=args.get("dim", 256), nviews=_mviews, dec_deep=args.get("dec_deep", True),
                   stem_stride1=args.get("stem_stride1", False) or False, max_depth=args.get("max_depth", 10.0),
                   rounds=args.get("rounds", 2) if wired else 2,
                   lh=args.get("lift_h", 16) if wired else 16, lw=args.get("lift_w", 32) if wired else 32,
                   no_pose_emb=args.get("no_pose_emb", False) or False, no_ray_emb=args.get("no_ray_emb", False) or False,
                   no_geo_bias=args.get("no_geo_bias", False) or False, no_tf_pe=args.get("no_tf_pe", False) or False,
                   no_cross=args.get("no_cross", False) or False,
                   # weight-sharing ablation (2026-11-06); absent in every earlier checkpoint and the
                   # default is the weight-shared reference encoder, so old args rebuild unchanged
                   unshared_enc=args.get("unshared_enc", False) or False,
                   # input instance-normalisation baseline (cycle 23, 2026-12-06); absent in every earlier checkpoint
                   inst_norm=args.get("inst_norm", False) or False,
                   # attention/fusion variants; absent in every pre-2026-10-13 checkpoint, and the
                   # defaults below are exactly the reference model, so old args rebuild unchanged
                   qk_norm=args.get("qk_norm", False) or False, ray_gate=args.get("ray_gate", False) or False,
                   view_fusion=args.get("view_fusion") or "global",
                   # parameter-level tuning of those variants. Absent in every earlier checkpoint;
                   # the defaults below are exactly the reference model.
                   logit_scale_init=args.get("logit_scale_init", 0.0) or 0.0,
                   geo_scale_init=args.get("geo_scale_init", 0.0) or 0.0,
                   ray_gate_mode=args.get("ray_gate_mode") or "scalar",
                   ray_gate_init=args.get("ray_gate_init", 0.0) or 0.0,
                   fine_skip_init=args.get("fine_skip_init", 0.0) or 0.0,
                   # decoder seam handling; absent in every earlier checkpoint -> reference zero padding
                   erp_circular=args.get("erp_circular", False) or False,
                   # architecture repairs (archfix_, 2026-10-16); absent in every earlier
                   # checkpoint, and these defaults are exactly the reference model
                   fine_layerscale=args.get("fine_layerscale", 0.0) or 0.0,
                   registers=args.get("registers", 0) or 0,
                   scene_registers=args.get("scene_registers", False) or False,
                   geo_basis=args.get("geo_basis") or "raw",
                   # GeoFiLM; absent in every earlier checkpoint -> reference (no film). Without
                   # this line a trained --geo-value-film run fails strict load and eval.py drops
                   # the row with a bare [skip <run>], leaving the baselines standing alone.
                   geo_value_film=args.get("geo_value_film", False) or False,
                   # C1 content abstention gate; absent in every earlier checkpoint ->
                   # reference. Same reason as the line above: without it a trained
                   # --film-lse run fails strict load and eval.py drops the row silently.
                   film_lse=args.get("film_lse", False) or False,
                   # SwiGLU in the erp blocks; absent in every earlier checkpoint -> reference GELU
                   ffn_swiglu=args.get("ffn_swiglu") or "off",
                   # mid-band structure variants (2026-10-17); absent in every earlier checkpoint
                   # -> reference. Same reason as the GeoFiLM line above: without these two a
                   # trained cell fails strict load and eval.py drops the row with a bare
                   # `[skip <run>]`, leaving the baselines standing alone in the table.
                   pose_reinject=args.get("pose_reinject", False) or False,
                   geo_ray_gain=args.get("geo_ray_gain", False) or False,
                   # value-dispersion readout (2026-10-17); absent in every earlier checkpoint
                   # -> reference. Same strict-load reason as the lines above.
                   value_moments=args.get("value_moments", False) or False,
                   # arrival-time / selection structure variants (2026-10-17); absent in every
                   # earlier checkpoint -> reference. Same strict-load reason as the lines above:
                   # a trained cell rebuilt without its switch fails load_state_dict(strict=True)
                   # and eval.py drops the row with a bare `[skip <run>]`, so the cell is
                   # UNSCOREABLE after a full training run. That is the hole 11b7202 had to patch.
                   tof_value_code=args.get("tof_value_code", False) or False,
                   tof_tau_inject=args.get("tof_tau_inject", False) or False,
                   cross_reread=args.get("cross_reread", False) or False,
                   geo_key_coupling=args.get("geo_key_coupling", False) or False,
                   # encoder time-axis tokenisation (H1, 2026-10-18); absent in every earlier
                   # checkpoint -> reference. Same strict-load reason: stride-(2,1) stages have the
                   # SAME parameter tensors as the reference, so a trained cell rebuilt without the
                   # switch would load cleanly and then be SCORED WITH THE WRONG FORWARD.
                   enc_time_stride1=args.get("enc_time_stride1", False) or False,
                   # pair input planes (--pair-feat, 2026-10-27); absent in every earlier
                   # checkpoint -> "none" -> in_ch=1, the reference. Without this line an ild /
                   # partner cell (stem conv with 2 input planes) fails strict load and eval.py
                   # drops the row with a bare `[skip <run>]`. core/evaluate.py builds the planes.
                   fine_geo_fuse=args.get("fine_geo_fuse", False) or False,
                   range_bins=args.get("range_bins", 0) or 0, drop_path=args.get("drop_path", 0.0) or 0.0,
                   range_evidence=args.get("range_evidence", 0) or 0,
                   in_ch=pairfeat.in_ch(args.get("pair_feat") or "none", nv))
    poses = poses_for(dmode)
    if args.get("yaw_flip") and poses:
        poses = [(-y, e) for (y, e) in poses]
    if _mviews != nv and poses:
        # train_oaa.py 298-300 does exactly this for both folds: stereo keeps one pose per (L,R)
        # pair, stackall keeps the first pose only. Testing folds_pairs here made every stackall
        # checkpoint fail with "view_pose len must be 1".
        poses = list(poses)[::2][:_mviews]
    if args.get("pose_blind"):
        poses = [(0.0, 1.0)] * _mviews
    elif args.get("ear_blind") and poses:
        poses = [(y, 1.0) for (y, _) in poses]
    return m, dmode, nv, "spec", poses


def resolve_run(run, search_dirs):
    """Find <dir>/<run>/ across search_dirs (e.g. ["out", "comparison"])."""
    for d in search_dirs:
        if os.path.isdir(os.path.join(d, run)):
            return os.path.join(d, run)
    raise FileNotFoundError(f"run '{run}' not found under {search_dirs}")


_MANIFEST_STFT = {"STFT_HOP": "stft_hop", "STFT_WIN": "stft_win",
                  "STFT_NFFT": "stft_nfft", "STFT_WINDOW": "stft_window"}


def _stft_from_manifest(run_dir, args):
    """train_oaa.py stamps the STFT it trained with into the run's manifest.json, NOT into the
    checkpoint args. Without this, build()'s guard reads its own default 160 for a hop-16 run
    and refuses it -- and eval.py catches that per run and only prints `[skip <run>]`, so a
    hop-16 scoring pass silently drops every OAA row while keeping the baselines. Filling the
    args from the manifest makes the guard compare real values with real values.

    This does NOT loosen the guard: a run whose manifest really records hop 160 still raises
    under a hop-16 data module, and a run with no manifest keeps the old default behaviour.
    """
    p = os.path.join(run_dir, "manifest.json")
    if not os.path.exists(p):
        return args
    try:
        st = (json.load(open(p)) or {}).get("stft") or {}
    except Exception:
        return args
    for env, key in _MANIFEST_STFT.items():
        if key not in args and env in st:
            args = dict(args, **{key: int(st[env])})
    return args


def load_run(run_dir, DM, ckpt="best", device="cpu"):
    """Load <run_dir>/<ckpt>.pth -> (model (eval mode, on device), dmode, nch, kind, poses, ck_dict)."""
    ck = torch.load(os.path.join(run_dir, f"{ckpt}.pth"), map_location="cpu", weights_only=False)
    model, dmode, nch, kind, poses = build(_stft_from_manifest(run_dir, ck["args"]), DM)
    model.load_state_dict(ck["state_dict"]); model.to(device).eval()
    return model, dmode, nch, kind, poses, ck
