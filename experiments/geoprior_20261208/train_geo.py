"""OAA trainer.

Recipe:
  * masked L1 depth loss only (depth / max_depth in [0,1], valid-pixel mask)
  * AdamW (wd 1e-4), linear warmup + cosine decay, grad-clip 1.0, bf16 autocast
  * EMA 0.999 of the weights (the EMA weights are what is saved and evaluated)
  * optional observation-token masking (--subset-aug / --vdrop-*) for nviews > 4
  * model selection on val: pooled cos-latitude-weighted MAE (--select mae, the reference) or the
    per-image cos-latitude-weighted MSE (--select mse, = the table RMSE's square, 2026-10-18).
    Both minima are kept (best_mae.pth / best_mse.pth); best.pth is a copy of the selected one, so
    eval.py and every older scorer keep reading the same file name. Test numbers come from eval.py

Run (Replica 8 obs.):  DATA_MODULE=data_0422 python train_oaa.py --run-name oaa_r8 --nviews 8 \
                         --lr 5e-4 --warmup-ep 4 --epochs 40 --batch-size 3 --accum 11 --subset-aug --vdrop-kmax 4
See configs/ for the exact per-run settings behind every reported number.
"""
import os, json, math, time, argparse, copy, random, shutil
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import torch.distributed as dist
import numpy as np
import torch

from core.data import get_data_module
from core.metrics import cos_lat, depth_loss
from core import pairfeat
from model.oaa import (OAAv2Depth, VIEW_FUSIONS, RAY_GATE_MODES, GEO_BASES, SWIGLU_MODES,
                       IDENTITY_INIT_PARAM_SUFFIXES, yaw_roll_target)


def _seed_worker(worker_id):
    """DataLoader worker_init_fn used only under --deterministic: PyTorch seeds each worker's torch
    and `random` from base_seed+worker_id, but NOT numpy -- seed both from torch.initial_seed()."""
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s); random.seed(s)

@torch.no_grad()
def quick_val(model, va, device, max_depth, wlat, nv, vp=None, pf=None):
    """-> dict. `val_mae_m` is the reference selection scalar, computed by the SAME statements in the
    SAME order as before (pooled over every weighted pixel of the split) -- it is what every landed
    train_done.json holds and what `--select mae` keeps minimising, so it must not move a bit.

    The three added numbers are PER-IMAGE, exactly `core.metrics.MetricAccumulator`'s expressions
    (image-wise cos-latitude-weighted mean, then mean over images), which is how the table is scored:
      val_mse_m2  mean over images of the weighted MSE  (= what `--select mse` minimises)
      val_rmse    mean over images of sqrt(weighted MSE) == MetricAccumulator "RMSE"
      val_absrel  == MetricAccumulator "AbsRel"
    They are reported in hist[] for every cell from 2026-10-18 on, selected or not, so the two
    selection rules can be compared for free on every landed run.
    """
    model.eval(); tot = wn = 0.0
    s_mse = s_rmse = s_absrel = 0.0; n_img = 0
    pi = lambda num, den: (num.flatten(1).sum(1) / den.flatten(1).sum(1).clamp(min=1e-6))
    for b in va:
        sp = b["spec"][:, :nv].to(device)
        if pf is not None and pf[0] != "none":      # --pair-feat planes (pf=None / "none": untouched)
            sp = pairfeat.build(sp, pf[1], pf[0], ipd=(_ipd_planes(b, nv, device) if "ipd" in b else None),
                                spec2=(b["spec2"][:, :nv].to(device) if "spec2" in b else None))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            D = model(sp, view_poses=vp).float() * max_depth
        gt = b["depth"].to(device) * max_depth
        w = wlat * b["mask"].to(device)
        tot += ((D - gt).abs() * w).sum().item(); wn += w.sum().item()
        B = D.shape[0]
        mse_i = pi(((D - gt) ** 2) * w, w)                                  # (B,) per-image weighted MSE
        s_mse += float(mse_i.mean()) * B
        s_rmse += float(mse_i.clamp(min=0).sqrt().mean()) * B
        s_absrel += float(pi((D - gt).abs() / gt.clamp(min=0.1) * w, w).mean()) * B
        n_img += B
    return {"val_mae_m": tot / max(wn, 1e-6),
            "val_mse_m2": s_mse / max(n_img, 1), "val_rmse": s_rmse / max(n_img, 1),
            "val_absrel": s_absrel / max(n_img, 1), "n_img": n_img}


_IPD_CONST = None      # --ipd-const: (N,2,H,W) planes that replace every sample's phase planes (heading-label control)


def _ipd_planes(b, nv, device):
    """The loader's phase planes, or (control) the same constant planes for every sample: the
    train-set mean per channel, which keeps what identifies the heading/ear and removes what the
    sample's own echo says about direction."""
    x = b["ipd"][:, :nv].to(device, non_blocking=True)
    if _IPD_CONST is None:
        return x
    return _IPD_CONST[:nv].to(device=device, dtype=x.dtype).unsqueeze(0).expand_as(x)


def make_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", required=True)
    p.add_argument("--nviews", type=int, default=4, choices=[2, 4, 6, 8])
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--rounds", type=int, default=2)     # alternating intra/inter attention rounds
    p.add_argument("--lift-h", type=int, default=16)    # panoramic query grid (elevation x azimuth); must divide 256/512
    p.add_argument("--lift-w", type=int, default=32)
    p.add_argument("--stem-stride1", action="store_true")   # stride-1 stem on the native input (no 2x upsample)
    p.add_argument("--unshared-enc", action="store_true")  # per-observation encoders: same architecture, NO weight sharing
    p.add_argument("--data-mode", default="")   # loader channel mode override (default derived from nviews)
    p.add_argument("--accum", type=int, default=1)   # grad-accumulation steps: effective batch = batch-size*accum
    p.add_argument("--paired-clean", action="store_true")   # cycle 19: GT loss on the clean view too (needs AUG_PAIRED=1 in the data module)
    p.add_argument("--consist-w", type=float, default=0.0)
    p.add_argument("--inst-norm", action="store_true")  # cycle 23: per-observation per-frequency standardisation of log1p|STFT| over time (train+eval, stored in args)  # cycle 19: w * masked L1(pred(aug), pred(clean).detach()); 0 = off
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--wd", type=float, default=1e-4)
    # observation-token masking (used for nviews > 4)
    p.add_argument("--subset-aug", action="store_true")   # zero out random observations per batch (poses fixed)
    p.add_argument("--vdrop-p", type=float, default=0.5)   # probability per batch
    p.add_argument("--vdrop-kmax", type=int, default=4)    # max observations zeroed
    p.add_argument("--vdrop-kstep", type=int, default=2)   # 2 = even counts only; 1 = any count
    p.add_argument("--vdrop-start", type=int, default=0)   # curriculum: masking off before this epoch
    p.add_argument("--vdrop-ramp", type=int, default=1)    # epochs to ramp p up to vdrop-p after start
    p.add_argument("--resume", default="")                 # last.pth: restore raw/EMA/opt and continue to --epochs
    p.add_argument("--init", default="")                   # best.pth: load EMA weights only, fresh optimizer/schedule (fine-tune)
    # input-cue ablations (Table: input cues)
    p.add_argument("--pose-blind", action="store_true")   # same pose (0,+1) for every observation
    p.add_argument("--ear-blind", action="store_true")     # keep yaw, drop ear sign (all +1)
    p.add_argument("--yaw-flip", action="store_true")      # negate label yaws (dataset yaw-sign convention)
    # module ablations (Table: components), trained from scratch
    p.add_argument("--no-pose-emb", action="store_true")
    p.add_argument("--no-ray-emb", action="store_true")
    p.add_argument("--no-geo-bias", action="store_true")
    p.add_argument("--no-tf-pe", action="store_true")
    p.add_argument("--no-cross", action="store_true")      # baseline (a): no ray-observation cross-attention
    # attention / fusion / loss / masking variants (all default-off => reference recipe)
    p.add_argument("--qk-norm", action="store_true")       # E1: RMS-normalised ray-cross Q/K + learnable head scales
    p.add_argument("--ray-gate", action="store_true")      # E2: identity-initialised per-(ray,head) output gate
    p.add_argument("--view-fusion", default="global", choices=list(VIEW_FUSIONS))   # E4
    p.add_argument("--depth-loss", default="plain", choices=["plain", "spherical"])  # E5
    p.add_argument("--explicit-obs-mask", action="store_true")   # E6: true masking instead of zeroed spectrograms
    p.add_argument("--dump-attn-stats", action="store_true")     # diagnostics only, never feeds the loss
    # parameter-level tuning of the variants above. Every default reproduces the reference exactly.
    # Motivated by one measurement: the zero/identity-initialised parameters barely move in 40
    # epochs (logit_scale 3-11 %, fine_to_dec RMS 0.0057 vs the decoder's own 0.0173).
    p.add_argument("--param-lr-mult", type=float, default=1.0)   # LR multiplier for exactly that set
    p.add_argument("--logit-scale-init", type=float, default=0.0)   # log-scale; 0 -> multiplier 1
    p.add_argument("--geo-scale-init", type=float, default=0.0)
    p.add_argument("--ray-gate-mode", default="scalar", choices=list(RAY_GATE_MODES))
    p.add_argument("--ray-gate-init", type=float, default=0.0)   # gate = 2*sigmoid(init); 0 -> 1.0
    p.add_argument("--fine-skip-init", type=float, default=0.0)  # std of the fine-skip conv init
    # architecture repairs (archfix_, 2026-10-16). All default off => reference recipe, bit for bit.
    p.add_argument("--fine-layerscale", type=float, default=0.0)   # B1: LayerScale gamma on the fine skip (0 = off)
    p.add_argument("--registers", type=int, default=0)             # B2: register tokens in the ray cross-attention
    p.add_argument("--scene-registers", action="store_true")       # B3: registers carry a pooled scene code
    p.add_argument("--geo-basis", default="raw", choices=list(GEO_BASES))   # B4: raw 5 numbers | degree-4 real SH
    p.add_argument("--geo-value-film", action="store_true")         # GeoFiLM: geometry-conditioned value readout
    # C1 (2026-10-16): one logsumexp column on the GeoFiLM film input, +8 parameters.
    # Requires --geo-value-film; the content half of "how hard to read this observation".
    p.add_argument("--film-lse", action="store_true")
    p.add_argument("--value-moments", action="store_true",
                   help="identity-initialised attention value-dispersion readout (+dim parameters)")
    # Python's `random` is only consulted by --subset-aug and --yaw-roll-aug, and it is NOT
    # seeded by default. Seeding it is the right thing for a NEW family, but turning it on
    # unconditionally would change the augmentation stream of every cell that carries one of
    # those two flags, making already-landed seeds of the same family incomparable to future
    # ones. So it is a flag, default off: existing families keep their stream bit-for-bit.
    p.add_argument("--seed-python-rng", action="store_true",
                   help="also seed Python's random (only affects --subset-aug / --yaw-roll-aug cells)")
    # run-to-run determinism switch (detcheck, 2026-10-18). Same node, same seed, same commit gave
    # best val MAE 9.26 % apart (nodediff _a/_b), so this isolates "kernel nondeterminism" as the
    # cause: cudnn.deterministic, benchmark off, use_deterministic_algorithms(warn_only),
    # CUBLAS_WORKSPACE_CONFIG, seeded DataLoader workers + sampler generator. Default off => the
    # reference path is untouched, statement for statement (no flag is read anywhere else).
    p.add_argument("--deterministic", action="store_true",
                   help="cudnn.deterministic + benchmark off + use_deterministic_algorithms(warn_only) "
                        "+ CUBLAS_WORKSPACE_CONFIG=:4096:8 + seeded DataLoader workers/generator")
    # warn_only=True leaves the SDPA flash-attention backward nondeterministic (torch 2.8 warns so,
    # attention_backward.cu:110). strict = warn_only=False: flash attention takes its deterministic
    # backward and any op with no deterministic implementation raises instead of warning.
    p.add_argument("--deterministic-strict", action="store_true",
                   help="--deterministic with warn_only=False (implies --deterministic)")
    # D1/D2 (2026-10-16): SwiGLU in the 4 erp refinement blocks. "wide" keeps hidden 2C and breaks
    # the 15.45 M ceiling (approved); "matched" shrinks hidden so the parameter count is neutral.
    p.add_argument("--ffn-swiglu", default="off", choices=list(SWIGLU_MODES))
    # mid-band structure variants (2026-10-17). Both default off => reference model.
    # re-add the per-observation pose code before each inter-observation block and on the fine
    # ray-lift query, each through its own zero-init per-channel gamma (+(rounds+1)*dim params)
    p.add_argument("--pose-reinject", action="store_true")
    # per-(ray, head) gain on the cross-attention output, predicted outside the softmax from the
    # observation-mean geometry features plus the ray direction (+(gf+3)*heads + heads params)
    p.add_argument("--geo-ray-gain", action="store_true")
    # arrival-time / selection structure variants (2026-10-17). All four default off => reference.
    # attention-weighted fixed sin/cos time code added to the value readout, per-(head, channel)
    # zero-init gain (+dim params)
    p.add_argument("--tof-value-code", action="store_true")
    # the attention-weighted arrival time tau_bar (one scalar per ray, in metres) Fourier-lifted
    # and sent to the block output through one zero-init affine (+(2*16+1)*dim params)
    p.add_argument("--tof-tau-inject", action="store_true")
    # read the observation tokens a SECOND time with the refined rays as the query, same ray_mic
    # weights, mixed in through a zero-init per-channel gamma (+dim params)
    p.add_argument("--cross-reread", action="store_true")
    # geometry features + raw ray direction -> per-head key-space vector, inner product with the
    # keys, added to the logits, so geometry can select a token and not only an observation
    # (+(gf+3)*dim params)
    p.add_argument("--geo-key-coupling", action="store_true")
    # encoder time-axis tokenisation (H1, 2026-10-18). The last two ViewEncoder stages stride (2,1):
    # frequency is halved, the time (= arrival-distance) axis is kept at 128 columns through
    # stages 3-4 and mean-pooled to the reference 64 (fine tap) / 32 (tokens) at the interfaces.
    # +0 parameters, same token grid, same fine tap; activations of those two stages grow 2x/4x.
    # Default off => reference encoder, module for module.
    p.add_argument("--enc-time-stride1", action="store_true")
    # far-field / RMSE-directed switches (2026-10-14). All default off => reference recipe, bit for bit.
    p.add_argument("--aux-l2", type=float, default=0.0)      # additive masked MSE weight; L1 stays the objective
    p.add_argument("--erp-circular", action="store_true")    # decoder convs wrap the ERP azimuth seam (no new params)
    p.add_argument("--yaw-roll-aug", action="store_true")    # per batch: roll the ERP target, shift declared yaws (exact symmetry)
    # checkpoint selection scalar (2026-10-18, H0-A). `mae` = the reference: pooled val MAE, the
    # file best.pth is bit-for-bit what the old trainer wrote. `mse` = per-image cos-weighted MSE,
    # the square of the table's RMSE. Both minima are ALWAYS saved (best_mae.pth, best_mse.pth);
    # the flag only decides which one best.pth is a copy of. It does not touch the model, the loss,
    # the data or the schedule, so it is NOT a model arg: core/ckpt.py build() ignores it.
    # input-resolution lane (2026-10-19, hop-160 re-measurement). The data module reads
    # STFT_NFFT / STFT_WIN / STFT_HOP from the environment when it is imported, and the queue
    # launcher exports the hop-16 triple on every command, so a per-cell triple needs a flag that
    # writes those three variables BEFORE get_data_module() imports the module. Default None =>
    # os.environ is not touched and the no-flag path is statement-identical. What gets stamped into
    # args.stft_* and manifest["stft"] below is still read off the LOADED module, not this string.
    p.add_argument("--stft-override", default=None, metavar="NFFT/WIN/HOP",
                   help="e.g. 512/400/160 (released recipe) or 512/64/16; overrides the STFT_* env")
    # pair (two-ear) input planes (2026-10-27, core/pairfeat.py). Default "none" => the spec tensor
    # is handed to the model untouched (the same object), so the reference path is bit-identical.
    # ild / partner build the model with in_ch=2 (stem conv 1->2 planes, +288 parameters);
    # earmean keeps in_ch=1 and replaces both ears of a pair by their mean (input ablation).
    p.add_argument("--pair-feat", default="none", choices=list(pairfeat.KINDS))
    p.add_argument("--range-bins", type=int, default=0)      # K log-spaced range bins, depth = expectation (0 = sigmoid head)
    p.add_argument("--drop-path", type=float, default=0.0)   # stochastic depth on fusion rounds / ERP blocks
    p.add_argument("--fine-geo-fuse", action="store_true")   # geometry/content-weighted fusion of the fine skip (zero-init = mean)
    p.add_argument("--select", default="mae", choices=["mae", "mse"])
    p.add_argument("--warmup-ep", type=float, default=4.0)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-depth", type=float, default=10.0)
    p.add_argument("--out-dir", default="out")
    # geometry-prior feasibility (experiments/geoprior_20261208, HQ directive 2026-12-08 section 3)
    p.add_argument("--geo-dec-init", default="",
                   help="geo_dec.pth from stage1_depth_ae.py: load up_stages/head from the depth autoencoder")
    # J2 (A x B): encoder-only initialisation from Developer B's SSL checkpoint. Same flag names and
    # semantics as devB's train_oaa.py (--init <ckpt> --init-encoder-only [--enc-lr-mult m]).
    p.add_argument("--init-encoder-only", action="store_true",
                   help="with --init: load only the encoder-path tensors (enc/enc_extra/tf_pe/pose_emb/intra/inter); the decoder keeps what it has (seeded init or --geo-dec-init)")
    p.add_argument("--enc-lr-mult", type=float, default=1.0, help="LR multiplier for the encoder-path tensors")
    p.add_argument("--geo-dec-freeze-random", action="store_true",
                   help="control: freeze the decoder at its RANDOM init (no stage-1 weights); separates the effect of the pretrained content from the effect of not training the decoder")
    p.add_argument("--geo-dec-freeze", action="store_true",
                   help="freeze up_stages/head (arm 2); requires --geo-dec-init")
    p.add_argument("--shuffled-echo", action="store_true",
                   help="control arm: per-batch roll(1) of the spec tensor breaks the echo<->depth pairing")
    p.add_argument("--val-every", type=int, default=1,
                   help="validate (+ best/last save) every N epochs and on the last epoch; 1 = reference")
    p.add_argument("--range-evidence", type=int, default=0,
                   help="D: K-bin per-ray range-support bottleneck between the acoustic side and the decoder "
                        "(no fine skip); with --geo-dec-init the stage-1 ev_to_lat is loaded too")
    p.add_argument("--extra-plane-zero-init", action="store_true",
                   help="pair-feature planes enter through zero-initialised stem weights (start = magnitude-only model)")
    p.add_argument("--rel-pose-inter", action="store_true",
                   help="H-a: inter-observation attention scores depend only on relative pose (relpose.py)")
    p.add_argument("--ipd-const", default="",
                   help="control for --pair-feat ipd: path to a (N,2,H,W) tensor (ipd_mean.py) used instead of each "
                        "sample's phase planes, in training and validation")
    p.add_argument("--pair-frac", type=float, default=1.0,
                   help="fraction of the train split used (fixed permutation seed 12345, shared by every arm)")
    return p


def main():
    a = make_parser().parse_args()
    if a.deterministic_strict:
        a.deterministic = True
    if a.deterministic:
        # must be in the environment before the first cuBLAS handle is created; setdefault keeps an
        # explicit export (e.g. :16:8) in force instead of overriding it.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=not a.deterministic_strict)
    if a.stft_override:
        _nfft, _win, _hop = (int(x) for x in a.stft_override.split("/"))
        os.environ["STFT_NFFT"], os.environ["STFT_WIN"], os.environ["STFT_HOP"] = str(_nfft), str(_win), str(_hop)
    _DM = get_data_module()      # load AFTER parsing/configuring the input recipe
    if pairfeat.needs_ipd(a.pair_feat):          # ipd (2026-11-01) and ildipd (2026-11-02)
        # phase planes come from the loader (data module EMIT_IPD): data_gibson, data_0422 (not data_mp3d)
        assert hasattr(_DM, "EMIT_IPD"), f"--pair-feat {a.pair_feat}: {_DM.__name__} has no EMIT_IPD (ipd loader)"
        _DM.EMIT_IPD = True
        if a.ipd_const:
            global _IPD_CONST
            _IPD_CONST = torch.load(a.ipd_const, map_location="cpu")["mean"]
        a.ipd_scale = float(_DM.IPD_SCALE)
        a.ipd_mode = getattr(_DM, "IPD_MODE", "raw"); a.ipd_w_scale = float(getattr(_DM, "IPD_W_SCALE", 1.0))        # stamped into the manifest args; absent for every other run
    if pairfeat.needs_dual(a.pair_feat):         # dualres (2026-11-19): second-resolution planes from the loader
        assert hasattr(_DM, "EMIT_DUAL"), f"--pair-feat {a.pair_feat}: {_DM.__name__} has no EMIT_DUAL"
        _DM.EMIT_DUAL = True
        a.dual_stft = "/".join(str(x) for x in _DM.DUAL_STFT)   # stamped into the manifest args
    loader = _DM.loader
    # ckpt-args compatibility flags (eval.build reads them): this trainer always uses the full-resolution
    # multi-scale model with AdaLN conditioning and passes rounds/lift to the model.
    a.full_res = a.full_res_enc = a.multi_scale_lift = a.dec_deep = a.rounds_wired = True; a.cond_mode = "adaln"
    a.data_module = os.environ.get("DATA_MODULE", "data_mp3d")   # recorded so eval.py can refuse a dataset mismatch
    # Keep preprocessing with the weights: copying best.pth alone must not silently fall back
    # to hop=160. The manifest remains a fallback for older checkpoints.
    for key, attr in (("stft_hop", "HOP"), ("stft_win", "WIN"),
                      ("stft_nfft", "N_FFT"), ("stft_window", "WINDOW")):
        setattr(a, key, int(getattr(_DM, attr)))
    # DDP: auto-enabled under torchrun --nproc_per_node=N. Effective batch = batch-size(per-GPU) x world x accum.
    ddp = "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1
    rank, world = (int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])) if ddp else (0, 1)
    if ddp:
        dist.init_process_group("nccl")
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    is_main = rank == 0
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    if a.seed_python_rng:
        random.seed(a.seed)
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0))) if ddp else torch.device("cuda")
    rd = os.path.join(a.out_dir, a.run_name)
    if is_main:
        os.makedirs(rd, exist_ok=True)

    dmode = a.data_mode or {2: "r2", 4: "cB", 6: "r6", 8: "r8"}[a.nviews]
    # (slot, ear) list of the loader's channels, only consulted when --pair-feat is on
    pf_chans = list(_DM._CH[dmode][:a.nviews]) if a.pair_feat != "none" else None
    pf = (a.pair_feat, pf_chans)
    _ld = loader
    if ddp:
        from torch.utils.data import DataLoader, distributed as tdist
        tr_set = _DM.RotSet("train", dmode)
        tr_sampler = tdist.DistributedSampler(tr_set, num_replicas=world, rank=rank, shuffle=True, seed=a.seed)
        tr = DataLoader(tr_set, batch_size=a.batch_size, sampler=tr_sampler,
                        num_workers=a.num_workers, drop_last=True, pin_memory=True)
    else:
        _ld_kw = {}
        if a.deterministic:      # seeded sampler permutation + seeded workers; OFF passes nothing extra
            _g = torch.Generator(); _g.manual_seed(a.seed)
            _ld_kw = dict(worker_init_fn=_seed_worker, generator=_g)
        if a.pair_frac < 1.0:
            # deterministic subset, identical for every arm/seed: permutation drawn from a FIXED
            # generator (12345), independent of --seed, so arms compare on the same pairs
            from torch.utils.data import DataLoader as _DL, Subset as _Sub
            _set = _DM.RotSet("train", dmode)
            _g12 = torch.Generator(); _g12.manual_seed(12345)
            _idx = torch.randperm(len(_set), generator=_g12)[: max(1, int(a.pair_frac * len(_set)))].tolist()
            tr = _DL(_Sub(_set, _idx), batch_size=a.batch_size, shuffle=True,
                     num_workers=a.num_workers, drop_last=True, pin_memory=True, **_ld_kw)
        else:
            tr = _ld("train", a.batch_size, True, a.num_workers, dmode, **_ld_kw)
    # val batch follows the train micro-batch (capped at 32): with full_res_enc at 6/8ch a bs-32
    # val forward spikes 6-8 GB above the training footprint and OOMs the epoch-0 validation.
    va = _ld("val", min(32, max(a.batch_size, 4)), False, a.num_workers, dmode)
    vp = getattr(_DM, "POSES", {}).get(dmode)   # OAA view_poses for this mode (None -> model default)
    if a.yaw_flip and vp:
        # dataset yaw convention (locations.json: +90 deg about +y, habitat -z forward = physical left) is
        # opposite to the model ERP convention (+z front, az +90 = +x right): negate label yaws
        vp = [(-y, e) for (y, e) in vp]
    if a.pose_blind:
        vp = [(0.0, 1.0)] * a.nviews             # same capacity, pose information removed
    elif a.ear_blind:
        vp = [(y, 1.0) for (y, e) in (vp or [])] or None

    if a.explicit_obs_mask and not a.subset_aug:
        print("[warn] --explicit-obs-mask without --subset-aug: every observation is always valid, "
              "so the mask is all-ones and training is identical to the reference recipe", flush=True)
    # --pair-feat stereo/stereoild (2026-10-31): build() folds each (L,R) pair into ONE observation,
    # so the model must be built with HALF the observations and half the pose list. 2-channel only:
    # both ears share a heading, so the surviving pose is the pair's pose and nothing is invented.
    # stackall (2026-11-06) folds EVERY channel into one observation, so the factor is not 2.
    _mviews = pairfeat.fold_to(a.pair_feat, a.nviews)
    if _mviews != a.nviews and vp is not None:
        vp = list(vp)[::2][:_mviews]        # stereo: one pose per pair; stackall: the first pose
    model = OAAv2Depth(C=a.dim, nviews=_mviews, rounds=a.rounds, lh=a.lift_h, lw=a.lift_w,
                       stem_stride1=a.stem_stride1, max_depth=a.max_depth,
                       no_pose_emb=a.no_pose_emb, no_ray_emb=a.no_ray_emb, no_geo_bias=a.no_geo_bias,
                       no_tf_pe=a.no_tf_pe, no_cross=a.no_cross,
                       qk_norm=a.qk_norm, ray_gate=a.ray_gate, view_fusion=a.view_fusion,
                       logit_scale_init=a.logit_scale_init, geo_scale_init=a.geo_scale_init,
                       ray_gate_mode=a.ray_gate_mode, ray_gate_init=a.ray_gate_init,
                       fine_skip_init=a.fine_skip_init, erp_circular=a.erp_circular,
                       fine_layerscale=a.fine_layerscale, registers=a.registers,
                       scene_registers=a.scene_registers, geo_basis=a.geo_basis,
                       geo_value_film=a.geo_value_film, film_lse=a.film_lse,
                       ffn_swiglu=a.ffn_swiglu,
                       pose_reinject=a.pose_reinject, geo_ray_gain=a.geo_ray_gain,
                       value_moments=a.value_moments,
                       tof_value_code=a.tof_value_code, tof_tau_inject=a.tof_tau_inject,
                       cross_reread=a.cross_reread,
                       geo_key_coupling=a.geo_key_coupling,
                       enc_time_stride1=a.enc_time_stride1,
                       unshared_enc=a.unshared_enc, fine_geo_fuse=a.fine_geo_fuse, range_bins=a.range_bins, drop_path=a.drop_path, inst_norm=a.inst_norm,
                       range_evidence=a.range_evidence,
                       in_ch=pairfeat.in_ch(a.pair_feat, a.nviews)).to(device)
    if a.extra_plane_zero_init and model.in_ch > 1:
        # the extra input planes start with zero stem weights and the magnitude plane gets back the
        # in_ch = 1 initial scale, so the model starts as the magnitude-only model in distribution
        with torch.no_grad():
            for _e in [model.enc] + list(model.enc_extra or []):
                _c = _e.stem[0]; _c.weight[:, 1:].zero_(); _c.weight[:, :1].mul_(model.in_ch ** 0.5); _c.bias.mul_(model.in_ch ** 0.5)
        print(f"[zero-init] stem weights of {model.in_ch - 1} extra plane(s) zeroed", flush=True)
    if a.rel_pose_inter:                    # H-a: relative-pose inter-observation attention (relpose.py)
        import relpose
        relpose.patch(model, vp if vp is not None else model.view_pose)
        print(f"[relpose] inter-observation attention replaced ({len(model.inter)} rounds)", flush=True)
    if a.geo_dec_init:                      # stage-1 geometry prior -> decoder weights
        _gd = torch.load(a.geo_dec_init, map_location="cpu", weights_only=False)
        _missing, _unexpected = model.load_state_dict(_gd["dec_state"], strict=False)
        assert not _unexpected, f"geo-dec-init keys not in the model: {_unexpected[:4]}"
        _nload = len(_gd["dec_state"])
        print(f"[geo] decoder init from {a.geo_dec_init}: {_nload} tensors "
              f"(ae_val {_gd.get('ae_val_mae_m'):.4f}m)", flush=True)
    if a.geo_dec_freeze_random:
        assert not a.geo_dec_init and not a.geo_dec_freeze, "--geo-dec-freeze-random is the no-init control"
    if a.geo_dec_freeze or a.geo_dec_freeze_random:
        assert a.geo_dec_init or a.geo_dec_freeze_random, "--geo-dec-freeze without --geo-dec-init freezes random weights"
        _nfroze = 0
        for _n, _q in model.named_parameters():
            if _n.startswith(("up_stages.", "head.", "ev_to_lat.")):
                _q.requires_grad_(False); _nfroze += 1
        print(f"[geo] decoder frozen: {_nfroze} tensors", flush=True)
    # env-gated encoder chunking (ENC_CHUNK=<n>, default off). On the A6000s the shared encoder's
    # batched conv overflows (finite inputs -> ~1e37) once its effective batch B*nviews exceeds ~16
    # (traced 2026-11-07, experiments/rebuttal_C5WK_1_efficiency); training at batch 3 x nv 8 = 24 sits
    # in that regime and drops ~40% of micro-batches to non-finite forwards. Chunking is split+cat,
    # differentiable and bit-equivalent, so gradients are the reference ones. Applied per-instance
    # (the closure captures that instance's own bound forward), so it must be applied AFTER the EMA
    # deepcopy to both copies -- see the call sites below.
    _enc_chunk = int(os.environ.get("ENC_CHUNK", "0"))

    def _apply_enc_chunk(m):
        if _enc_chunk <= 0:
            return
        _f = m.enc.forward

        def _chunked_enc(x, _CH=_enc_chunk, _f=_f):
            outs = [_f(x[i:i + _CH]) for i in range(0, x.shape[0], _CH)]
            return (tuple(torch.cat([o[j] for o in outs], 0) for j in range(len(outs[0])))
                    if isinstance(outs[0], tuple) else torch.cat(outs, 0))
        m.enc.forward = _chunked_enc
    if is_main:
        print(f"[cfg] {vars(a)} params={sum(x.numel() for x in model.parameters())/1e6:.2f}M ddp_world={world}", flush=True)
        # readback of the determinism state actually in force (both modes print it, so an OFF run
        # documents the torch defaults it ran under)
        print(f"[det] flag={a.deterministic} strict={a.deterministic_strict} cudnn.deterministic={torch.backends.cudnn.deterministic} "
              f"cudnn.benchmark={torch.backends.cudnn.benchmark} "
              f"use_deterministic_algorithms={torch.are_deterministic_algorithms_enabled()} "
              f"CUBLAS_WORKSPACE_CONFIG={os.environ.get('CUBLAS_WORKSPACE_CONFIG')}", flush=True)
        # run git in the REPO, not in the launcher's cwd: `git_dirty` / `git_diff` were null in every
        # manifest written so far, because a launcher that cd'd anywhere else got "not a repository"
        # on stderr and an empty stdout, which `or None` then recorded as "clean". git_sha survived
        # only through the _sha_nogit fallback below, which reads .git/HEAD by path.
        _REPO = os.path.dirname(os.path.abspath(__file__))
        _sh = lambda c: (__import__("subprocess").run(c, shell=True, capture_output=True, text=True,
                                                      cwd=_REPO).stdout.strip() or None)
        # Provenance the run directory could not answer before (2026-10-14). The STFT settings are
        # module-level env reads in the data module (STFT_NFFT / STFT_WIN / STFT_HOP, plus MP3D's
        # STFT_WINDOW crop), so a manifest without them cannot tell "ran at the released hop 160"
        # apart from "ran with STFT_HOP exported to something else" -- that had to be re-derived by
        # reading the launcher and the live process environment. Stamp what the LOADED data module
        # actually holds, not the env, so an unset env is recorded as the default that was used;
        # env_overrides separately records which of them were explicitly exported.
        _stft = {k: getattr(_DM, k, None) for k in ("N_FFT", "WIN", "HOP", "WINDOW")}
        _stft = {"STFT_NFFT": _stft["N_FFT"], "STFT_WIN": _stft["WIN"], "STFT_HOP": _stft["HOP"],
                 "STFT_WINDOW": _stft["WINDOW"],
                 "env_overrides": {k: os.environ[k] for k in
                                   ("STFT_NFFT", "STFT_WIN", "STFT_HOP", "STFT_WINDOW")
                                   if k in os.environ}}
        def _sha_nogit():   # the training container has no git binary -> every manifest so far wrote null
            try:
                g = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".git")
                h = open(os.path.join(g, "HEAD")).read().strip()
                if not h.startswith("ref: "):
                    return h
                ref = h[5:]
                if os.path.exists(os.path.join(g, ref)):
                    return open(os.path.join(g, ref)).read().strip()
                for ln in open(os.path.join(g, "packed-refs")):
                    if ln.rstrip().endswith(" " + ref):
                        return ln.split()[0]
            except Exception:
                return None
            return None
        json.dump({"args": vars(a), "params_m": sum(x.numel() for x in model.parameters()) / 1e6,
                   "git_sha": _sh("git rev-parse HEAD") or _sha_nogit(), "git_dirty": _sh("git status --short"),
                   "git_diff": _sh("git diff"), "data_module": a.data_module, "dmode": dmode,
                   "ddp_world": world,
                   "stft": _stft,
                   "view_poses": vp, "split_sizes": {"train": len(tr.dataset), "val": len(va.dataset)},
                   "torch": torch.__version__, "cuda": torch.version.cuda,
                   "gpu": torch.cuda.get_device_name(device) if torch.cuda.is_available() else None,
                   "steps_per_ep_note": "filled after the scheduler is built"},
                  open(os.path.join(rd, "manifest.json"), "w"), indent=2, default=str)
    raw_model = model
    if ddp:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[int(os.environ["LOCAL_RANK"])],
                                                          find_unused_parameters=True)  # aux_head is not in the loss

    _ENC_PREFIX = ("enc.", "enc_extra.", "tf_pe", "pose_emb.", "intra.", "inter.")
    if a.param_lr_mult == 1.0 and a.enc_lr_mult == 1.0:
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)   # reference path
    elif a.param_lr_mult == 1.0:
        _encp = [q for n, q in raw_model.named_parameters() if n.startswith(_ENC_PREFIX)]
        _rest = [q for n, q in raw_model.named_parameters() if not n.startswith(_ENC_PREFIX)]
        opt = torch.optim.AdamW([{"params": _rest, "lr": a.lr}, {"params": _encp, "lr": a.lr * a.enc_lr_mult}], weight_decay=a.wd)
        if is_main:
            print(f"[enc-lr] {len(_encp)} encoder-path tensors at lr x{a.enc_lr_mult}, {len(_rest)} others at lr {a.lr}", flush=True)
    else:
        assert a.enc_lr_mult == 1.0, "--enc-lr-mult and --param-lr-mult are not combined"
        # one parameter group for the zero/identity-initialised set, one for everything else. The
        # LambdaLR below scales both groups by the same factor, so the ratio is held all the way
        # through warmup and cosine decay.
        idm, rest = [], []
        for n, q in raw_model.named_parameters():
            (idm if n.endswith(IDENTITY_INIT_PARAM_SUFFIXES) else rest).append(q)
        opt = torch.optim.AdamW([{"params": rest, "lr": a.lr},
                                 {"params": idm, "lr": a.lr * a.param_lr_mult}], weight_decay=a.wd)
        if is_main:
            print(f"[param-lr] {len(idm)} identity-init tensors at lr x{a.param_lr_mult}, "
                  f"{len(rest)} others at lr {a.lr}", flush=True)
    accum = max(1, a.accum)
    steps_per_ep = math.ceil(len(tr) / accum)        # optimizer steps (schedule counts these, not micro-batches)
    total = a.epochs * steps_per_ep; warm = max(1, int(a.warmup_ep * steps_per_ep))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    wlat = cos_lat(256, device).view(1, 1, 256, 1)
    ema = copy.deepcopy(raw_model)
    for q in ema.parameters():
        q.requires_grad_(False)
    _apply_enc_chunk(raw_model); _apply_enc_chunk(ema)       # per-instance closures (see ENC_CHUNK above)
    if _enc_chunk > 0 and is_main:
        print(f"[enc-chunk] encoder forward chunked to <= {_enc_chunk} views/call (raw + ema)", flush=True)

    if a.init:                                       # fine-tune: load weights only (EMA state_dict), fresh opt/schedule
        ck = torch.load(a.init, map_location="cpu", weights_only=False)
        if a.init_encoder_only:
            _keys = ck.get("encoder_keys") or [k for k in ck["state_dict"] if k.startswith(_ENC_PREFIX)]
            _sd = {k: ck["state_dict"][k] for k in _keys}
            assert all(k.startswith(_ENC_PREFIX) for k in _sd), "encoder-only init would overwrite non-encoder tensors"
            _missing = raw_model.load_state_dict(_sd, strict=False).missing_keys
            ema.load_state_dict(_sd, strict=False)
            assert not [k for k in _missing if k.startswith(_ENC_PREFIX)], "encoder-only init: encoder keys missing in the checkpoint"
            if is_main:
                print(f"[init] encoder-path only: {len(_sd)} tensors from {a.init}; {len(_missing)} other tensors untouched "
                      f"(decoder = {'stage-1 weights' if a.geo_dec_init else 'seeded init'})", flush=True)
        else:
            raw_model.load_state_dict(ck["state_dict"]); ema.load_state_dict(ck["state_dict"])
            if is_main:
                print(f"[init] weights from {a.init} (fresh optimizer/schedule)", flush=True)

    start_ep = 0
    if a.resume:                                     # continue training: restore model/EMA/opt, fast-forward the schedule
        ck = torch.load(a.resume, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(ck["raw_state"]); ema.load_state_dict(ck["state_dict"])
        opt.load_state_dict(ck["opt"])
        start_ep = int(ck.get("next_epoch", 0))
        assert start_ep < a.epochs, f"--epochs {a.epochs} <= already-trained {start_ep}"
        for _ in range(start_ep * steps_per_ep):     # move to the current position on the (extended) cosine
            sched.step()
        if is_main:
            print(f"[resume] {a.resume} ep{start_ep}-> lr={opt.param_groups[0]['lr']:.2e}", flush=True)

    best = 1e9; best_mse = 1e9; hist = []
    if a.resume:                                     # resuming in the same run dir: keep the existing best
        _td = os.path.join(os.path.dirname(a.resume), "train_done.json")
        if os.path.exists(_td) and os.path.dirname(a.resume) == rd:
            _j = json.load(open(_td)); best = _j.get("best_val_mae_m", 1e9); hist = _j.get("hist", [])
            best_mse = _j.get("best_val_mse_m2", 1e9)
        if "best_val_mae_m" in ck:                   # interrupted run (no train_done.json): restore the selection state from last.pth
            best = ck["best_val_mae_m"]; best_mse = ck.get("best_val_mse_m2", best_mse); hist = ck.get("hist", hist)

    def _save_best(fname):
        """EMA weights + args -> <rd>/<fname>; the same dict the reference wrote to best.pth."""
        torch.save({"state_dict": ema.state_dict(), "args": vars(a)}, os.path.join(rd, fname))
        if fname == f"best_{a.select}.pth":          # best.pth = the selected minimum, same bytes
            _t = os.path.join(rd, "best.pth.tmp")
            shutil.copyfile(os.path.join(rd, fname), _t); os.replace(_t, os.path.join(rd, "best.pth"))
    nbatch = len(tr)
    for ep in range(start_ep, a.epochs):
        if ddp:
            tr_sampler.set_epoch(ep)
        model.train(); t0 = time.time(); run = 0.0; nb = 0; nskip = 0
        opt.zero_grad()
        for i, b in enumerate(tr):
            spec = b["spec"][:, :a.nviews].to(device, non_blocking=True)
            if a.shuffled_echo and spec.shape[0] > 1:     # control: depth i gets sample i+1's echo
                spec = spec.roll(1, 0)
            gt = b["depth"].to(device); mask = b["mask"].to(device)
            vp_in, spec_in, ov_in, _dropped = vp, spec, None, None
            _paired_spec_c = None
            _vp = a.vdrop_p * min(1.0, max(0.0, (ep - a.vdrop_start + 1) / max(1, a.vdrop_ramp)))
            if a.subset_aug and random.random() < _vp:          # observation-token masking (curriculum ramp)
                # never zero every observation: k < nviews. For folding pair features
                # (stereo/stereoild) one observation is an (L,R) pair, so count and drop in
                # pair units -- otherwise k=6 of 8 ear channels can cover all 4 folded
                # observations and zero the whole input. The non-folding path is unchanged
                # (same RNG calls in the same order), so ctrl/ild stay bit-identical.
                _fold = pairfeat.folds_pairs(a.pair_feat)      # stackall drops in channel units
                _nobs = spec_in.shape[1] // 2 if _fold else spec_in.shape[1]
                _pool = [x for x in range(min(a.vdrop_kstep, 2), a.vdrop_kmax + 1, a.vdrop_kstep)
                         if x < _nobs] or [1]
                k = random.choice(_pool)
                if _fold:
                    assert all(pf_chans[2 * j][0] == pf_chans[2 * j + 1][0] for j in range(_nobs)), \
                        "folding --subset-aug needs consecutive (L,R) channel pairs"
                    idx = [c for j in random.sample(range(_nobs), k) for c in (2 * j, 2 * j + 1)]
                else:
                    idx = random.sample(range(spec_in.shape[1]), k)
                spec_in = spec_in.clone(); spec_in[:, idx] = 0
                _dropped = idx
                if a.explicit_obs_mask:
                    # (B,N) even though this dropout is per-batch, so the model API is already
                    # per-sample for a future per-sample curriculum. view_poses stay untouched:
                    # removing entries would break the fixed view indexing and the ckpt contract.
                    ov_in = torch.ones(spec_in.shape[0], a.nviews, dtype=torch.bool, device=device)
                    ov_in[:, idx] = False
            if a.pair_feat != "none":
                # planes built from the CLEAN spec; a dropped observation (and its partner's pair
                # plane) is zeroed inside build(), so --subset-aug keeps its meaning
                spec_in = pairfeat.build(spec, pf_chans, a.pair_feat, dropped=_dropped,
                                         ipd=(_ipd_planes(b, a.nviews, device) if "ipd" in b else None),
                                         spec2=(b["spec2"][:, :a.nviews].to(device, non_blocking=True)
                                                if "spec2" in b else None))
            if a.yaw_roll_aug:
                # same recording, receiver declared k columns further round, target rolled to match.
                # k is a whole number of fine-grid columns (2*lw of them across 512), so the fine-lift
                # roll in model.oaa._fine_lift is exact; the coarse geometry is continuous in yaw.
                # The RNG is only drawn when the flag is on, so the default recipe's stream is untouched.
                _step = gt.shape[-1] // (2 * raw_model.lw)
                k = _step * random.randrange(2 * raw_model.lw)
                gt, mask, vp_in = yaw_roll_target(gt, mask, vp_in if vp_in is not None else raw_model.view_pose,
                                                  k, gt.shape[-1])
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(os.environ.get("TRAIN_FP32", "") == "")):
                D = model(spec_in, view_poses=vp_in, obs_valid=ov_in)
            loss = None
            if not torch.isfinite(D).all():                           # 3DIO-aug surfaces OAA's rare non-finite forward:
                print(f"[fwdskip] ep{ep} batch{i}: non-finite forward, micro-batch dropped", flush=True)
            else:                                                      # drop it BEFORE backward so no nan grad ever accumulates
                loss = depth_loss(D, gt, mask, a.depth_loss, wlat, a.aux_l2)
                if loss is None:                                       # no weighted-valid pixel anywhere
                    print(f"[skip] ep{ep} batch{i}: empty depth mask, micro-batch dropped", flush=True)
                elif (a.paired_clean or a.consist_w > 0) and "spec_clean" in b:
                    # cycle 19, clean-anchored training. The clean view of the SAME item gets the same observation
                    # dropout. Memory: only ONE autograd graph at a time -- the consistency target is a no-grad clean
                    # forward added to this loss; the clean GT loss gets its own forward+backward after the main
                    # backward below (`_paired_spec_c`). Two graphs at once OOM a 24 GB card. Default path untouched.
                    assert a.pair_feat == "none" and not a.yaw_roll_aug, "paired-clean supports the default input path only"
                    spec_c = b["spec_clean"][:, :a.nviews].to(device, non_blocking=True)
                    if _dropped is not None:
                        spec_c = spec_c.clone(); spec_c[:, _dropped] = 0
                    if a.consist_w > 0:
                        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(os.environ.get("TRAIN_FP32", "") == "")):
                            Dc = model(spec_c, view_poses=vp_in, obs_valid=ov_in)
                        if torch.isfinite(Dc).all():
                            m = mask.float()
                            loss = loss + a.consist_w * ((D.float() - Dc.float()).abs() * m).sum() / m.sum().clamp_min(1.0)
                    if a.paired_clean:
                        _paired_spec_c = spec_c
            if loss is not None:
                # keep the step cadence either way, so --accum defines the effective batch and the
                # LR schedule stays on its pre-registered horizon
                (loss / accum).backward()                              # accumulate grads over `accum` micro-batches
                run += float(loss.detach()); nb += 1
                if _paired_spec_c is not None:                         # cycle 19: clean-view GT loss, own graph
                    del D
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(os.environ.get("TRAIN_FP32", "") == "")):
                        Dc2 = model(_paired_spec_c, view_poses=vp_in, obs_valid=ov_in)
                    if torch.isfinite(Dc2).all():
                        lc = depth_loss(Dc2, gt, mask, a.depth_loss, wlat, a.aux_l2)
                        if lc is not None:
                            (lc / accum).backward(); run += float(lc.detach())
                    del Dc2
                    _paired_spec_c = None
            if (i + 1) % accum == 0 or (i + 1) == nbatch:              # optimizer step per effective batch
                gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                # NaN guard (2026-10-17). clip_grad_norm_ scales EVERY gradient by
                # max_norm/(total_norm+1e-6); when total_norm is nan that factor is nan, so a
                # single bad micro-batch turns the weights AND AdamW's exp_avg into nan and the
                # run can never recover -- relevel_h16_ours_r8_mp3d_s0 burned ep13-17 that way
                # (loss=nan val_MAE=nan for five straight epochs, 4 GPU-hours).
                # Drop the step, keep the cadence: sched.step() still fires, so the LR horizon
                # stays exactly where it was pre-registered. This branch is unreachable while the
                # gradients are finite, so a healthy run is bit-for-bit the reference recipe.
                if not bool(torch.isfinite(gnorm)):   # fwdskip already removes nan micro-batches; clip_grad_norm caps magnitude, so this rarely fires
                    nskip += 1
                    print(f"[nanskip] ep{ep} batch{i}: grad norm {float(gnorm)}, step dropped",
                          flush=True)
                    opt.zero_grad(); sched.step()
                    continue
                opt.step(); sched.step(); opt.zero_grad()
                with torch.no_grad():
                    for q, w in zip(ema.parameters(), raw_model.parameters()):
                        q.mul_(0.999).add_(w, alpha=0.001)
                    for q, w in zip(ema.buffers(), raw_model.buffers()):
                        q.copy_(w)
        run /= max(nb, 1)
        _do_val = ((ep + 1) % max(1, a.val_every) == 0) or (ep + 1 == a.epochs)
        if is_main and not _do_val:
            print(f"[ep {ep:02d}] {time.time()-t0:5.1f}s loss={run:.4f} (no val)", flush=True)
        if is_main and _do_val:
            if a.dump_attn_stats and not a.no_cross:
                ema.ray_mic.collect_stats = True        # sampled during val only; cannot touch training
            _vm = quick_val(ema, va, device, a.max_depth, wlat, a.nviews, vp, pf)
            vmae, vmse = _vm["val_mae_m"], _vm["val_mse_m2"]
            hist.append({"epoch": ep, "loss": run, "val_mae_m": vmae, "nan_steps_skipped": nskip,
                         "val_mse_m2": vmse, "val_rmse": _vm["val_rmse"], "val_absrel": _vm["val_absrel"]})
            print(f"[ep {ep:02d}] {time.time()-t0:5.1f}s loss={run:.4f} val_MAE={vmae:.4f}m"
                  f" val_RMSE={_vm['val_rmse']:.4f}m val_AbsRel={_vm['val_absrel']:.4f}"
                  + (f" nanskip={nskip}" if nskip else ""), flush=True)
            if a.dump_attn_stats and not a.no_cross:
                ema.ray_mic.collect_stats = False
                _st = {k: (v.tolist() if torch.is_tensor(v) else v) for k, v in ema.ray_mic.stats.items()}
                with open(os.path.join(rd, "attn_stats.jsonl"), "a") as _f:
                    _f.write(json.dumps({"epoch": ep, **_st}) + "\n")
            if vmae < best:                          # reference rule; best.pth follows it under --select mae
                best = vmae; _save_best("best_mae.pth")
            if vmse < best_mse:                      # per-image MSE rule; best.pth follows it under --select mse
                best_mse = vmse; _save_best("best_mse.pth")
            # Resumable bundle every epoch (2026-10-17), atomically. The old code wrote last.pth
            # ONCE, after the final epoch, so a run that died mid-training left only best.pth --
            # EMA weights with no raw_state and no optimizer state, which --resume cannot load.
            # Selection is untouched: best.pth is still the val-MAE minimum and is what eval reads.
            _tmp = os.path.join(rd, "last.pth.tmp")
            torch.save({"state_dict": ema.state_dict(), "raw_state": raw_model.state_dict(),
                        "opt": opt.state_dict(), "sched_last_epoch": sched.last_epoch,
                        "next_epoch": ep + 1, "args": vars(a), "best_val_mae_m": best, "best_val_mse_m2": best_mse, "hist": hist}, _tmp)
            os.replace(_tmp, os.path.join(rd, "last.pth"))
        if ddp:
            dist.barrier()
    if is_main:
        # last.pth = resumable bundle: EMA (state_dict, eval-compatible) + raw model + optimizer/scheduler/epoch
        torch.save({"state_dict": ema.state_dict(), "raw_state": raw_model.state_dict(),
                    "opt": opt.state_dict(), "sched_last_epoch": sched.last_epoch,
                    "next_epoch": a.epochs, "args": vars(a), "best_val_mae_m": best, "best_val_mse_m2": best_mse, "hist": hist}, os.path.join(rd, "last.pth"))
        json.dump({"best_val_mae_m": best, "hist": hist, "args": vars(a),
                   "best_val_mse_m2": best_mse, "select": a.select,
                   "best_pth_is": f"best_{a.select}.pth"},
                  open(os.path.join(rd, "train_done.json"), "w"), indent=2)
        print(f"[done] best val MAE={best:.4f}m  best val MSE={best_mse:.4f}m2  "
              f"best.pth=best_{a.select}.pth -> {rd}", flush=True)
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
