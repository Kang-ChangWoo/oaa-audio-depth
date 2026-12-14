"""T1's frozen OAA token interface and four trainable read-outs."""
from dataclasses import dataclass
import hashlib
import importlib
import json
import math
import os
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as functional

from core import ckpt
from model.oaa import OAAv2Depth, _dir_pe, _sh4_basis, _tof_column_metres, _yaw_rot_inv

ARMS = ("G", "F", "Ftshuf", "Fbrand", "Fphys")
CONTROL_SEED = 0
STFT_ATTRS = {"STFT_NFFT": "N_FFT", "STFT_WIN": "WIN", "STFT_HOP": "HOP",
              "STFT_WINDOW": "WINDOW"}


@dataclass
class TokenBatch:
    grid: torch.Tensor  # (batch, observation, frequency, time, channel)
    poses: tuple       # (yaw in radians, ear sign) in observation order
    fine: torch.Tensor

    def flat(self):
        return self.grid.flatten(1, 3)


def ray_read(model, tokens, dir6):
    query = (model.q + model.dir_mlp(dir6).unsqueeze(0)).expand(tokens.grid.size(0), -1, -1)
    return model.ray_mic(query, tokens.flat(), dir6[:, :3], tokens.poses,
                         tokens.grid.shape[2] * tokens.grid.shape[3])


def refine(model, features, dir6):
    features = features + model.glob_dir(dir6).unsqueeze(0)
    for block in model.erp:
        features = block(features)
    return features


class FrozenOAA(nn.Module):
    def __init__(self, model, poses):
        super().__init__()
        unsupported = ("inst_norm", "no_pose_emb", "no_ray_emb", "no_cross", "pose_reinject",
                       "cross_reread", "fine_geo_fuse", "fine_layerscale", "range_evidence", "range_bins")
        if any(getattr(model, key) for key in unsupported):
            raise ValueError("T1 expects the registered plain OAA encoder, fusion and decoder")
        self.model = model.eval().requires_grad_(False)
        self.poses = tuple(tuple(pose) for pose in poses)
        self.train(False)

    def train(self, mode=True):
        # The parent can enter training mode while this entire branch stays frozen.
        return super().train(False)

    @torch.no_grad()
    def tokens(self, spec, view_poses=None):
        model = self.model
        features, poses, pose_feat, fine = model._encode(
            spec, self.poses if view_poses is None else view_poses)
        batch, observations, rows, channels = features.shape
        cond = model.pose_emb(pose_feat).unsqueeze(0).expand(batch, -1, -1).reshape(
            batch * observations, channels)
        for intra, inter in zip(model.intra, model.inter):
            within = intra(features.reshape(batch * observations, rows, channels), cond)
            features = inter(within.reshape(batch, observations, rows, channels))
        grid = features.reshape(batch, observations, model.lh, model.lw, channels)
        return TokenBatch(grid, tuple(poses), fine)

    @torch.no_grad()
    def skip(self, tokens):
        return self.model.fine_to_dec(
            self.model._fine_lift(tokens.fine, tokens.poses, tokens.grid.device))

    @torch.no_grad()
    def reference_depth(self, tokens):
        dir6 = self.model.dir6_buf
        h = refine(self.model, ray_read(self.model, tokens, dir6), dir6)
        return self.model._decode(h, tokens.fine, tokens.poses)

    def forward(self, spec, view_poses=None):
        return self.reference_depth(self.tokens(spec, view_poses))


def load_reference(device="cpu"):
    path = Path(os.environ["REF_CKPT"])
    if path.name != "best.pth":
        raise ValueError("REF_CKPT must point to the reference best.pth")
    if os.environ.get("R0422_SPLIT") != "off3":
        raise ValueError("T1 requires R0422_SPLIT=off3")
    manifest = json.loads((path.parent / "manifest.json").read_text())
    if manifest["data_module"] != "data_0422" or manifest["dmode"] != "r8":
        raise ValueError("T1 requires data_0422 in r8 mode")
    for key in ("REPLICA_ROOT", "OUT_DIR"):
        if not os.environ.get(key):
            raise ValueError(f"set {key} from env.hb.sh")
    transforms = ("AUGMENT_3DIO", "AUG_CAPTURE", "AUG_PAIRED", "EXC_NORM", "DROP_DIRECT",
                  "DIRECT_GAIN_DB", "SPEC_LOG1P", "EAR_MEAN")
    for key in transforms:
        if os.environ.get(key) not in (None, "", "0"):
            raise ValueError(f"T1 requires the reference's unaugmented inputs. Unset {key}")
    for key in STFT_ATTRS:
        value = str(manifest["stft"][key])
        if os.environ.setdefault(key, value) != value:
            raise ValueError(f"{key} does not match the reference manifest")
    dm = importlib.import_module("data_0422")
    model, mode, nch, kind, poses, saved = ckpt.load_run(path.parent, dm, device=device)
    args = ckpt._stft_from_manifest(path.parent, saved["args"])
    for key, attr in STFT_ATTRS.items():
        if getattr(dm, attr) != manifest["stft"][key] or args[key.lower()] != getattr(dm, attr):
            raise ValueError(f"checkpoint, manifest and data-module {key} must agree")
    for key, value in saved["args"].items():
        if key in manifest["args"] and manifest["args"][key] != value:
            raise ValueError(f"checkpoint and manifest disagree on {key}")
    if (not isinstance(model, OAAv2Depth) or (mode, nch, kind) != ("r8", 8, "spec")
            or args["run_name"] != "geoF_ctrlw4_det_s0" or args.get("pair_feat") != "none"
            or (model.nv, model.lh, model.lw) != (8, 16, 32)
            or list(map(list, poses)) != manifest["view_poses"]
            or args["max_depth"] != dm.MAX_DEPTH or model.max_depth_n != dm.MAX_DEPTH
            or Path(dm.ROOT).resolve() != Path(os.environ["REPLICA_ROOT"]).resolve()
            or (dm.H, dm.W) != (256, 512)
            or manifest["split_sizes"] != {"train": 4800, "val": 1200}):
        raise ValueError("checkpoint inputs, poses or lattice differ from the registered reference")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return FrozenOAA(model, poses), dm, args, digest


def sh_basis(directions, poses):
    """Real, ACN/N3D harmonics through degree 2 in each observation's frame."""
    local = torch.stack([_yaw_rot_inv(directions, yaw) for yaw, _ in poses], dim=1)
    # OAA is (right, up, front). The Ambisonic SH axes here are (front, +yaw, up).
    sh = _sh4_basis(local[..., [2, 0, 1]])[..., :9]
    sign = sh.new_tensor([1, -1, 1, -1, 1, -1, 1, -1, 1])
    return sh * sign * math.sqrt(4 * math.pi)


def shifted_dirs(height, width):
    """Shift the OAA ray centres by half a cell in +elevation and +azimuth."""
    el = (torch.arange(height) + 1) * (math.pi / height) - math.pi / 2
    az = (torch.arange(width) + 1) * (2 * math.pi / width) - math.pi
    el, az = torch.meshgrid(el, az, indexing="ij")
    return torch.stack((el.cos() * az.sin(), el.sin(), el.cos() * az.cos()), dim=-1).reshape(-1, 3)


def align_shifted(values, height, width):
    """Interpolate half-cell samples back to OAA centres, wrapping azimuth and clamping elevation."""
    grid = values.reshape(values.size(0), height, width, -1)
    grid = (grid + grid.roll(1, dims=2)) * 0.5
    grid = (grid + torch.cat((grid[:, :1], grid[:, :-1]), dim=1)) * 0.5
    return grid.reshape(values.shape)


class SphericalRead(nn.Module):
    def __init__(self, arm, channels, height, width, max_depth, poses, matched_parameters):
        super().__init__()
        self.height, self.width = height, width
        self.coeffs = nn.Parameter(torch.empty(2, height, 9))
        nn.init.normal_(self.coeffs, std=1 / math.sqrt(len(poses) * height * 9))
        directions = _dir_pe(height, width, "cpu")[:, :3]
        basis = sh_basis(directions, poses)
        self.register_buffer("ear", torch.tensor([int(ear > 0) for _, ear in poses]), persistent=False)
        if arm == "Fbrand":
            generator = torch.Generator().manual_seed(CONTROL_SEED)
            brand = torch.randn(basis.shape, generator=generator) * basis.square().mean((0, 1)).sqrt()
            self.register_buffer("brand", brand)
        else:
            self.register_buffer("basis", basis, persistent=False)
        if arm == "F":
            self.register_buffer("shift_basis", sh_basis(shifted_dirs(height, width), poses),
                                 persistent=False)
        if arm == "Ftshuf":
            generator = torch.Generator().manual_seed(CONTROL_SEED)
            self.register_buffer("permutation", torch.randperm(width, generator=generator))
        self.register_buffer("centres", _tof_column_metres(1, width).float(), persistent=False)
        self.max_depth = max_depth
        self.half_bin = max_depth / (2 * width)

        # The temporal convolution reads adjacent columns. Width in the shared per-column
        # projection matches the replaced query + RayMicAttn parameters using active weights.
        temporal_width = 2 * channels
        fixed = self.coeffs.numel() + temporal_width * (3 * (channels + 1) + 1) + 2
        mix_width = max(1, round((matched_parameters - fixed) / (temporal_width + 3)))
        self.range_head = nn.Sequential(
            nn.Conv2d(channels + 1, temporal_width, (1, 3), padding=(0, 1)),
            nn.GELU(),
            nn.Conv2d(temporal_width, mix_width, 1),
            nn.GELU(),
            nn.Conv2d(mix_width, 2, 1),
        ).to(memory_format=torch.channels_last)

    def volume(self, grid, basis, ear=None):
        weights = torch.einsum("rio,ifo->rif", basis, self.coeffs[self.ear if ear is None else ear])
        batch, _, _, time, channels = grid.shape
        # (rays, observations * frequency) @ (batch, observations * frequency, time * channels)
        return (weights.flatten(1) @ grid.flatten(1, 2).flatten(2)).reshape(
            batch, basis.size(0), time, channels)

    def forward(self, grid, shifted=False):
        basis = self.shift_basis if shifted else (self.brand if hasattr(self, "brand") else self.basis)
        volume = self.volume(grid, basis)
        if hasattr(self, "permutation"):
            volume = volume.index_select(2, self.permutation)
        coords = self.centres.to(volume.dtype).view(1, 1, -1, 1).expand(*volume.shape[:-1], 1)
        volume_and_range = torch.cat((volume, coords), dim=-1)
        scores, offsets = self.range_head(volume_and_range.permute(0, 3, 1, 2)).float().unbind(1)
        prob = scores.softmax(dim=-1)
        expected = (prob * self.centres).sum(-1, keepdim=True)
        offset = ((prob * offsets.tanh()).sum(-1, keepdim=True) * self.half_bin)
        with torch.autocast(device_type=grid.device.type, enabled=False):
            pooled = (prob.unsqueeze(-2) @ volume.float()).squeeze(-2)
        if shifted:
            pooled, expected, offset = (align_shifted(x, self.height, self.width)
                                        for x in (pooled, expected, offset))
        return pooled, expected, offset


class Readout(nn.Module):
    """Contains only trainable read-out state and the registered control buffers."""
    def __init__(self, fresh, arm, poses):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm!r}")
        self.arm = arm
        self.height, self.width, self.channels = fresh.lh, fresh.lw, fresh.C
        self.poses = tuple(tuple(pose) for pose in poses)
        self.register_buffer("dir6_buf", fresh.dir6_buf, persistent=False)
        self.glob_dir, self.erp = fresh.glob_dir, fresh.erp
        self.up_stages, self.head = fresh.up_stages, fresh.head
        self.max_depth = fresh.max_depth_n
        generic_params = fresh.q.numel() + count_params(fresh.dir_mlp) + count_params(fresh.ray_mic)
        if arm == "G":
            self.q, self.dir_mlp, self.ray_mic = fresh.q, fresh.dir_mlp, fresh.ray_mic
        else:
            # Fphys (amendment 2): the model's pose labels turn the other way than the data
            # (train_oaa --yaw-flip note); the spherical read uses the physical yaws, the frozen
            # encoder keeps the labels it was trained with.
            read_poses = [(-yaw, ear) for yaw, ear in poses] if arm == "Fphys" else poses
            self.spherical = SphericalRead("F" if arm == "Fphys" else arm, fresh.C, self.height,
                                           self.width, self.max_depth, read_poses, generic_params)

    def forward(self, tokens, fine_skip, shifted=False):
        if tokens.poses != self.poses:
            raise ValueError("read-out pose order differs from the frozen input pose order")
        if shifted and self.arm not in ("F", "Fphys"):
            raise ValueError("half-cell evaluation is defined for F")
        if self.arm == "G":
            features = ray_read(self, tokens, self.dir6_buf)
        else:
            features, expected, offset = self.spherical(tokens.grid, shifted)
        x = refine(self, features, self.dir6_buf)
        x = x.transpose(1, 2).reshape(-1, self.channels, self.height, self.width)
        x = self.up_stages[0](x) + fine_skip
        for stage in self.up_stages[1:]:
            x = stage(x)
        logits = self.head(x)
        if self.arm == "G":
            return logits.sigmoid()

        coarse = torch.cat((expected, offset), -1).transpose(1, 2).reshape(
            -1, 2, self.height, self.width)
        base, fine_offset = functional.interpolate(
            coarse, size=logits.shape[-2:], mode="bilinear", align_corners=False).split(1, dim=1)
        residual = (self.spherical.half_bin - fine_offset.abs()).clamp_min(0) * logits.float().tanh()
        # Amendment 1: the delay gives RANGE; the stored target is cubemap z-depth
        # (z = range * max|ray component|), a fixed per-pixel factor.
        height, width = logits.shape[-2:]
        zfac = _dir_pe(height, width, logits.device)[:, :3].abs().amax(-1).reshape(1, 1, height, width)
        return ((base + fine_offset + residual) * zfac.float() / self.max_depth).clamp(0, 1)


class DepthModel(nn.Module):
    def __init__(self, frozen, readout, shifted=False):
        super().__init__()
        self.frozen = frozen
        self.readout = readout
        self.shifted = shifted

    def forward(self, spec, view_poses=None):
        tokens = self.frozen.tokens(spec, view_poses)
        return self.readout(tokens, self.frozen.skip(tokens), self.shifted)


def count_params(module):
    return sum(param.numel() for param in module.parameters())


def make_readout(dm, args, arm):
    fresh, _, _, _, poses = ckpt.build(args, dm)
    return Readout(fresh, arm, poses)
