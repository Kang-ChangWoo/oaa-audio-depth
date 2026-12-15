"""Depth-to-echo renderer and parameter-matched generic corrector."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from model.oaa import _dir_pe, _sh4_basis, _yaw_rot_inv
from .echo_features import BIN_METRES, BINS, RANGE_LIMIT

GRID = (64, 128)
DELTA_GRID = (8, 16)
HEADINGS = (0, 270, 180, 90)
ARMS = ("S", "S-dirshuf", "C-gen")
SEED = 0
WIDTH, DILATIONS = 48, (1, 2, 4, 8, 16)
GENERIC_HIDDEN = 25


def resize_depth(depth):
    return F.interpolate(depth, size=GRID, mode="bilinear", align_corners=False)


def corrected_depth(d0, delta):
    # Separable, cell-centred bilinear interpolation with a deterministic CUDA backward.
    # Azimuth wraps at the seam, elevation clamps at the poles.
    up = delta
    for axis, wrap in ((-2, False), (-1, True)):
        cells, size = delta.size(axis), d0.size(axis)
        coord = (torch.arange(size, device=delta.device) + 0.5) * (cells / size) - 0.5
        low = coord.floor().long()
        fraction = coord - low
        if wrap:
            left, right = low.remainder(cells), (low + 1).remainder(cells)
        else:
            left, right = low.clamp(0, cells - 1), (low + 1).clamp(0, cells - 1)
            fraction = fraction.unsqueeze(-1)
        up = torch.lerp(up.index_select(axis, left), up.index_select(axis, right), fraction)
    return d0 * up.exp()


class EchoForward(nn.Module):
    def __init__(self, max_depth, shuffle=False):
        super().__init__()
        rays = _dir_pe(*GRID, "cpu")[:, :3]
        # z is range projected onto the normal of the dominant cubemap face.
        self.register_buffer("z_factor", rays.abs().amax(-1).view(1, 1, *GRID), persistent=False)
        latitude_cos = (1 - rays[:, 1].square()).sqrt()
        self.register_buffer("area", latitude_cos / latitude_cos.sum(), persistent=False)
        self.register_buffer("az_step", (latitude_cos * (2 * math.pi / GRID[1])).view(1, 1, *GRID),
                             persistent=False)
        self.register_buffer("elevation", rays[:, 1].asin().view(1, 1, *GRID), persistent=False)
        if shuffle:
            permutation = torch.randperm(len(rays), generator=torch.Generator().manual_seed(SEED))
            rays = rays[permutation]
        # SH Cartesian axes are front/right/up. The m=+1 coefficient is -front,
        # and the m=-1 coefficient is -right (positive on the left).
        basis = [_sh4_basis(_yaw_rot_inv(rays, math.radians(yaw))[..., [2, 0, 1]])[:, :16]
                 for yaw in HEADINGS]
        self.register_buffer("basis", torch.stack(basis, dim=1), persistent=False)
        self.register_buffer("train_mean", torch.zeros(1, 32, BINS))
        self.max_depth = max_depth
        self.ear_coeffs = nn.Parameter(torch.zeros(2, 4, 16))
        self.reflectance = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 16),
                                         nn.SiLU(), nn.Linear(16, 4))
        # Causal in delay: a late reflection at bin t may depend on all earlier arrivals.
        self.window = nn.Conv1d(32, WIDTH, 5, padding=2)
        self.late = nn.ModuleList(nn.Conv1d(WIDTH, WIDTH, 5, dilation=step) for step in DILATIONS)
        self.out = nn.Conv1d(WIDTH, 64, 1)
        nn.init.zeros_(self.out.bias)

    def ranges(self, z):
        return z * self.max_depth / self.z_factor

    def ear_power(self):
        # Bound the directional terms by the constant term to keep SH power positive.
        # The SH addition theorem gives this norm for degrees 1 through 3 on a unit ray.
        dc, directional = self.ear_coeffs[..., 0], self.ear_coeffs[..., 1:]
        norm_bound = math.sqrt(15 / (4 * math.pi)) * directional.norm(dim=-1, keepdim=True)
        coeffs = directional / (1 + norm_bound)
        pattern = torch.einsum("rhk,ebk->rheb", self.basis[..., 1:], coeffs)
        gain = (dc / math.sqrt(4 * math.pi)).exp()
        return ((1 + pattern) * gain).reshape(-1, 32)

    def ray_energy(self, ranges):
        log_r = ranges.clamp_min(0.10).log()
        north = torch.cat((log_r[..., :1, :], log_r[..., :-1, :]), dim=-2)
        south = torch.cat((log_r[..., 1:, :], log_r[..., -1:, :]), dim=-2)
        left, right = log_r.roll(1, -1), log_r.roll(-1, -1)
        lat_grad = (south - north) / (2 * math.pi / GRID[0])
        az_grad = (right - left) / (2 * self.az_step)
        incidence = (1 + lat_grad.square() + az_grad.square()).rsqrt()
        roughness = (north + south + left + right - 4 * log_r).abs()
        features = torch.cat((log_r, self.elevation.expand_as(log_r), incidence, roughness), dim=1)
        features = features.flatten(2).transpose(1, 2).contiguous()
        reflectance = F.softplus(self.reflectance(features))
        # A ray's surface patch grows as r^2 and two-way spreading falls as r^-4.
        spreading = (-2 * log_r).exp().flatten(1)
        return reflectance * (self.area * spreading).unsqueeze(-1)

    @staticmethod
    def splat(ranges, energy, ear):
        """Deposit each ray linearly in its two adjoining bins, then mix its ear/band power."""
        delay = ranges.flatten(1) / BIN_METRES
        inside = (ranges.flatten(1) > 0) & (ranges.flatten(1) <= RANGE_LIMIT)
        delay = delay.clamp(0, BINS - 1)
        low = delay.long().clamp_max(BINS - 2)
        frac = delay - low
        idx = torch.stack((low, low + 1), dim=-1)
        weights = torch.stack((1 - frac, frac), dim=-1) * inside.unsqueeze(-1)
        # Unique indices within each ray make this deterministic, with no atomic accumulation.
        dtype = torch.bfloat16 if energy.is_cuda else torch.float32
        membership = torch.zeros((*delay.shape, BINS), dtype=dtype, device=delay.device)
        membership.scatter_(-1, idx, weights.to(dtype))
        strength = energy.repeat(1, 1, 8) * ear
        return (membership.transpose(1, 2) @ strength.to(dtype)).float().transpose(1, 2)

    def forward(self, depth, ear=None):
        ranges = self.ranges(depth)
        hist = self.splat(ranges, self.ray_energy(ranges), self.ear_power() if ear is None else ear)
        hidden = F.silu(self.window(((hist + 1e-5).log() + 8) / 4))
        for step, layer in zip(DILATIONS, self.late, strict=True):
            hidden = hidden + F.silu(layer(F.pad(hidden, (4 * step, 0))))
        offset, log_scale = self.out(hidden).chunk(2, dim=1)
        return self.train_mean + offset, 0.1 + F.softplus(log_scale)


class GenericCorrector(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("train_mean", torch.zeros(1, 32, BINS))
        self.net = nn.Sequential(nn.Linear(128 + 32 * BINS, GENERIC_HIDDEN), nn.SiLU(),
                                 nn.Linear(GENERIC_HIDDEN, 128))

    def forward(self, d0, echo):
        depth = F.adaptive_avg_pool2d(d0.clamp_min(1e-4).log(), DELTA_GRID).flatten(1)
        audio = (echo - self.train_mean).flatten(1)
        return self.net(torch.cat((depth, audio), dim=1)).reshape(-1, 1, *DELTA_GRID)


def misfit(output, echo):
    mean, variance = output
    return (0.5 * ((mean - echo).square() / variance + variance.log())).mean((1, 2))


def make_model(arm, max_depth):
    if arm == "C-gen":
        return GenericCorrector()
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm}")
    return EchoForward(max_depth, shuffle=arm == "S-dirshuf")


def parameter_count(model):
    return sum(parameter.numel() for parameter in model.parameters())
