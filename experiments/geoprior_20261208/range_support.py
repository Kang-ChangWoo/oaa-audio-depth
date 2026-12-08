"""Direction-wise range support: the interface between the geometry prior and the acoustic side.

support(depth) = per coarse direction (cell x cell pixels of the ERP map -> one cell of the
lh x lw latent grid), the histogram of depths over K log-spaced range bins. It keeps WHICH
ranges occur in a direction and drops WHERE inside the cell they occur, so a decoder trained
on it must supply the spatial arrangement from a geometry prior (no identity map possible:
K * lh * lw numbers versus H * W pixels).
"""
import math
import torch
import torch.nn.functional as F


def centers(K, lo=0.02, device=None, spacing="log"):
    """K bin centres in depth/max_depth units. "log": 0.2 m .. 10 m, equal relative width.
    "tof": uniform in range = uniform in echo delay, 0.4 m .. 10 m; at K = 16 one bin is 0.64 m,
    about one STFT hop of round-trip path (160 samples at 48 kHz = 0.57 m)."""
    if spacing == "tof":
        return torch.linspace(0.04, 1.0, K, device=device)
    return torch.logspace(math.log10(lo), 0.0, K, device=device)


def depth_to_support(d, m, K, cell=16, lo=0.02, spacing="log", kind="hist"):
    """d, m: (B,1,H,W) depth/max_depth and valid mask -> q (B,K,H/cell,W/cell), sums to 1 over K.
    A cell with no valid pixel gets the uniform distribution (no evidence).
    kind "hist": histogram of all depths in the direction cell.
    kind "onset": one-hot at the NEAREST depth in the cell = the first-arrival range of that
    direction, the quantity an echo onset measures (energy does not follow the depth histogram:
    evidence_profile_check.py). After angular blur it is the distribution of first-arrival ranges."""
    c = centers(K, lo, d.device, spacing)
    c = c.log() if spacing == "log" else c
    if kind == "onset":
        near = -F.max_pool2d(-torch.where(m > 0, d, torch.full_like(d, 2.0)), cell)     # min valid depth per cell
        ok = (near < 1.5).to(d.dtype)
        x = near.clamp(1e-4, 1.0).squeeze(1)
        idx = torch.bucketize(x.log() if spacing == "log" else x, (c[1:] + c[:-1]) / 2)
        oh = F.one_hot(idx, K).permute(0, 3, 1, 2).to(d.dtype)
        return torch.where(ok > 0, oh, torch.full_like(oh, 1.0 / K))
    x = d.clamp_min(1e-4).squeeze(1)
    idx = torch.bucketize(x.log() if spacing == "log" else x, (c[1:] + c[:-1]) / 2)     # nearest centre
    oh = F.one_hot(idx, K).permute(0, 3, 1, 2).to(d.dtype) * m
    s = F.avg_pool2d(oh, cell)
    tot = s.sum(1, keepdim=True)
    return torch.where(tot > 0, s / tot.clamp_min(1e-8), torch.full_like(s, 1.0 / K))


def angular_blur(q, sig_az, sig_el):
    """Gaussian low-pass of q (B,K,h,w) over direction: circular in azimuth, clamped in elevation.
    sig_* are (B,) tensors in cells (11.25 deg at 16x32). Models the array's angular resolution:
    magnitude spectra of 4 headings x 2 ears identify direction at about hemisphere scale only."""
    B, K, h, w = q.shape; dev = q.device
    a = torch.arange(w, device=dev, dtype=q.dtype)
    dw = (a.view(w, 1) - a.view(1, w)).abs(); dw = torch.minimum(dw, w - dw)
    kw = torch.exp(-0.5 * (dw.unsqueeze(0) / sig_az.clamp_min(1e-3).view(B, 1, 1)) ** 2)
    e = torch.arange(h, device=dev, dtype=q.dtype)
    kh = torch.exp(-0.5 * ((e.view(h, 1) - e.view(1, h)).unsqueeze(0) / sig_el.clamp_min(1e-3).view(B, 1, 1)) ** 2)
    q = torch.einsum("bkhw,bwv->bkhv", q, kw / kw.sum(1, keepdim=True))
    return torch.einsum("bkhw,bhg->bkgw", q, kh / kh.sum(1, keepdim=True))


def corrupt_support(q, gen=None, p_drop=0.5, max_blur=2.0, max_leak=0.5, max_ang=0.0, max_gain=0.5, p_far=0.5):
    """Make the support an UNCERTAIN observation, the way an echo delivers it (per sample):
      - cell dropout: a U[0,p_drop] fraction of directions carries no evidence (uniform);
      - range blur: Gaussian over the bin axis, sigma U[0,max_blur] bins (finite delay resolution);
      - leak: mix U[0,max_leak] of the sample's direction-averaged support into every direction
        (range energy that the array cannot attribute to a direction; false modes from multipath);
      - angular blur: Gaussian over direction, sigma U[0,max_ang] cells in azimuth and elevation;
      - per-bin gain exp(U[-max_gain,max_gain]) and, with prob p_far, a copy of the support shifted
        to a longer range (after Nishimura 2020 / Jungerman 2022 measurement models and
        image-source multipath; see RELATED_WORK.md).
    """
    B, K, h, w = q.shape; dev = q.device
    r = lambda *s: torch.rand(*s, device=dev, generator=gen)
    sig = (r(B) * max_blur).clamp_min(1e-3).view(B, 1, 1)
    k = torch.arange(K, device=dev, dtype=q.dtype)
    ker = torch.exp(-0.5 * ((k.view(1, K, 1) - k.view(1, 1, K)) / sig) ** 2)            # (B,K,K)
    ker = ker / ker.sum(1, keepdim=True)
    q = torch.einsum("bjk,bkhw->bjhw", ker, q)
    if max_ang > 0:
        q = angular_blur(q, r(B) * max_ang, r(B) * max_ang)
    # direction-averaged range profile, weighted by solid angle (cos latitude of the ERP row)
    lat = (torch.arange(h, device=dev, dtype=q.dtype) + 0.5) / h * math.pi - math.pi / 2
    wsa = lat.cos().view(1, 1, h, 1); prof = (q * wsa).sum((2, 3), keepdim=True) / (wsa.sum() * w)
    leak = (r(B) * max_leak).view(B, 1, 1, 1)
    q = (1 - leak) * q + leak * prof
    if max_gain > 0:      # per-bin gain: echo energy per range depends on reflectance and falloff, not pixel count
        q = q * torch.exp((r(B, K, 1, 1) * 2 - 1) * max_gain)
    if p_far > 0:         # spurious later mode: a higher-order echo puts support at a longer range
        sh = torch.randint(1, max(2, K // 3), (1,), device=dev, generator=gen).item()
        far = torch.cat([torch.zeros_like(q[:, :sh]), q[:, :-sh]], 1)
        q = q + (r(B, 1, 1, 1) < p_far) * r(B, 1, 1, 1) * 0.5 * far
    drop = r(B, 1, h, w) < (r(B) * p_drop).view(B, 1, 1, 1)
    q = torch.where(drop, torch.full_like(q, 1.0 / K), q)
    return q / q.sum(1, keepdim=True).clamp_min(1e-8)
