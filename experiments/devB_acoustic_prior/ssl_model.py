"""Self-supervised wrapper around the reference OAA encoder path (DESIGN.md §2).

Encoder path reused verbatim from `model.oaa.OAAv2Depth`: `_encode` (ViewEncoder + TF PE + pose embedding) and the
alternating `intra` / `inter` attention rounds, with `obs_valid` masking the hidden observations out of the
inter-observation keys. Everything in the decoder is untouched (and unused here).

Heads (discarded after pretraining):
  T1  masked-heading modelling: queries = learnable TF query + the model's own `tf_pe` + pose embedding of the HIDDEN
      observation; 2 cross-attention layers into the visible tokens; linear head -> 4x4 values per token
      = the hidden observation's log1p spectrogram on a 64x128 grid.
  T2  masked-patch modelling: linear head on the fused tokens of VISIBLE observations -> 4x4 values per token;
      loss only at tokens whose 16x16 input patch was zeroed.
  T3  arrival structure of the hidden observations from the pooled T1 query output: onset range (1), 18-bin log
      range-energy profile (18), and per heading (the two ears' pooled vectors concatenated) the 8-band ILD.

Controls are implemented as switches so the same code produces the arms: `pose_query=False` removes pose
conditioning from the T1 queries (plain multichannel MAE, arm B0 together with w_t1 = w_t3 = 0);
`pose_shuffle` permutes the pose list per sample (control 2); `time_scramble` shuffles STFT frames (control 3).
"""
import math
import torch, torch.nn as nn, torch.nn.functional as F

ENCODER_PREFIXES = ("enc.", "enc_extra.", "tf_pe", "pose_emb.", "intra.", "inter.")


def encoder_state_dict(model):
    """The pretrained part of an OAAv2Depth state_dict (what stage 2 initialises from)."""
    return {k: v for k, v in model.state_dict().items() if k.startswith(ENCODER_PREFIXES)}


class _MLP(nn.Sequential):
    def __init__(self, i, h, o):
        super().__init__(nn.LayerNorm(i), nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))


class SSLHeads(nn.Module):
    def __init__(self, C, M, layers=2, heads=8, patch_vals=16, nbin=18, nband=8):
        super().__init__()
        self.q_tf = nn.Parameter(torch.randn(1, M, C) * 0.02)
        self.xattn = nn.ModuleList([nn.TransformerDecoderLayer(C, heads, 2 * C, dropout=0.0, batch_first=True, norm_first=True)
                                    for _ in range(layers)])
        self.t1 = nn.Sequential(nn.LayerNorm(C), nn.Linear(C, patch_vals))
        self.t2 = nn.Sequential(nn.LayerNorm(C), nn.Linear(C, patch_vals))
        self.onset = _MLP(C, C, 1)
        self.profile = _MLP(C, C, nbin)
        self.ild = _MLP(2 * C, C, nband)


class SSLModel(nn.Module):
    def __init__(self, base, pose_query=True):
        super().__init__()
        self.base = base
        self.heads = SSLHeads(base.C, base.M)
        self.pose_query = pose_query

    # ---- encoder path (identical to OAAv2Depth.forward up to the fused tokens) --------------------
    def encode(self, spec, view_pose, obs_valid):
        F4, poses, pose_feat, _fine = self.base._encode(spec, view_pose)           # (B, N, M, C)
        B, N, M, C = F4.shape
        cond = self.base.pose_emb(pose_feat).unsqueeze(0).expand(B, -1, -1).reshape(B * N, C)
        for intra, inter in zip(self.base.intra, self.base.inter):
            F4 = intra(F4.reshape(B * N, M, C), cond).reshape(B, N, M, C)
            F4 = inter(F4, obs_valid)
        return F4, pose_feat

    def forward(self, spec_in, view_pose, obs_valid, hidden_idx):
        """spec_in (B, N, H, W) with hidden observations zeroed and T2 patches zeroed; obs_valid (B, N) bool;
        hidden_idx (B, K) long = indices of the hidden observations (same K for the whole batch).
        -> dict: t1 (B, K, 64, 128), t2 (B, N, M, 16), onset (B, K), profile (B, K, 18), ild (B, K//2, 8)."""
        F4, pose_feat = self.encode(spec_in, view_pose, obs_valid)
        B, N, M, C = F4.shape; K = hidden_idx.shape[1]
        mem = F4.reshape(B, N * M, C)
        kpm = (~obs_valid).unsqueeze(-1).expand(B, N, M).reshape(B, N * M)         # True = ignore
        pe = self.base.pose_emb(pose_feat)                                           # (N, C)
        q = self.heads.q_tf + self.base.tf_pe.reshape(1, M, C)                       # (1, M, C)
        q = q.expand(B * K, -1, -1)
        if self.pose_query:
            q = q + pe[hidden_idx.reshape(-1)].unsqueeze(1)                          # (B*K, M, C)
        mem_k = mem.repeat_interleave(K, 0); kpm_k = kpm.repeat_interleave(K, 0)
        x = q
        for layer in self.heads.xattn:
            x = layer(x, mem_k, memory_key_padding_mask=kpm_k)
        t1 = self.heads.t1(x)                                                        # (B*K, M, 16)
        lh, lw = self.base.lh, self.base.lw
        t1 = t1.reshape(B, K, lh, lw, 4, 4).permute(0, 1, 2, 4, 3, 5).reshape(B, K, lh * 4, lw * 4)
        pooled = x.mean(1).reshape(B, K, C)
        onset = self.heads.onset(pooled).squeeze(-1)
        profile = self.heads.profile(pooled)
        ild = self.heads.ild(pooled.reshape(B, K // 2, 2 * C)) if K % 2 == 0 else None
        t2 = self.heads.t2(F4)                                                       # (B, N, M, 16)
        return {"t1": t1, "t2": t2, "onset": onset, "profile": profile, "ild": ild}


def token_grid_target(spec, lh=16, lw=32):
    """log1p spectrogram (B, N, 256, 512) -> (B, N, 64, 128) by 4x4 average pooling (the T1/T2 regression target)."""
    B, N, H, W = spec.shape
    return F.avg_pool2d(torch.log1p(spec).reshape(B * N, 1, H, W), 4).reshape(B, N, H // 4, W // 4)


def grid_to_tokens(grid, lh=16, lw=32):
    """(B, N, 64, 128) -> (B, N, M, 16): the 4x4 block of each token."""
    B, N, Hg, Wg = grid.shape
    return grid.reshape(B, N, lh, 4, lw, 4).permute(0, 1, 2, 4, 3, 5).reshape(B, N, lh * lw, 16)


def make_masks(B, N, nheads, k_hidden, t2_ratio, lh, lw, gen, device):
    """Hidden headings (both ears) per sample + T2 token mask for the visible observations.
    -> hidden_idx (B, 2*k_hidden) long, obs_valid (B, N) bool, t2_mask (B, N, M) bool (True = patch zeroed)."""
    hidden = []
    for _ in range(B):
        hs = torch.randperm(nheads, generator=gen)[:k_hidden]
        hidden.append(torch.cat([2 * hs, 2 * hs + 1]).sort().values)
    hidden_idx = torch.stack(hidden).to(device)
    obs_valid = torch.ones(B, N, dtype=torch.bool, device=device)
    obs_valid.scatter_(1, hidden_idx, False)
    t2 = (torch.rand(B, N, lh * lw, generator=gen) < t2_ratio).to(device) & obs_valid.unsqueeze(-1)
    return hidden_idx, obs_valid, t2


def apply_input_masks(spec, obs_valid, t2_mask, lh=16, lw=32):
    """Zero hidden observations and the T2 patches (16x16 input pixels per token) -> model input."""
    B, N, H, W = spec.shape
    x = spec * obs_valid[:, :, None, None].to(spec.dtype)
    ph, pw = H // lh, W // lw
    keep = (~t2_mask).reshape(B, N, lh, 1, lw, 1).expand(B, N, lh, ph, lw, pw).reshape(B, N, H, W)
    return x * keep.to(spec.dtype)
