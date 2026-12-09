"""H-a (HYPOTHESIS_TREE, after the direction reset): inter-observation attention whose score depends
only on the RELATIVE pose of the two observations (after RICE, Atlas arXiv 2612.12474, sec. 3 / A.1).

The reference InterMicAttn is a plain multi-head attention over the N observations at each token
position; pose enters only as a vector added to the tokens. Here query and key are rotated, pair of
feature dimensions by pair, by an angle that is a function of the observation's own pose
    angle_i[p] = h_p * yaw_i + e_p * pi * [ear_i is the other ear]
with integer harmonics h_p in {0,1,2,3,4} (0 = content-only dimensions) and e_p in {0,1}, so that
    <R(angle_i) q_i, R(angle_j) k_j>  depends on  yaw_i - yaw_j  and on same-ear / other-ear only.
Values are not rotated. Same parameter count as the module it replaces (4 C^2 + biases, same FFN).
`patch(model, poses)` swaps model.inter[*]; state-dict keys differ from the reference on purpose, so a
run trained with it must be loaded through _inp.load().
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RelPoseInterAttn(nn.Module):
    def __init__(self, C, poses, heads=8):
        super().__init__()
        assert C % heads == 0 and (C // heads) % 2 == 0
        self.h = heads; self.n = nn.LayerNorm(C)
        self.q = nn.Linear(C, C); self.k = nn.Linear(C, C); self.v = nn.Linear(C, C); self.o = nn.Linear(C, C)
        self.m = nn.Sequential(nn.LayerNorm(C), nn.Linear(C, 2 * C), nn.GELU(), nn.Linear(2 * C, C))
        self.set_poses(poses)

    def set_poses(self, poses):
        P = (self.q.out_features // self.h) // 2
        p = torch.arange(P)
        harm = (p % 5).float(); earbit = ((p // 5) % 2).float()
        yaw = torch.tensor([float(y) for y, _ in poses]); ear = torch.tensor([1.0 if float(e) < 0 else 0.0 for _, e in poses])
        ang = yaw[:, None] * harm[None] + ear[:, None] * math.pi * earbit[None]        # (N, P)
        self.register_buffer("cos", ang.cos(), persistent=False); self.register_buffer("sin", ang.sin(), persistent=False)

    def _rot(self, x):                       # x (B*, heads, N, d) -> rotated by the observation's own angle
        x1, x2 = x[..., 0::2], x[..., 1::2]
        c, s = self.cos.to(x.dtype), self.sin.to(x.dtype)
        return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], -1).flatten(-2)

    def forward(self, Fm, obs_valid=None):   # (B, N, M, C)
        B, N, M, C = Fm.shape; assert N == self.cos.shape[0], f"{N} observations vs {self.cos.shape[0]} poses"
        x = self.n(Fm.permute(0, 2, 1, 3).reshape(B * M, N, C))
        sp = lambda t: t.view(B * M, N, self.h, C // self.h).transpose(1, 2)
        q, k, v = self._rot(sp(self.q(x))), self._rot(sp(self.k(x))), sp(self.v(x))
        mask = None
        if obs_valid is not None and not bool(obs_valid.all()):
            mask = obs_valid.unsqueeze(1).expand(B, M, N).reshape(B * M, 1, 1, N)      # True = may attend
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        o = self.o(o.transpose(1, 2).reshape(B * M, N, C))
        Fm = Fm + o.reshape(B, M, N, C).permute(0, 2, 1, 3)
        return Fm + self.m(Fm)


def patch(model, poses):
    C = model.C
    dev = next(model.parameters()).device
    model.inter = nn.ModuleList([RelPoseInterAttn(C, poses).to(dev) for _ in model.inter])
    return model
