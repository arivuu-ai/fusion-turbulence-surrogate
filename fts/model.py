"""Compact 1-D convolutional operator: geometry functions of z -> heat-flux density q(z).

Constraints built into the architecture (not penalties):
  * q(z) = exp(u(z)) >= 0 and Q = sum_z q(z): the scalar flux is the integral of the
    predicted profile, mirroring Q_avgs = sum_z Q_avgs_vs_z in the simulations.
  * optional exact invariance under the flux-tube parity transform
    z -> -z with (gbdrift0, gds21) -> -(gbdrift0, gds21).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import ODD


def parity(x):
    x = x.flip(-1).clone()
    x[:, ODD] = -x[:, ODD]
    return x


class Block(nn.Module):
    def __init__(self, c, dilation, cond):
        super().__init__()
        self.conv1 = nn.Conv1d(c, c, 5, padding=2 * dilation, dilation=dilation)
        self.conv2 = nn.Conv1d(c, c, 5, padding=2 * dilation, dilation=dilation)
        self.norm1, self.norm2 = nn.GroupNorm(8, c), nn.GroupNorm(8, c)
        self.film = nn.Linear(cond, 2 * c)

    def forward(self, h, e):
        scale, shift = self.film(e).unsqueeze(-1).chunk(2, 1)
        y = self.conv1(F.gelu(self.norm1(h)))
        y = y * (1 + scale) + shift
        y = self.conv2(F.gelu(self.norm2(y)))
        return h + y


class Core(nn.Module):
    def __init__(self, c=96, cond=64, dilations=(1, 2, 4, 8, 1, 2, 4, 8)):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(2, cond), nn.GELU(), nn.Linear(cond, cond), nn.GELU())
        self.lift = nn.Conv1d(7, c, 5, padding=2)
        self.blocks = nn.ModuleList(Block(c, d, cond) for d in dilations)
        self.profile = nn.Sequential(nn.Conv1d(c, c, 1), nn.GELU(), nn.Conv1d(c, 1, 1))
        self.pooled = nn.Sequential(nn.Linear(2 * c + cond, c), nn.GELU(), nn.Linear(c, 2))

    def forward(self, x, grads):
        e = self.embed(grads)
        h = self.lift(x)
        for b in self.blocks:
            h = b(h, e)
        u = self.profile(h).squeeze(1)  # log flux density, (B, 96)
        s = self.pooled(torch.cat([h.mean(-1), h.amax(-1), e], 1))  # (stability logit, scalar ln Q)
        return u, s


class Surrogate(nn.Module):
    """head='profile': ln Q = logsumexp_z u(z).  head='scalar': unconstrained pooled regression."""

    def __init__(self, symmetric=True, head="profile", **kw):
        super().__init__()
        self.core, self.symmetric, self.head = Core(**kw), symmetric, head

    def forward(self, x, grads):
        u, s = self.core(x, grads)
        if self.symmetric:
            u2, s2 = self.core(parity(x), grads)
            u, s = 0.5 * (u + u2.flip(-1)), 0.5 * (s + s2)
        u = u.clamp(max=12.0)
        lnQ = torch.logsumexp(u, -1) if self.head == "profile" else s[:, 1]
        return dict(logit=s[:, 0], lnQ=lnQ, u=u)
