"""
model.py -- a *set-conditioned* denoiser / score network in PCA coordinates.

Why set-conditioned
-------------------
The tests need the score of several laws built from the same data:
    p_t(.|c)            single class      (W, Fisher direction for the learned backend)
    p_t(.|{a,b})        active pair       (Tests 1-3, S^A of Test 4)
    p_t(.|R)            remote group      (S^R of Test 4)
    p_t(.|A u R)        full law          (S of Test 4)
One network conditioned on the *vector of class weights* pi_{c|G} (zeros outside the set
G) learns all of them at once: during training a random set G is drawn, then a class in G,
then an image of that class, so the regression target is E[X_0 | X_t, X_0 ~ p_0(.|G)].

Parametrisation
---------------
EDM-style preconditioning written for the OU process.  With x' = x/alpha_t = x_0 + s n,
s = sigma_t/alpha_t, the denoiser is
        D(x, t, G) = c_skip(s) x' + c_out(s) F_theta(c_in(s) x', c_noise(s), w_G),
and the score is  S = (alpha_t D - x) / sigma_t^2  (Tweedie).  SiLU activations make the
score C^infinity, so third derivatives (needed by the extended Newton solve) exist.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import alpha, sigma2


class LayerNorm(nn.Module):
    """LayerNorm written with elementary ops: (h - mean) / sqrt(var + eps) * weight + bias.

    Same forward values as nn.LayerNorm (to ~1e-15) and the same parameter names (weight, bias),
    so checkpoints are interchangeable.  Why not nn.LayerNorm: in torch 2.9 the fused layer_norm
    kernel has correct FIRST-order forward-mode derivatives but WRONG second-order ones
    (forward-over-forward, and reverse-over-forward, ~30% error against finite differences).
    The analysis needs second and third derivatives of the score (extended Newton system,
    normal-form coefficient beta, Hessians of the class-conditional outputs), which composite
    elementary ops give exactly.  Checked in selftest.py."""

    def __init__(self, width: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(width))
        self.bias = nn.Parameter(torch.zeros(width))

    def forward(self, h):
        mu = h.mean(-1, keepdim=True)
        var = ((h - mu) ** 2).mean(-1, keepdim=True)
        return (h - mu) / torch.sqrt(var + self.eps) * self.weight + self.bias


class ResBlock(nn.Module):
    def __init__(self, width: int, emb_dim: int, mult: int = 2):
        super().__init__()
        self.norm = LayerNorm(width)
        self.fc1 = nn.Linear(width, mult * width)
        self.emb = nn.Linear(emb_dim, mult * width)
        self.fc2 = nn.Linear(mult * width, width)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, h, e):
        z = self.fc1(F.silu(self.norm(h))) + self.emb(e)
        return h + self.fc2(F.silu(z))


class SetConditionedDenoiser(nn.Module):
    def __init__(self, dim: int, n_classes: int, width: int = 512, depth: int = 6,
                 emb_dim: int = 256, n_freq: int = 64, sigma_data: float = 1.0):
        super().__init__()
        self.cfg = dict(dim=dim, n_classes=n_classes, width=width, depth=depth,
                        emb_dim=emb_dim, n_freq=n_freq, sigma_data=sigma_data)
        self.dim, self.n_classes, self.sigma_data = dim, n_classes, float(sigma_data)
        self.register_buffer("freqs", torch.randn(n_freq) * 4.0)   # random Fourier features
        self.time_mlp = nn.Sequential(nn.Linear(2 * n_freq, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        self.set_mlp = nn.Sequential(nn.Linear(n_classes, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        self.inp = nn.Linear(dim, width)
        self.blocks = nn.ModuleList([ResBlock(width, emb_dim) for _ in range(depth)])
        self.out_norm = LayerNorm(width)
        self.out = nn.Linear(width, dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    # ------------------------------------------------------------------ preconditioning
    def precond(self, t):
        """t: (B,) -> c_skip, c_out, c_in, c_noise (each (B,)), alpha (B,), sigma^2 (B,)."""
        a, s2 = alpha(t), sigma2(t)
        s = torch.sqrt(s2) / a
        sd = self.sigma_data
        den = s * s + sd * sd
        return sd * sd / den, s * sd / torch.sqrt(den), 1.0 / torch.sqrt(den), 0.25 * torch.log(s), a, s2

    @staticmethod
    def _broadcast(x, t, w):
        B = x.shape[0]
        if t.dim() == 0:
            t = t.expand(B)
        if w.dim() == 1:
            w = w.expand(B, -1)
        return t, w

    def denoise(self, x, t, w):
        """x (B,d), t 0-dim or (B,), w class weights (K,) or (B,K) -> E[X_0 | X_t = x, G]."""
        t, w = self._broadcast(x, t, w)
        c_skip, c_out, c_in, c_noise, a, _ = self.precond(t)
        xs = x / a[:, None]
        ang = c_noise[:, None] * self.freqs[None, :]
        e = self.time_mlp(torch.cat([torch.sin(ang), torch.cos(ang)], -1)) + self.set_mlp(w)
        e = F.silu(e)
        h = self.inp(c_in[:, None] * xs)
        for blk in self.blocks:
            h = blk(h, e)
        Fx = self.out(F.silu(self.out_norm(h)))
        return c_skip[:, None] * xs + c_out[:, None] * Fx

    def score(self, x, t, w):
        tb, _ = self._broadcast(x, t, w)
        a, s2 = alpha(tb)[:, None], sigma2(tb)[:, None]
        return (a * self.denoise(x, t, w) - x) / s2


def load_model(path: str, device, dtype=torch.float64):
    """Load the EMA weights saved by train_score.py, cast to `dtype`, freeze."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = SetConditionedDenoiser(**ck["model_cfg"])
    model.load_state_dict(ck["state_dict"])
    model = model.to(device=device, dtype=dtype).eval()
    model.requires_grad_(False)
    return model, ck
