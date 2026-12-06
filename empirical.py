"""
empirical.py -- the exact OU evolution of an empirical (data) measure.

For   p_0 = sum_c pi_c (1/N_c) sum_{i in c} delta_{x_i}   the forward marginal is the
Gaussian mixture  p_t(x) = sum_i w_i N(x; alpha_t x_i, sigma_t^2 Id),  w_i = pi_c / N_c.

Everything the theory needs is available in closed form (no network involved):

  posterior weights  q_i(x) = softmax_i( log w_i - |x - alpha_t x_i|^2 / (2 sigma_t^2) )
  posterior mean     m(x)   = sum_i q_i x_i                         (Tweedie, 1st order)
  posterior cov.     Sigma(x)= sum_i q_i (x_i-m)(x_i-m)^T            (Tweedie, 2nd order)
  score              S_t(x) = (alpha_t m(x) - x) / sigma_t^2
  Hessian            H_t(x) = -Id/sigma_t^2 + alpha_t^2/sigma_t^4 Sigma(x)

and the same restricted to any *group* of classes (class-conditional, pair, remote, ...).
The "log-mass" L_G(x) = logsumexp_{i in G}(...) is the log of the (unnormalised) density of
group G at x; the Gaussian normalisation (2 pi sigma^2)^{-d/2} is common to all groups and
cancels in posteriors gamma_G = softmax_G L_G.

All functions are written with plain differentiable torch ops so that torch.func
(jacfwd / jvp) can differentiate them to any order -- needed for the Newton solve of the
extended fold system, which involves third derivatives of log p_t.
"""
from __future__ import annotations

import math

import torch

from common import DTYPE, alpha, sigma2


class EmpiricalMixture:
    """Gaussian-smoothed empirical measure of a set of classes.

    Parameters
    ----------
    Z, y          : data coordinates (N, d) and integer labels (N,)
    classes       : classes kept in the mixture
    class_weights : dict c -> pi_c (normalised internally).  Default: proportional to the
                    *full* class counts, i.e. the empirical measure of the kept classes.
    n_per_class   : optional random sub-sampling of each class (weights pi_c unchanged).
    """

    def __init__(self, Z, y, classes, class_weights=None, n_per_class=None, seed=0,
                 device=None, dtype=DTYPE):
        device = device or Z.device
        gen = torch.Generator().manual_seed(seed)
        ycpu = y.detach().cpu()
        self.classes = [int(c) for c in classes]
        self.dim = Z.shape[1]
        self.device, self.dtype = device, dtype
        self.X, self.full_counts, self.used_counts = {}, {}, {}
        for c in self.classes:
            idx = (ycpu == c).nonzero(as_tuple=True)[0]
            if idx.numel() == 0:
                raise ValueError(f"class {c} has no points")
            self.full_counts[c] = int(idx.numel())
            if n_per_class is not None and idx.numel() > n_per_class:
                idx = idx[torch.randperm(idx.numel(), generator=gen)[:n_per_class]]
            self.X[c] = Z[idx.to(Z.device)].to(device=device, dtype=dtype)
            self.used_counts[c] = int(idx.numel())
        if class_weights is None:
            tot = sum(self.full_counts.values())
            pi = {c: self.full_counts[c] / tot for c in self.classes}
        else:
            tot = sum(class_weights[c] for c in self.classes)
            pi = {c: class_weights[c] / tot for c in self.classes}
        self.pi = pi
        self._cache: dict = {}

    # ----------------------------------------------------------------- group bookkeeping
    def _group(self, classes):
        """Concatenated points, per-point log-weights and squared norms of a class group."""
        key = tuple(sorted(int(c) for c in classes))
        if key not in self._cache:
            X = torch.cat([self.X[c] for c in key], 0)
            logw = torch.cat([
                torch.full((self.used_counts[c],), math.log(self.pi[c]) - math.log(self.used_counts[c]),
                           dtype=self.dtype, device=self.device) for c in key])
            sqn = (X * X).sum(-1)
            self._cache[key] = (X, logw, sqn)
        return self._cache[key]

    def class_mean(self, c) -> torch.Tensor:
        return self.X[int(c)].mean(0)

    # ----------------------------------------------------------------- core formulas
    def logits(self, x, t, classes):
        """log w_i - |x - alpha x_i|^2/(2 sigma^2) for i in group; x has shape (..., d)."""
        X, logw, sqn = self._group(classes)
        a, s2 = alpha(t), sigma2(t)
        x2 = (x * x).sum(-1, keepdim=True)
        d2 = x2 - 2.0 * a * (x @ X.T) + (a * a) * sqn      # |x - a X_i|^2 without (N,d) temp
        return logw - d2 / (2.0 * s2)

    def logmass_mean(self, x, t, classes):
        """(L_G(x), m_G(x)): group log-mass and posterior mean E[X_0 | X_t=x, G]."""
        X, _, _ = self._group(classes)
        lg = self.logits(x, t, classes)
        L = torch.logsumexp(lg, -1)
        m = torch.softmax(lg, -1) @ X
        return L, m

    def moments(self, x, t, classes):
        """(L_G, m_G, Sigma_G) at a single point x of shape (d,)."""
        X, _, _ = self._group(classes)
        lg = self.logits(x, t, classes)
        q = torch.softmax(lg, -1)
        m = q @ X
        Xc = X - m
        Sigma = (Xc * q[:, None]).T @ Xc
        return torch.logsumexp(lg, -1), m, Sigma

    def score(self, x, t, classes):
        """Score of the group-conditional law p_t(. | G)."""
        _, m = self.logmass_mean(x, t, classes)
        return (alpha(t) * m - x) / sigma2(t)

    def log_posteriors(self, x, t, groups):
        """log gamma_G(x) normalised over the listed groups."""
        L = torch.stack([self.logmass_mean(x, t, g)[0] for g in groups], -1)
        return torch.log_softmax(L, -1)
