"""
fields.py -- a uniform interface "score field  (x, t) -> S_t(x)" used by every test.

A Field exposes `score(x, t)` with x of shape (d,) or (B, d) and t a 0-dim tensor.  It must
be built from differentiable torch ops only (no .item(), no in-place ops), so that
torch.func.jacfwd / jvp can differentiate it in x and t to any order.

Implemented fields
------------------
EmpiricalField        exact score of a mixture of class groups of the empirical measure,
                      with optional log-weight offsets per group (offset log(eps) on the
                      remote group = "remote mass multiplied by eps").
LearnedField          score of the set-conditioned network for a set of classes.
PerturbedField        S + eps * dS(x, t)             (Test 2: score perturbations)
LinearHomotopyField   S_A + eps (S_F - S_A)          (Test 4: dS^R switched on linearly)
WeightHomotopyField   S_A + sig(log eps + log r)(S_R - S_A)   (Test 4: remote weight eps*pi_R)

`symmetric` tells whether the Jacobian of the field is a true Hessian (empirical: yes;
learned network: not necessarily -> left/right null vectors differ, Prop. "learned").
"""
from __future__ import annotations

import math

import torch

from common import alpha, sigma2


class Field:
    symmetric: bool = True
    dim: int

    def score(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:  # pragma: no cover
        raise NotImplementedError


# --------------------------------------------------------------------------- empirical
class EmpiricalField(Field):
    """Score of  sum_G exp(offset_G) * pi_G p_t(.|G)  for disjoint class groups G."""

    symmetric = True

    def __init__(self, mix, groups, log_offsets=None):
        groups = [tuple(int(c) for c in g) for g in groups]
        offs = list(log_offsets) if log_offsets is not None else [0.0] * len(groups)
        keep = [(g, o) for g, o in zip(groups, offs) if o != -math.inf]
        self.mix = mix
        self.groups = [g for g, _ in keep]
        self.offsets = [float(o) for _, o in keep]
        self.dim = mix.dim

    def score(self, x, t):
        if len(self.groups) == 1:
            return self.mix.score(x, t, self.groups[0])
        Ls, ms = [], []
        for g, o in zip(self.groups, self.offsets):
            L, m = self.mix.logmass_mean(x, t, g)
            Ls.append(L + o)
            ms.append(m)
        gam = torch.softmax(torch.stack(Ls, -1), -1)
        m = sum(gam[..., k:k + 1] * ms[k] for k in range(len(ms)))
        return (alpha(t) * m - x) / sigma2(t)

    def log_posteriors(self, x, t):
        Ls = [self.mix.logmass_mean(x, t, g)[0] + o for g, o in zip(self.groups, self.offsets)]
        return torch.log_softmax(torch.stack(Ls, -1), -1)


# --------------------------------------------------------------------------- learned
class LearnedField(Field):
    """Score of the set-conditioned network for the class set `classes`.

    The conditioning vector is the vector of class weights pi_{c|G} (zeros outside G),
    exactly as used during training (weights proportional to class counts by default)."""

    symmetric = False

    def __init__(self, model, classes, n_classes, class_counts=None):
        p = next(model.parameters())
        w = torch.zeros(n_classes, dtype=p.dtype, device=p.device)
        for c in classes:
            w[int(c)] = 1.0 if class_counts is None else float(class_counts[int(c)])
        self.w = w / w.sum()
        self.model = model
        self.classes = [int(c) for c in classes]
        self.dim = model.dim

    def score(self, x, t):
        if x.dim() == 1:
            return self.model.score(x[None], t, self.w)[0]
        return self.model.score(x, t, self.w)


# --------------------------------------------------------------------------- perturbations
class PerturbedField(Field):
    """S_t(x) + eps * delta(x, t)."""

    def __init__(self, base: Field, delta, eps: float):
        self.base, self.delta, self.eps = base, delta, float(eps)
        self.symmetric = base.symmetric
        self.dim = base.dim

    def score(self, x, t):
        return self.base.score(x, t) + self.eps * self.delta(x, t)


class ConstantGuidanceField(Field):
    """S_t(x) + eps * v: constant guidance along a fixed direction v (a gradient field: v = grad<v,x>),
    the same at every t (delta_t.py)."""

    def __init__(self, base: Field, v: torch.Tensor, eps: float):
        self.base, self.v, self.eps = base, v, float(eps)
        self.symmetric = base.symmetric
        self.dim = base.dim

    def score(self, x, t):
        return self.base.score(x, t) + self.eps * self.v


class LinearHomotopyField(Field):
    """S_A + eps (S_F - S_A).  At eps=1 this is the full score S_F = S_A + dS^R."""

    def __init__(self, fA: Field, fF: Field, eps: float):
        self.fA, self.fF, self.eps = fA, fF, float(eps)
        self.symmetric = fA.symmetric and fF.symmetric
        self.dim = fA.dim

    def score(self, x, t):
        SA = self.fA.score(x, t)
        return SA + self.eps * (self.fF.score(x, t) - SA)


class RemoteHomotopyField(Field):
    """S_A + eps * sigmoid(l(x)) (S_R - S_A),   l = log(pi_R p^R_t) - log(pi_A p^A_t).

    Mathematically identical to LinearHomotopyField(fA, fF, eps) (Lemma remote:
    S - S^A = gamma_R (S^R - S^A)), but computes dS^R without the cancellation S_F - S_A,
    which is pure roundoff once gamma_R(x) < ~1e-12 (well-separated remote clusters).
    Exact for the empirical backend, where l is available in closed form."""

    def __init__(self, fA: Field, fR: Field, logr_fn, eps: float):
        self.fA, self.fR, self.logr_fn, self.eps = fA, fR, logr_fn, float(eps)
        self.symmetric = fA.symmetric and fR.symmetric
        self.dim = fA.dim

    def score(self, x, t):
        SA, SR = self.fA.score(x, t), self.fR.score(x, t)
        g = torch.sigmoid(self.logr_fn(x, t))
        g = g[..., None] if g.dim() > 0 else g
        return SA + self.eps * g * (SR - SA)


class WeightHomotopyField(Field):
    """Score of  pi_A p^A + eps pi_R p^R :
            S_A + sigmoid(log eps + log r(x)) (S_R - S_A),   r = pi_R p^R_t / (pi_A p^A_t).
    For the empirical backend use EmpiricalField with offsets instead (exact);
    this class serves the learned backend, where log r is estimated by `logr_fn`."""

    symmetric = False

    def __init__(self, fA: Field, fR: Field, logr_fn, eps: float):
        self.fA, self.fR, self.logr_fn, self.leps = fA, fR, logr_fn, math.log(eps)
        self.dim = fA.dim

    def score(self, x, t):
        SA, SR = self.fA.score(x, t), self.fR.score(x, t)
        g = torch.sigmoid(self.leps + self.logr_fn(x, t))
        return SA + g[..., None] * (SR - SA) if g.dim() > 0 else SA + g * (SR - SA)


# --------------------------------------------------------------------------- helpers
def mixture_weight(S, S1, S0):
    """Least-squares gamma with  S ~ gamma S1 + (1-gamma) S0.

    For exact scores of a two-group mixture  S = gamma_1 S_1 + gamma_0 S_0  identically, so
    this *recovers the posterior* gamma_1(x) from three scores, without a classifier.
    For learned scores it is an estimate; the residual measures model consistency."""
    g = S1 - S0
    return ((S - S0) * g).sum(-1) / (g * g).sum(-1)


def learned_logr_fn(fA: Field, fR: Field, fF: Field, clip: float = 1e-15):
    """log r(x) = log gamma_R - log gamma_A, gamma_R estimated from the three learned scores."""
    def logr(x, t):
        gR = mixture_weight(fF.score(x, t), fR.score(x, t), fA.score(x, t)).clamp(clip, 1 - clip)
        return torch.log(gR) - torch.log1p(-gR)
    return logr


def empirical_logr_fn(mix, A, R):
    """Exact log r(x) = L_R(x) - L_A(x) (absolute weights pi included in the log-masses)."""
    def logr(x, t):
        return mix.logmass_mean(x, t, R)[0] - mix.logmass_mean(x, t, A)[0]
    return logr
