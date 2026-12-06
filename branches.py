"""
branches.py -- continuation of critical points around a fold (library; no main).

Shared by bifurcation_diagram.py, posterior_branches.py and paths_projection_events.py,
which used to import these functions from one another.

branch_through_fold   critical points (x, t) through the fold, parametrised by a = <x - x*, u>
original_branch       the maximum that exists before the fold, followed down in t
branch_maxima         newborn and parent maxima just below a fold (t_c = t*(1 - eps))
label_points          mean-shift at t_c -> 'newborn' / 'parent' / 'other' / 'unconverged'
continue_max          concave-Newton continuation of a maximum, grid dense near t*
continue_max_grid     the same along an arbitrary t-grid
"""
from __future__ import annotations

import numpy as np
import torch
from torch.func import jacfwd

from common import alpha, sigma2, sym, tt
from folds import FoldConfig, find_modes, jac_x, newton_to_max


def branch_through_fold(field, x_star, t_star, u, a_max, n_side, t_window, tol=1e-11, iters=30):
    """Critical points (x, t) with <x - x*, u> = a, for a in [-a_max, a_max], continued from the
    fold.  Returns a list of dicts sorted by a: a, t, x, index, mu (top-2 eigenvalues of sym J)."""
    d = x_star.numel()

    def F(z, a):
        x, t = z[:d], z[d]
        return torch.cat([field.score(x, t), ((x - x_star) @ u - a).reshape(1)])

    def newton(z, a):
        for _ in range(iters):
            r = F(z, a)
            s2 = sigma2(z[d])
            if float(torch.linalg.norm(r[:d]) * s2 / (1 + torch.linalg.norm(z[:d]))) < tol and abs(float(r[d])) < 1e-12:
                return z, True
            J = jacfwd(lambda zz: F(zz, a))(z)
            try:
                dz = torch.linalg.solve(J, -r)
            except RuntimeError:
                return z, False
            lam = 1.0
            nr = torch.linalg.norm(r)
            while lam > 1e-4:
                zn = z + lam * dz
                if float(zn[d]) > 1e-6 and torch.linalg.norm(F(zn, a)) < nr:
                    break
                lam *= 0.5
            else:
                return z, False
            z = zn
        r = F(z, a)
        ok = float(torch.linalg.norm(r[:d]) * sigma2(z[d]) / (1 + torch.linalg.norm(z[:d]))) < 1e3 * tol
        return z, ok

    def record(z, a):
        x, t = z[:d], z[d]
        ev = torch.linalg.eigvalsh(sym(jac_x(field, x, t)))
        scale = float(ev.abs().max())
        idx = int((ev > 1e-9 * scale).sum())
        return {"a": float(a), "t": float(t), "x": x.clone(), "index": idx,
                "mu1": float(ev[-1]), "mu2": float(ev[-2])}

    z0 = torch.cat([x_star, t_star.reshape(1)])
    pts = [record(z0, 0.0)]
    # quadratic spacing: dense near the fold (where the normal-form fits live), coarser outside
    a_grid = a_max * np.linspace(0, 1, n_side + 1)[1:] ** 2
    for sgn in (+1, -1):
        prev2, prev = None, z0
        for a in sgn * a_grid:
            guess = prev if prev2 is None else 2 * prev - prev2     # secant predictor
            z, ok = newton(guess.clone(), a)
            if not ok or not (t_window[0] <= float(z[d]) <= t_window[1]):
                break
            pts.append(record(z, a))
            prev2, prev = prev, z
    return sorted(pts, key=lambda p: p["a"])


def original_branch(field, means, t_lo, t_hi, n=120):
    """The maximum that exists BEFORE the fold, followed down in t.

    At t_hi (> t*) the pair density has one maximum, reached by mean-shift from the class means.
    It is then continued on a geometric grid down to t_lo by Newton on S_t(x) = 0, started from the
    previous maximum rescaled by alpha_t / alpha_t_prev.  newton_to_max only accepts iterates in the
    concave region (sym J negative definite), so it stays on the same maximum while that maximum
    exists; if it fails, the branch has ended (or the step is too large) and the tracking stops
    rather than jumping to another branch.  No threshold is involved.
    Returns a list of (t, x) and the t at which tracking stopped (None if it reached t_lo)."""
    cfg = FoldConfig(ms_max_blocks=30)
    t0 = tt(t_hi, means)
    M, conv = find_modes(field, alpha(t0) * means, t0, cfg)
    x = M[0] if bool(conv[0]) else M[1]
    out, stopped = [(float(t_hi), x.clone())], None
    grid = np.geomspace(t_hi, t_lo, n)
    for t_prev, t in zip(grid[:-1], grid[1:]):
        seed = x * float(np.exp(-(t - t_prev)))          # alpha_t / alpha_t_prev = e^{-(t - t_prev)}
        ok, xn = newton_to_max(field, seed, tt(t, means))
        if not ok:
            stopped = float(t)
            break
        x = xn
        out.append((float(t), x.clone()))
    return out, stopped


def branch_maxima(field, fold, t_c, cfg, u):
    """Newborn and parent maxima at t_c just below the fold; u re-oriented towards the newborn."""
    tc = tt(t_c, fold.x)
    M, ok = find_modes(field, fold.x[None], tc, cfg)
    x_new = M[0]
    if not bool(ok[0]):
        return None, None, u
    if (x_new - fold.x) @ u < 0:
        u = -u
    r = float(torch.linalg.norm(x_new - fold.x))
    tol = 1e-4 * (1 + float(torch.linalg.norm(x_new)))
    for s in (3, 6, 12, 24, 48, 96):
        Mp, okp = find_modes(field, (fold.x - s * max(r, 1e-6) * u)[None], tc, cfg)
        if bool(okp[0]) and float(torch.linalg.norm(Mp[0] - x_new)) > tol:
            return x_new, Mp[0], u
    return x_new, None, u


def label_points(field, P, t_c, cfg, x_new, x_par):
    """Mean-shift at t_c from the rows of P -> 'newborn' / 'parent' / 'other' / 'unconverged'."""
    M, ok = find_modes(field, P, tt(t_c, P), cfg)
    lab = []
    for i in range(P.shape[0]):
        tol = 1e-4 * (1 + float(torch.linalg.norm(M[i])))
        if not bool(ok[i]):
            lab.append("unconverged")
        elif float(torch.linalg.norm(M[i] - x_new)) < tol:
            lab.append("newborn")
        elif x_par is not None and float(torch.linalg.norm(M[i] - x_par)) < tol:
            lab.append("parent")
        else:
            lab.append("other")
    return np.array(lab)


def continue_max(field, x0, t0, t_lo, t_star, n):
    """Concave-Newton continuation of a maximum from (x0, t0) down to t_lo, grid dense near t*."""
    s = np.linspace(0, 1, n + 1)[1:]
    grid = t0 - (t0 - t_lo) * s ** 2
    out, x, t_prev = [], x0, t0
    for t in grid:
        seed = x * float(np.exp(-(t - t_prev)))
        ok, xn = newton_to_max(field, seed, tt(t, x0))
        if not ok:
            return out, float(t)
        x, t_prev = xn, t
        out.append((float(t), x.clone()))
    return out, None


def continue_max_grid(field, x0, t0, grid):
    """Concave-Newton continuation of a maximum from (x0, t0) along an arbitrary t-grid."""
    out, x, t_prev = [], x0, t0
    for t in grid:
        seed = x * float(np.exp(-(t - t_prev)))
        ok, xn = newton_to_max(field, seed, tt(float(t), x0))
        if not ok:
            return out, float(t)
        x, t_prev = xn, float(t)
        out.append((float(t), x.clone()))
    return out, None
