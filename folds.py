"""
folds.py -- locating speciation points (folds of the zero set of the score) and computing
the normal-form coefficients at them.

Pipeline (`locate_fold`)
------------------------
1. Bracketing in reverse time.  At large t, p_t is unimodal: mean-shift started from the two
   class seeds alpha_t m_+ and alpha_t m_- ends at the same maximum.  Going down a
   geometric t-grid, the first t at which the two seeds end at *distinct* maxima brackets a
   mode-creating event.  The bracket is refined by bisection.
   Mean-shift  x <- x + sigma_t^2 S_t(x) = alpha_t m(x)  is the exact Gaussian mean-shift for
   the empirical score and a preconditioned gradient ascent for a learned score; it is
   accelerated by Newton polishing once the iterate sits in a concave region.
2. On the "split" side of the bracket, the newborn maximum is the one whose Hessian has the
   largest top eigenvalue (closest to 0).  It seeds
3. Newton's method on the extended system (2d+1 unknowns, 2d+1 equations)
        S_t(x) = 0,     J_t(x) v = 0,     (|v|^2 - 1)/2 = 0,      J = D_x S,
   whose Jacobian needs third derivatives of log p_t: obtained exactly with torch.func.
   For a non-symmetric (learned) J, v is the *right* null vector r.

At the fold, `fold_quantities` returns J, its right/left null vectors r, l (SVD), and
   A = <l, d_t S_t(x*)>      (transversality, alpha in the SIAM draft),
   B = <l, D^2 S[r, r]>      (non-degeneracy, beta = D^3 log p[u,u,u] in the symmetric case).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch.func import jacfwd, jvp

from common import alpha, sigma2, sym, tt, unit


# --------------------------------------------------------------------------- config / results
@dataclass
class FoldConfig:
    t_max: float = 4.0          # start of the reverse-time scan (p_t should be unimodal here)
    t_min: float = 1e-3         # end of the scan
    n_grid: int = 60            # geometric grid points
    merge_rtol: float = 1e-6    # two maxima are "the same" if |x1-x2| < merge_rtol (1+|x|)
    bisect_rtol: float = 1e-4   # bisection stops when (t_hi - t_lo) < bisect_rtol * t_lo
    ms_block: int = 200         # mean-shift iterations between Newton-polish attempts
    ms_max_blocks: int = 60     # => at most ms_block * ms_max_blocks mean-shift iterations
    ms_tol: float = 1e-11       # convergence tolerance (relative residual sigma^2 |S| / (1+|x|))
    newton_tol: float = 1e-11   # extended-system tolerance (relative residuals)
    newton_iter: int = 80


@dataclass
class FoldResult:
    x: torch.Tensor
    t: torch.Tensor
    v: torch.Tensor
    converged: bool
    iters: int
    res_S: float                # sigma^2 |S| / (1+|x|)
    res_Jv: float               # sigma^2 |J v|


# --------------------------------------------------------------------------- derivatives
def jac_x(field, x, t):
    """J = D_x S_t(x), shape (d, d), J[i, j] = dS_i / dx_j."""
    return jacfwd(lambda y: field.score(y, t))(x)


def dS_dt(field, x, t):
    return jacfwd(lambda s: field.score(x, s))(t)


def second_directional(field, x, t, r, l):
    """<l, D^2 S(x)[r, r]> = d^2/ds^2 <l, S(x + s r)> at s = 0."""
    def f(s):
        return l @ field.score(x + s * r, t)
    s0 = torch.zeros((), dtype=x.dtype, device=x.device)
    return jacfwd(jacfwd(f))(s0)


def lam_max_sym(field, x, t):
    return torch.linalg.eigvalsh(sym(jac_x(field, x, t)))[-1]


def _rel_res(field, x, t):
    return float(torch.linalg.norm(field.score(x, t)) * sigma2(t) / (1 + torch.linalg.norm(x)))


# --------------------------------------------------------------------------- local maxima
def newton_to_max(field, x0, t, tol=1e-11, iters=40):
    """Newton on S=0 started from x0, accepted only while the symmetrised Jacobian stays
    negative definite (i.e. we remain in the concave region of a single maximum).
    Returns (success, x)."""
    x = x0.clone()
    for _ in range(iters):
        S = field.score(x, t)
        nS = torch.linalg.norm(S)
        if float(nS * sigma2(t) / (1 + torch.linalg.norm(x))) < tol:
            return bool(lam_max_sym(field, x, t) < 0), x
        J = jac_x(field, x, t)
        if torch.linalg.eigvalsh(sym(J))[-1] >= 0:
            return False, x0
        dx = torch.linalg.solve(J, -S)
        lam = 1.0
        while lam > 1e-3:
            xn = x + lam * dx
            if torch.linalg.norm(field.score(xn, t)) < nS:
                break
            lam *= 0.5
        else:
            return False, x0
        x = xn
    return False, x0


def find_modes(field, X0, t, cfg: FoldConfig):
    """Mean-shift (+ Newton polish) from each row of X0 (B, d). Returns (modes, converged)."""
    x = X0.clone()
    B = x.shape[0]
    s2 = sigma2(t)
    done = torch.zeros(B, dtype=torch.bool, device=x.device)
    for _ in range(cfg.ms_max_blocks):
        with torch.no_grad():
            for _ in range(cfg.ms_block):
                step = s2 * field.score(x, t)
                x = torch.where(done[:, None], x, x + step)
                small = torch.linalg.norm(step, dim=-1) < cfg.ms_tol * (1 + torch.linalg.norm(x, dim=-1))
                done = done | small
                if bool(done.all()):
                    break
        for i in range(B):
            if not bool(done[i]):
                ok, xi = newton_to_max(field, x[i], t, tol=cfg.ms_tol)
                if ok:
                    x[i] = xi
                    done[i] = True
        if bool(done.all()):
            break
    return x, done


def unique_modes(field, X0, t, cfg: FoldConfig):
    """Distinct maxima reached by mean-shift from the rows of X0.

    Returns (U, counts, assign, n_unconverged): U (m, d) distinct maxima, counts[j] = number
    of seeds ending at U[j], assign[i] = index of the maximum reached by seed i (-1 if the
    seed did not converge; such seeds are excluded, and their number is returned so that a
    count change caused by slow convergence near a fold can be recognised)."""
    M, conv = find_modes(field, X0, t, cfg)
    U, counts = [], []
    assign = torch.full((M.shape[0],), -1, dtype=torch.long)
    for i in range(M.shape[0]):
        if not bool(conv[i]):
            continue
        tol = cfg.merge_rtol * (1 + float(torch.linalg.norm(M[i])))
        for j, u in enumerate(U):
            if float(torch.linalg.norm(M[i] - u)) < tol:
                assign[i] = j
                counts[j] += 1
                break
        else:
            assign[i] = len(U)
            U.append(M[i].clone())
            counts.append(1)
    U = torch.stack(U) if U else M[:0]
    return U, counts, assign, int((~conv).sum())


def split_state(field, seeds_fn, t, cfg: FoldConfig):
    X0 = seeds_fn(t)
    modes, conv = find_modes(field, X0, t, cfg)
    dist = torch.linalg.norm(modes[0] - modes[1])
    scale = 1 + torch.linalg.norm(modes, dim=-1).max()
    return {"t": t, "modes": modes, "converged": conv, "dist": float(dist),
            "distinct": bool(dist > cfg.merge_rtol * scale)}


def bracket_speciation(field, seeds_fn, cfg: FoldConfig, ref: torch.Tensor, log=print):
    """Find [t_lo, t_hi] with distinct class modes at t_lo and a single one at t_hi."""
    t_max = cfg.t_max
    for _ in range(4):                        # enlarge t_max if already split at the top
        grid = torch.logspace(math.log10(t_max), math.log10(cfg.t_min), cfg.n_grid, dtype=torch.float64)
        st0 = split_state(field, seeds_fn, tt(grid[0], ref), cfg)
        if not st0["distinct"]:
            break
        log(f"    seeds already split at t_max={t_max:.3g}; doubling t_max")
        t_max *= 2
    else:
        return None
    prev = st0
    for tk in grid[1:]:
        st = split_state(field, seeds_fn, tt(tk, ref), cfg)
        if st["distinct"]:
            lo, hi, st_lo = st["t"], prev["t"], st
            n_bis = 0
            while float(hi - lo) > cfg.bisect_rtol * float(lo) and n_bis < 60:
                mid = torch.sqrt(lo * hi)
                sm = split_state(field, seeds_fn, mid, cfg)
                if sm["distinct"]:
                    lo, st_lo = mid, sm
                else:
                    hi = mid
                n_bis += 1
            return {"t_lo": lo, "t_hi": hi, "state_lo": st_lo, "n_bisect": n_bis, "t_max_used": t_max}
        prev = st
    return {"t_lo": None, "t_hi": None, "state_lo": None, "n_bisect": 0, "t_max_used": t_max}


# --------------------------------------------------------------------------- extended Newton
def solve_fold(field, x0, t0, v0, tol=1e-11, max_iter=80, t_floor=1e-7) -> FoldResult:
    """Newton (with backtracking) on  F(x,t,v) = [S_t(x), J_t(x) v, (|v|^2-1)/2] = 0."""
    d = x0.numel()

    def R(z):
        x, t, v = z[:d], z[d], z[d + 1:]
        S = field.score(x, t)
        _, Jv = jvp(lambda y: field.score(y, t), (x,), (v,))
        return torch.cat([S, Jv, (0.5 * ((v * v).sum() - 1.0)).reshape(1)])

    def metrics(z, r):
        x, s2 = z[:d], sigma2(z[d])
        return (float(torch.linalg.norm(r[:d]) * s2 / (1 + torch.linalg.norm(x))),
                float(torch.linalg.norm(r[d:2 * d]) * s2))

    z = torch.cat([x0.reshape(-1), t0.reshape(1), unit(v0).reshape(-1)])
    converged, it = False, 0
    r = R(z)
    for it in range(max_iter):
        rs, rj = metrics(z, r)
        if max(rs, rj) < tol:
            converged = True
            break
        J = jacfwd(R)(z)
        try:
            dz = torch.linalg.solve(J, -r)
        except RuntimeError:
            dz = torch.linalg.lstsq(J, -r[:, None]).solution[:, 0]
        nr, lam = torch.linalg.norm(r), 1.0
        accepted = False
        while lam >= 1e-6:
            zn = z + lam * dz
            if float(zn[d]) > t_floor:
                rn = R(zn)
                if bool(torch.isfinite(rn).all()) and torch.linalg.norm(rn) < (1 - 1e-4 * lam) * nr:
                    accepted = True
                    break
            lam *= 0.5
        if not accepted:
            break
        z, r = zn, rn
    rs, rj = metrics(z, r)
    converged = converged or max(rs, rj) < tol
    return FoldResult(x=z[:d].clone(), t=z[d].clone(), v=unit(z[d + 1:]).clone(),
                      converged=converged, iters=it, res_S=rs, res_Jv=rj)


# --------------------------------------------------------------------------- full pipeline
def locate_fold(field, seeds_fn, cfg: FoldConfig, ref: torch.Tensor, log=print):
    """Bracket + newborn-mode selection + extended Newton.  Returns (FoldResult|None, info)."""
    br = bracket_speciation(field, seeds_fn, cfg, ref, log=log)
    info = {"bracket_found": br is not None and br["t_lo"] is not None}
    if not info["bracket_found"]:
        info["reason"] = "class seeds never split on the grid (no mode-creating event detected)"
        return None, info
    t_lo = br["t_lo"]
    modes = br["state_lo"]["modes"]
    lams = torch.stack([lam_max_sym(field, modes[i], t_lo) for i in range(2)])
    k = int(torch.argmax(lams))
    _, evecs = torch.linalg.eigh(sym(jac_x(field, modes[k], t_lo)))
    fold = solve_fold(field, modes[k], t_lo, evecs[:, -1], tol=cfg.newton_tol, max_iter=cfg.newton_iter)
    info.update({
        "t_lo": float(t_lo), "t_hi": float(br["t_hi"]), "n_bisect": br["n_bisect"],
        "t_max_used": br["t_max_used"],
        "modes_at_t_lo": modes, "lam_max_at_modes": lams, "newborn_index": k,
        "newton_converged": fold.converged, "newton_iters": fold.iters,
        "t_fold_in_bracket_rel": float((fold.t - t_lo) / t_lo),
    })
    return fold, info


def first_fold_scan(field, seeds, cfg: FoldConfig, ref: torch.Tensor, log=print):
    """FIRST mode-creating event of the field in reverse time, seen from many seeds.

    seeds (B, d): data-scale points (class means and training images); at time t the mean-shift
    starts from alpha_t * seeds.  On a geometric grid from cfg.t_max down to cfg.t_min the number
    of distinct maxima is counted; the first interval where it increases brackets the event and
    is refined by bisection on the count.  The newborn maximum is the maximum just below the
    event farthest from every maximum just above it; its parent is the maximum above the event
    that the newborn's seeds were going to.  Newton on the extended system from the newborn
    gives the fold.

    Why not two class-mean seeds (locate_fold): a class mean is a blurry average image and can
    lie in the basin of the OTHER class's maximum long after its own class maximum exists; the
    first separation of the two seeds can then be a much later fold (observed on FMNIST
    Sandal / Sneaker: first fold t* = 1.20, two-seed separation only at t = 0.40).

    Returns (FoldResult | None, info).  info["newborn"], info["parent"] are the two maxima used
    for the class-purity report."""
    t_max = cfg.t_max
    for _ in range(4):                                   # need a single maximum at the top
        tk = tt(t_max, ref)
        U, _, _, _ = unique_modes(field, alpha(tk) * seeds, tk, cfg)
        if U.shape[0] <= 1:
            break
        log(f"    {U.shape[0]} maxima already at t_max = {t_max:.3g}; doubling t_max")
        t_max *= 2
    grid = np.geomspace(t_max, cfg.t_min, cfg.n_grid)

    def state(t):
        tk = tt(t, ref)
        U, counts, assign, n_unc = unique_modes(field, alpha(tk) * seeds, tk, cfg)
        return {"t": float(t), "U": U, "assign": assign, "n": int(U.shape[0]), "n_unc": n_unc}

    prev = state(grid[0])
    bad = 0
    for t in grid[1:]:
        cur = state(t)
        # unconverged mean-shift gives meaningless counts at a full iteration cost: give up after two
        # consecutive grid times with more than half of the seeds unconverged
        bad = bad + 1 if cur["n_unc"] > 0.5 * seeds.shape[0] else 0
        if bad >= 2:
            return None, {"method": "scan", "bracket_found": False,
                          "reason": f"more than half of the seeds do not converge from t = {t:.4g} on, "
                                    f"before any mode-creating event"}
        if cur["n"] > prev["n"]:
            hi, lo = prev, cur
            n_bis = 0
            while (hi["t"] - lo["t"]) > cfg.bisect_rtol * lo["t"] and n_bis < 60:
                mid = state(math.sqrt(hi["t"] * lo["t"]))
                if mid["n"] > hi["n"]:
                    lo = mid
                else:
                    hi = mid
                n_bis += 1
            D = torch.cdist(lo["U"], hi["U"])
            j_new = int(torch.argmax(D.min(1).values))
            seeds_new = (lo["assign"] == j_new).nonzero(as_tuple=True)[0]
            par = hi["assign"][seeds_new]
            par = par[par >= 0]
            j_par = int(torch.mode(par).values) if par.numel() else int(torch.argmin(D[j_new]))
            x0, t0 = lo["U"][j_new], tt(lo["t"], ref)
            _, ev = torch.linalg.eigh(sym(jac_x(field, x0, t0)))
            fold = solve_fold(field, x0, t0, ev[:, -1], tol=cfg.newton_tol, max_iter=cfg.newton_iter)
            info = {"method": "scan", "bracket_found": True, "t_lo": lo["t"], "t_hi": hi["t"], "n_bisect": n_bis,
                    "t_max_used": t_max, "n_seeds": int(seeds.shape[0]),
                    "n_maxima_above": hi["n"], "n_maxima_below": lo["n"],
                    "unreliable_count": bool(hi["n_unc"] or lo["n_unc"]),
                    "newborn": lo["U"][j_new].clone(), "parent": hi["U"][j_par].clone(),
                    "seeds_to_newborn": int(seeds_new.numel()),
                    "newton_converged": fold.converged, "newton_iters": fold.iters}
            return fold, info
        prev = cur
    return None, {"method": "scan", "bracket_found": False,
                  "reason": "the number of maxima never increased on the grid (no mode-creating event detected)"}


def fold_quantities(field, fold: FoldResult, orient: torch.Tensor | None = None):
    """Jacobian, null vectors and normal-form coefficients at a fold.

    r : right null vector (soft mode u for a true Hessian), oriented with <r, orient> > 0
    l : left null vector, oriented with <l, r> > 0  (l = r when J is symmetric)
    A_l = <l, d_t S>,  A_r = <r, d_t S>,  B_l = <l, D^2 S[r,r]>
    """
    x, t = fold.x, fold.t
    J = jac_x(field, x, t)
    U, sv, Vh = torch.linalg.svd(J)
    r, l = Vh[-1].clone(), U[:, -1].clone()
    if r @ fold.v < 0:
        r = -r
    if orient is not None and r @ orient < 0:
        r = -r
    if l @ r < 0:
        l = -l
    dSdt = dS_dt(field, x, t)
    return {
        "J": J, "Js": sym(J), "r": r, "l": l, "sv": sv, "dSdt": dSdt,
        "A_l": l @ dSdt, "A_r": r @ dSdt,
        "B_l": second_directional(field, x, t, r, l),
        "B_r": second_directional(field, x, t, r, r),
        "asym": torch.linalg.norm(J - J.T) / torch.linalg.norm(J),
        "cos_l_r": l @ r,
    }
