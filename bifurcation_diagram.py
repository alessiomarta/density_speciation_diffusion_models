"""
bifurcation_diagram.py -- the bifurcation diagram of a pair near its speciation (fold) time.

    python bifurcation_diagram.py --backend empirical --data data/fmnist_pca30.pt --pair 5,7 \
                                  --fold-json results/pairs_empirical/pair_5_7.json

What is computed
----------------
1. The fold (x*, t*, u) of the pair score and the normal-form coefficients
       alpha = <l, d_t S_t*(x*)>         (transversality)
       beta  = <l, D^2 S_t*(x*)[u, u]>   (non-degeneracy; = D^3 log p[u,u,u] when J is symmetric)
   with l the left null vector (l = u for the exact empirical score).
2. The branch of critical points through the fold, by continuation in the modal amplitude
       a = <x - x*, u>:
   for each a solve the d+1 equations  S_t(x) = 0,  <x - x*, u> = a  for the d+1 unknowns (x, t)
   by Newton (exact Jacobian, torch.func).  Near a fold, a is a regular parameter of the curve
   while t is not (t has an extremum at a = 0), so the continuation goes through the fold
   smoothly.  It proceeds outward from a = 0 in both directions, warm-started by a secant
   predictor, and stops when Newton fails, |a| exceeds --a-max or t leaves the window.
   Each point is classified by the number of positive eigenvalues of sym(J): 0 = maximum,
   1 = saddle (index-1), >1 = higher saddle.
3. The original branch: the single maximum that exists before the fold, followed down in t by
   warm-started Newton restricted to the concave region (stops where that maximum ends), in grey.
4. Quantitative checks of the A2 (fold) normal form  alpha tau + beta a^2 / 2 + ... = 0,
   tau = t - t*:
       curvature   t - t* ~ -c a^2,  c fitted on |a| <= a_fit,  theory c = beta / (2 alpha)
       eigenvalue  mu_1 ~ beta a along the branch (symmetric case), slope fitted on |a| <= a_fit
   (the second check is printed only for a symmetric Jacobian, i.e. the empirical backend).

Figure  bifurcation_<a>_<b>.png
   left   a = <x - x*, u> against t (reverse time runs left to right, as in the other figures):
          fold maximum solid, fold saddle dashed, normal-form parabola thin dotted, maxima of the
          original branch as grey dots; t* dashed vertical line
   right  top eigenvalue of sym(J) along the branch against a, with the line beta * a
Data    bifurcation_<a>_<b>.json  (branch points: a, t, index, mu_1, mu_2, <x - x*, d_hat>, fits)
"""
from __future__ import annotations

import argparse
import math
import os

import numpy as np
import torch

from analysis import geometry_empirical, geometry_learned
from branches import branch_maxima, branch_through_fold, continue_max_grid, original_branch
from common import DTYPE, get_device, load_json, save_json, set_seed, sigma2, sym
from folds import FoldConfig, fold_quantities, jac_x, solve_fold
from run_pair_tests import add_fold_args, find_fold, load_backend, pair_fields

C_MAX, C_SAD, INK, MUTED = "#2a78d6", "#eb6834", "#0b0b0b", "#8a8984"


# =========================================================================== continuation
def fit_powers(x, y, powers):
    """Least-squares y ~ sum_k c_k x^powers[k] (no intercept); returns the coefficients."""
    x, y = np.asarray(x), np.asarray(y)
    M = np.stack([x ** q for q in powers], 1)
    return np.linalg.lstsq(M, y, rcond=None)[0]


# =========================================================================== main
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", choices=["empirical", "learned"], required=True)
    p.add_argument("--data", default="data/fmnist_pca30.pt")
    p.add_argument("--ckpt", default=None)
    p.add_argument("--pair", default="5,7")
    p.add_argument("--fold-json", default=None)
    p.add_argument("--scan-json", default=None, help="scan_<a>_<b>.json of scan_folds.py (with --event)")
    p.add_argument("--event", type=int, default=None,
                   help="fold = event k of the scan (e.g. a split inside one class).  u is oriented towards the "
                        "newborn maximum and the original branch is the PARENT maximum of that fold")
    p.add_argument("--a-max", type=float, default=None,
                   help="largest |a| = |<x - x*, u>| followed (default: 1.5 sigma_{t*})")
    p.add_argument("--n-side", type=int, default=60, help="continuation points on each side of the fold")
    p.add_argument("--t-window", type=float, default=0.8, help="keep t in [(1 - w) t*, (1 + w) t*]")
    p.add_argument("--a-fit", type=float, default=None,
                   help="largest |a| range for the normal-form fits (default: a_max / 4); the fits are "
                        "repeated on a_fit/2 and a_fit/4 to show convergence")
    p.add_argument("--no-modes", action="store_true", help="skip the original branch")
    p.add_argument("--no-normal-form", action="store_true",
                   help="do not draw the normal-form curves (parabola and beta*a line); the fits are still "
                        "computed, printed and saved")
    p.add_argument("--out", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--n-per-class", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    add_fold_args(p)
    args = p.parse_args(argv)

    set_seed(args.seed)
    device = get_device(args.device)
    out = args.out or f"results/bifurcation_{args.backend}"
    os.makedirs(out, exist_ok=True)
    data, Z, y, names_all, model, counts = load_backend(args, device)
    a_, b_ = (int(z) for z in args.pair.split(","))
    names = [names_all[a_], names_all[b_]]
    F = pair_fields(args, a_, b_, Z, y, model, counts, len(names_all), device)
    field, means = F["pair"], F["means"]

    # ---------------------------------------------------------------- fold and normal form
    if args.event is not None:
        ev_ = load_json(args.scan_json)["events"][args.event - 1]
        x0 = torch.tensor(ev_["x_fold"], dtype=DTYPE, device=device)
        t0 = torch.tensor(ev_["t_fold"], dtype=DTYPE, device=device)
        _, ev = torch.linalg.eigh(sym(jac_x(field, x0, t0)))
        fold = solve_fold(field, x0, t0, ev[:, -1], tol=args.newton_tol)
    elif args.fold_json:
        js = load_json(args.fold_json)
        x0 = torch.tensor(js["fold"]["x"], dtype=DTYPE, device=device)
        t0 = torch.tensor(js["fold"]["t"], dtype=DTYPE, device=device)
        _, ev = torch.linalg.eigh(sym(jac_x(field, x0, t0)))
        fold = solve_fold(field, x0, t0, ev[:, -1], tol=args.newton_tol)
    else:
        fold, info = find_fold(args, field, F, Z, y, a_, b_)
        if fold is None:
            print(f"no speciation detected for {names}")
            raise SystemExit(3)
    t_star = float(fold.t)
    q0 = fold_quantities(field, fold)
    geom = (geometry_empirical(F["mix"], a_, b_, fold.x, fold.t, q0["r"]) if args.backend == "empirical"
            else geometry_learned(F["a"], F["b"], field, fold.x, fold.t, q0["r"]))
    d_hat = geom["d_hat"]
    q = fold_quantities(field, fold, orient=d_hat)
    u, x_star = q["r"], fold.x
    parent = None
    if args.event is not None:
        # orient u towards the newborn maximum (as in paths_projection_events.py) and find the parent
        t_c = float(fold.t) * (1 - 1e-3)
        x_new, x_par, u_new = branch_maxima(field, fold, t_c, FoldConfig(), u)
        if x_new is not None and float(u_new @ u) < 0:
            q = fold_quantities(field, fold, orient=-d_hat)
            u = q["r"]
        parent = (t_c, x_par)
    A, B = float(q["A_l"]), float(q["B_l"])
    c_theory = B / (2 * A)
    sig = math.sqrt(float(sigma2(fold.t)))
    a_max = args.a_max or 1.5 * sig
    a_fit = args.a_fit or a_max / 4
    print(f"{names[0]} / {names[1]}: t* = {t_star:.5g}, alpha = {A:.4g}, beta = {B:.4g}, "
          f"beta/(2 alpha) = {c_theory:.4g}, Newton {'ok' if fold.converged else 'NOT converged'}")

    # ---------------------------------------------------------------- branch through the fold
    t_win = ((1 - args.t_window) * t_star, (1 + args.t_window) * t_star)
    pts = branch_through_fold(field, x_star, fold.t, u, a_max, args.n_side, t_win)
    A_ = np.array([p_["a"] for p_ in pts])
    T_ = np.array([p_["t"] for p_ in pts])
    I_ = np.array([p_["index"] for p_ in pts])
    M1 = np.array([p_["mu1"] for p_ in pts])
    print(f"branch: {len(pts)} points, a in [{A_.min():.3g}, {A_.max():.3g}], t in [{T_.min():.4g}, {T_.max():.4g}], "
          f"indices {sorted(set(I_.tolist()))}")

    # ---------------------------------------------------------------- normal-form checks
    # fits with the first correction included:  t - t* = -c a^2 + e a^3,   mu_1 = s a + k a^2
    # (a one-term fit over a finite range is biased by the cubic / quadratic term); repeated on
    # shrinking ranges: the leading coefficients must converge to beta/(2 alpha) and beta.
    fits = {"ranges": []}
    for rng_ in (a_fit, a_fit / 2, a_fit / 4):
        sel = (np.abs(A_) <= rng_) & (np.abs(A_) > 0)
        if sel.sum() < 4 or (A_[sel] > 0).sum() < 1 or (A_[sel] < 0).sum() < 1:
            continue
        c_fit = -fit_powers(A_[sel], T_[sel] - t_star, [2, 3])[0]
        rec = {"a_range": rng_, "n_points": int(sel.sum()), "curvature_fit": float(c_fit),
               "curvature_relerr": float((c_fit - c_theory) / abs(c_theory))}
        if field.symmetric:
            s_fit = fit_powers(A_[sel], M1[sel], [1, 2])[0]
            rec.update({"mu1_slope_fit": float(s_fit), "mu1_slope_relerr": float((s_fit - B) / abs(B))})
        fits["ranges"].append(rec)
    fits["curvature_theory"], fits["mu1_slope_theory"] = c_theory, B
    if fits["ranges"]:
        print(f"normal form: t - t* = -c a^2 + e a^3 (theory c = beta/(2 alpha) = {c_theory:.5g})"
              + (f",  mu_1 = s a + k a^2 (theory s = beta = {B:.5g})" if field.symmetric else ""))
        for r_ in fits["ranges"]:
            print(f"  |a| <= {r_['a_range']:.3g} ({r_['n_points']} pts):  c = {r_['curvature_fit']:.5g} "
                  f"(rel. diff {r_['curvature_relerr']:+.1e})"
                  + (f",  s = {r_['mu1_slope_fit']:.5g} (rel. diff {r_['mu1_slope_relerr']:+.1e})" if field.symmetric else ""))
    else:
        print("too few branch points on both sides of the fold for the normal-form fits")
    # which side is the maximum?
    side_max = [int(np.sign(a)) for a, i in zip(A_, I_) if i == 0 and a != 0]
    side_sad = [int(np.sign(a)) for a, i in zip(A_, I_) if i == 1 and a != 0]
    if side_max and side_sad:
        print(f"maximum branch on a {'>' if np.median(side_max) > 0 else '<'} 0, saddle on a "
              f"{'>' if np.median(side_sad) > 0 else '<'} 0 (sign(beta) = {int(np.sign(B))}: "
              f"the maximum is where beta a < 0)")

    # ---------------------------------------------------------------- class maxima (mean-shift)
    if args.no_modes:
        modes, orig_stop = [], None
    elif parent is not None and parent[1] is not None:
        t_c, x_par = parent
        up, _ = continue_max_grid(field, x_par, t_c, np.geomspace(t_c, t_win[1], 80)[1:])
        dn, orig_stop = continue_max_grid(field, x_par, t_c, np.geomspace(t_c, t_win[0], 80)[1:])
        modes = sorted(up + [(t_c, x_par)] + dn, key=lambda m: -m[0])
        print(f"parent maximum: a = {float((x_par - x_star) @ u):.3g} at t_c (followed over the t window)")
    else:
        modes, orig_stop = original_branch(field, means, t_win[0], t_win[1])
        if orig_stop is not None:
            print(f"original branch followed down to t = {orig_stop:.4g} (it jumps or disappears there)")

    # ---------------------------------------------------------------- figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6})
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.8), gridspec_kw={"width_ratios": [1.4, 1]})
    if modes:
        mt = np.array([m[0] for m in modes])
        ma = np.array([float((m[1] - x_star) @ u) for m in modes])
        ax.scatter(mt, ma, s=9, color=MUTED, zorder=2,
                   label="parent maximum" if parent is not None else "maxima of the original branch")
    for idx, col, ls, lab in ((0, C_MAX, "-", "maximum"), (1, C_SAD, "--", "fold saddle")):
        msk = I_ == idx
        if msk.any():
            # draw each side of a = 0 separately so that the two branches are not joined
            for s in (1, -1):
                m2 = msk & (np.sign(A_) * s >= 0)
                if m2.sum() > 1:
                    ax.plot(T_[m2], A_[m2], color=col, ls=ls, lw=2.0, zorder=3,
                            label=lab if s == 1 or not (msk & (A_ > 0)).any() else None)
    other = I_ > 1
    if other.any():
        ax.scatter(T_[other], A_[other], s=10, color=INK, marker="x", zorder=4, label="higher-index saddle")
    ag = np.linspace(A_.min(), A_.max(), 200)
    if not args.no_normal_form:
        ax.plot(t_star - c_theory * ag ** 2, ag, color=INK, lw=0.9, ls=":", zorder=4,
                label=r"normal form $t-t^*=-\beta a^2/(2\alpha)$")
    ax.scatter([t_star], [0], s=30, color=INK, zorder=5)
    ax.axvline(t_star, color=INK, ls="--", lw=0.8)
    ax.set_xlim(t_win[0], t_win[1])
    ax.invert_xaxis()
    ax.set(xlabel="t   (reverse time runs left to right)", ylabel=r"modal amplitude $a=\langle x-x^*,u\rangle$",
           title=f"{names[0]} / {names[1]}: critical points near $t^*$ = {t_star:.3g}")
    ax.legend(fontsize=7, frameon=False, loc="best")
    ax2.plot(A_[I_ == 0], M1[I_ == 0], "o", ms=3, color=C_MAX, label="maximum")
    ax2.plot(A_[I_ == 1], M1[I_ == 1], "o", ms=3, color=C_SAD, label="fold saddle")
    if field.symmetric and not args.no_normal_form:
        ax2.plot(ag, B * ag, color=INK, lw=0.9, ls=":", label=r"$\beta a$")
    ax2.axhline(0, color=INK, lw=0.6)
    ax2.axvline(0, color=INK, lw=0.6)
    ax2.set(xlabel=r"$a$", ylabel=r"top eigenvalue $\mu_1$ of sym$(J)$", title="eigenvalue through the fold")
    ax2.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    tag = f"{a_}_{b_}" + (f"_ev{args.event}" if args.event else "")
    fig.savefig(os.path.join(out, f"bifurcation_{tag}.png"))
    plt.close(fig)

    save_json({"pair": [a_, b_], "names": names, "backend": args.backend, "t_star": t_star,
               "alpha": A, "beta": B, "a_max": a_max, "a_fit": a_fit, "fits": fits,
               "branch": [{"a": p_["a"], "t": p_["t"], "index": p_["index"], "mu1": p_["mu1"], "mu2": p_["mu2"],
                           "proj_dhat": float((p_["x"] - x_star) @ d_hat)} for p_ in pts],
               "original_branch": [{"t": m[0], "a": float((m[1] - x_star) @ u)} for m in modes],
               "original_branch_stopped_at": orig_stop},
              os.path.join(out, f"bifurcation_{tag}.json"))
    print(f"figure: {os.path.join(out, f'bifurcation_{tag}.png')}")


if __name__ == "__main__":
    main()
