"""
delta_t.py -- shift of the speciation time, Delta t = t*(eps) - t*, when the score is guided along
the kernel (soft-mode) direction u or along the Fisher direction d_hat, with the SAME strength.

    python delta_t.py --backend empirical --data data/fmnist_pca30.pt \
        --pairs "5,7;7,0;0,6;1,0;2,0;4,8;6,8;2,1;2,7;6,9;1,7" --fold-dir results/pairs_empirical

Guided score:  S_t(x) + eps v,   v in {u, d_hat} (unit vectors at the fold (x*, t*),
u oriented with <u, d_hat> > 0), constant in t.

Strengths.  Default --eps 1e-3 (the value of the paper, Table 3): absolute guidance strengths, the
same list for every pair and for both directions (large eps can move the fold by more than t* for
some pairs, where Newton loses it: reported as nan, not regular).  --tau (overrides --eps): per pair,
eps_k = tau_k t* |<l,d_t S>| / |<l,u>|, i.e. the eps whose PREDICTED shift along u is |Delta t| =
tau_k t*; the SAME eps is then used for d_hat, so every pair is probed in the same regime although
|<l,d_t S>| differs a lot between pairs.
For every eps and both signs, the fold of the guided field is solved by Newton on the
extended system [S = 0, J v = 0, |v| = 1], continued in eps from the unguided fold (x*, t*, u), so
large eps are reached from the previous solution.  Reported:
   Delta t(+eps), Delta t(-eps)          measured shifts
   Delta t_lin = -eps <l, v> / <l, d_t S>   first-order prediction (l = left null vector; l = u for
                                         the empirical score, Prop. perturbation_shift)
   Delta t_odd = (Delta t(+) - Delta t(-))/2   antisymmetric part (removes the O(eps^2) term)
   ratio = Delta t_odd(u) / Delta t_odd(d_hat)  vs  the prediction <l,u>/<l,d_hat> (= 1/cos Delta
                                         for the empirical score)
   regular: the guided fold still has a 1-d kernel and the other eigenvalues of sym(J) < 0.
Sign: Delta t > 0 = speciation happens EARLIER in the reverse process (at larger t).

Outputs (--out): delta_t_<a>_<b>.md / .json / .png per pair (|Delta t| vs eps, log-log, with the
linear prediction) and delta_t_summary.md (one row per pair, at the smallest eps).
"""
from __future__ import annotations

import argparse
import math
import os

import numpy as np
import torch

from analysis import geometry_empirical, geometry_learned
from common import DTYPE, get_device, load_json, md_table, save_json, set_seed, sym
from fields import ConstantGuidanceField
from folds import fold_quantities, jac_x, solve_fold
from run_pair_tests import add_fold_args, find_fold, load_backend, pair_fields

C_U, C_D, INK, MUTED = "#2a78d6", "#eb6834", "#0b0b0b", "#8a8984"
MS = 1.6                     # marker size factor (--marker-scale)


def set_bold(on):
    """--bold: all text of the figures (labels, ticks, titles, legends, maths) in bold."""
    if not on:
        return
    import matplotlib
    matplotlib.rcParams.update({"font.weight": "bold", "axes.labelweight": "bold",
                                "axes.titleweight": "bold", "mathtext.default": "bf"})


def _floats(o):
    """save_json writes nan / inf as strings: turn them back into floats."""
    if isinstance(o, dict):
        return {k: _floats(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_floats(v) for v in o]
    if isinstance(o, str) and o.lower() in ("nan", "inf", "-inf", "infinity", "-infinity"):
        return float(o)
    return o


def guided_fold(field, v, eps, start, newton_tol):
    """Fold of S + eps v, Newton from start = (x, t, r)."""
    g = ConstantGuidanceField(field, v, eps)
    x0, t0, r0 = start
    return solve_fold(g, x0, t0, r0, tol=newton_tol), g


def regular(gfield, fold):
    ev = torch.linalg.eigvalsh(sym(jac_x(gfield, fold.x, fold.t)))
    scale = float(ev.abs().max())
    return bool(abs(float(ev[-1])) < 1e-6 * scale and float(ev[-2]) < -1e-6 * scale), float(ev[-2]) / scale


def run_pair(args, a, b, Z, y, names_all, model, counts, device):
    names = [names_all[a], names_all[b]]
    F = pair_fields(args, a, b, Z, y, model, counts, len(names_all), device)
    field = F["pair"]
    fj = os.path.join(args.fold_dir, f"pair_{a}_{b}.json") if args.fold_dir else None
    if fj and os.path.exists(fj) and (load_json(fj).get("fold") or {}).get("converged"):
        js = load_json(fj)
        x0 = torch.tensor(js["fold"]["x"], dtype=DTYPE, device=device)
        t0 = torch.tensor(js["fold"]["t"], dtype=DTYPE, device=device)
        _, V = torch.linalg.eigh(sym(jac_x(field, x0, t0)))
        fold = solve_fold(field, x0, t0, V[:, -1], tol=args.newton_tol)
    else:
        fold, info = find_fold(args, field, F, Z, y, a, b)
        if fold is None:
            return None, f"no fold ({info.get('reason')})"
    if not fold.converged:
        return None, "Newton did not converge at the unguided fold"
    t_star = float(fold.t)
    q0 = fold_quantities(field, fold)
    geom = (geometry_empirical(F["mix"], a, b, fold.x, fold.t, q0["r"]) if args.backend == "empirical"
            else geometry_learned(F["a"], F["b"], field, fold.x, fold.t, q0["r"]))
    d_hat = geom["d_hat"]
    q = fold_quantities(field, fold, orient=d_hat)
    u, l, A = q["r"], q["l"], float(q["A_l"])
    A_r = float(q["A_r"])                        # <r, d_t S> with r = u (right null vector)
    cosD = float(u @ d_hat)
    if args.tau is None:
        eps_list = sorted(args.eps)
    else:
        eps_list = sorted(tau * t_star * abs(A) / max(abs(float(l @ u)), 1e-12) for tau in args.tau)

    res = {"pair": [a, b], "names": names, "backend": args.backend, "t_star": t_star,
           "A_l": A, "cos_Delta": cosD, "Delta_deg": math.degrees(math.acos(max(-1.0, min(1.0, cosD)))),
           "pred_ratio": float(l @ u) / float(l @ d_hat),
           "pred_ratio_right": 1.0 / float(u @ d_hat), "A_r": A_r, "cos_l_u": float(l @ u) / float(l.norm() * u.norm()),
           "dirs": {}}
    for name, v in (("u", u), ("d_hat", d_hat)):
        rows = {e: {"eps": e} for e in eps_list}
        for sgn, key in ((+1, "plus"), (-1, "minus")):
            start = (fold.x, fold.t, u)
            for e in eps_list:                                    # continuation in eps
                f, gf = guided_fold(field, v, sgn * e, start, args.newton_tol)
                if f.converged:
                    reg, lam2 = regular(gf, f)
                    rows[e][f"dt_{key}"] = float(f.t) - t_star
                    rows[e][f"reg_{key}"] = reg
                    rows[e][f"lam2_{key}"] = lam2
                    rows[e][f"dx_{key}"] = float(torch.linalg.norm(f.x - fold.x))
                    start = (f.x, f.t, f.v if hasattr(f, "v") else u)
                else:
                    rows[e][f"dt_{key}"] = float("nan")
                    rows[e][f"reg_{key}"] = False
        for e in eps_list:
            r = rows[e]
            r["dt_lin"] = -e * float(l @ v) / A
            r["dt_lin_right"] = -e * float(u @ v) / A_r      # same formula with the RIGHT null vector
            r["dt_odd"] = 0.5 * (r["dt_plus"] - r["dt_minus"])
            r["dt_even"] = 0.5 * (r["dt_plus"] + r["dt_minus"])
            r["relerr_odd"] = (r["dt_odd"] - r["dt_lin"]) / abs(r["dt_lin"]) if abs(r["dt_lin"]) > 0 else float("nan")
        res["dirs"][name] = [rows[e] for e in eps_list]
    for ru, rd in zip(res["dirs"]["u"], res["dirs"]["d_hat"]):
        ru["ratio_u_over_d"] = ru["dt_odd"] / rd["dt_odd"] if rd["dt_odd"] not in (0.0,) else float("nan")
    return res, None


def plot_pair(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    for name, c, lab in (("u", C_U, "kernel direction $u$"), ("d_hat", C_D, r"Fisher direction $\hat d$")):
        R = res["dirs"][name]
        e = np.array([r["eps"] for r in R])
        ax.plot(e, np.abs([r["dt_lin"] for r in R]), color=c, lw=1, ls="--")
        ax.plot(e, np.abs([r["dt_plus"] for r in R]), "o", color=c, ms=6 * MS, mec="white", label=f"{lab}, $+\\varepsilon$")
        ax.plot(e, np.abs([r["dt_minus"] for r in R]), "s", color=c, ms=8 * MS, mfc="none", mew=1.4, label=f"{lab}, $-\\varepsilon$")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"guidance strength $\varepsilon$")
    ax.set_ylabel(r"$|\delta t^*|$")
    ax.set_title(f"{res['names'][0]} / {res['names'][1]}: t* = {res['t_star']:.4g}, "
                 f"$\\Delta_{{\\mathrm{{FS}}}}$ = {res['Delta_deg']:.1f}°, constant in t\ndashed: first-order prediction", fontsize=8.5)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_summary(rows, path, label=False):
    """All pairs: measured ratio dt(u)/dt(d_hat) vs prediction, and dt(u) vs dt(d_hat)."""
    if not rows:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.3))
    rp = np.array([r["ratio_pred"] for r in rows]); rm = np.array([r["ratio"] for r in rows])
    rr = np.array([r["ratio_pred_right"] for r in rows])          # right vector: = 1/cos Delta
    allv = np.concatenate([rp, rm, rr[np.isfinite(rr)]])
    lo, hi = allv.min(), allv.max()
    pad = 0.03 * (hi - lo + 1e-9)
    ax1.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=MUTED, lw=0.8, zorder=1)
    # right null vector r = u: blue dots;  left null vector l: orange triangles (they coincide if J = J^T)
    ax1.scatter(rr, rm, s=28 * MS ** 2, marker="o", color=C_U, edgecolor="white", zorder=3,
                label=r"right null vector: $\langle r,u\rangle/\langle r,\hat d\rangle = 1/\cos\Delta_{\mathrm{FS}}$")
    ax1.scatter(rp, rm, s=40 * MS ** 2, marker="^", facecolor="none", edgecolor=C_D, linewidth=1.3, zorder=4,
                label=r"left null vector: $\langle l,u\rangle/\langle l,\hat d\rangle$")
    ax1.legend(fontsize=7, frameon=False, loc="upper left")
    if label:
        for r in rows:
            ax1.annotate(r["pair"], (r["ratio_pred"], r["ratio"]), xytext=(3, 2), textcoords="offset points", fontsize=6)
    ax1.set_xlabel(r"predicted ratio")
    ax1.set_ylabel(r"measured $\delta t^*(u)/\delta t^*(\hat d)$")
    ax1.set_title(f"leverage ratio, {len(rows)} pairs (smallest eps)", fontsize=9)
    D = np.array([r["Delta_deg"] for r in rows])
    g = np.linspace(0, max(D.max(), 1.0) * 1.03, 200)
    ax2.plot(g, 1 / np.cos(np.radians(g)), color=MUTED, lw=1, zorder=1)
    ax2.scatter(D, rr, s=28 * MS ** 2, marker="o", color=C_U, edgecolor="white", zorder=3,
                label=r"right null vector: $1/\cos\Delta_{\mathrm{FS}}$")
    ax2.scatter(D, rp, s=40 * MS ** 2, marker="^", facecolor="none", edgecolor=C_D, linewidth=1.3, zorder=4,
                label=r"left null vector: $\langle l,u\rangle/\langle l,\hat d\rangle$")
    if label:
        for r, x_, y_ in zip(rows, D, rm):
            ax2.annotate(r["pair"], (x_, y_), xytext=(3, 2), textcoords="offset points", fontsize=6)
    ax2.set_xlabel(r"$\Delta_{\mathrm{FS}}$ (degrees)")
    ax2.set_ylabel(r"$\delta t^*(u)/\delta t^*(\hat d)$")
    ax2.legend(fontsize=7, frameon=False, loc="upper left")
    ax2.set_title("leverage ratio vs angle", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_md(res, path):
    lines = [f"# Delta t*: {res['names'][0]} / {res['names'][1]} ({res['backend']})", "",
             f"t* = {res['t_star']:.6g}, <l, d_t S> = {res['A_l']:.4g}, Delta = {res['Delta_deg']:.2f} deg, "
             f"predicted ratio dt(u)/dt(d_hat) = {res['pred_ratio']:.5g} (1/cos Delta = {1 / res['cos_Delta']:.5g})", ""]
    cols = ["eps", "dt_plus", "dt_minus", "dt_odd", "dt_lin", "relerr_odd", "dt_even", "reg_plus", "reg_minus"]
    for name in ("u", "d_hat"):
        lines += [f"## v = {name}", "", md_table(res["dirs"][name], cols), ""]
    lines += ["## ratio", "", md_table([{"eps": r["eps"], "ratio_u_over_d": r["ratio_u_over_d"]}
                                       for r in res["dirs"]["u"]], ["eps", "ratio_u_over_d"]), ""]
    open(path, "w").write("\n".join(lines))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", choices=["empirical", "learned"], default="empirical")
    p.add_argument("--data", default="data/fmnist_pca30.pt")
    p.add_argument("--ckpt", default=None)
    p.add_argument("--pairs", default="5,7;7,0;0,6;1,0;2,0;4,8;6,8;2,1;2,7;6,9;1,7",
                   help="'a,b;c,d;...' or 'all' (the 45 pairs)")
    p.add_argument("--marker-scale", type=float, default=1.6, help="size of the dots (1 = the old size)")
    p.add_argument("--bold", action="store_true", help="all text of the figures in bold")
    p.add_argument("--label-pairs", action="store_true", help="write the pair next to each point of the summary")
    p.add_argument("--skip-existing", action="store_true", help="reuse delta_t_<a>_<b>.json already in --out")
    p.add_argument("--fold-dir", default=None, help="folder with pair_<a>_<b>.json (default results/pairs_<backend>)")
    p.add_argument("--eps", default="1e-3", help="absolute guidance strengths (|v| = 1), comma-separated")
    p.add_argument("--tau", default=None,
                   help="e.g. 1e-4,1e-3,1e-2: eps per pair such that the predicted |Delta t| along u is "
                        "tau t* (overrides --eps)")
    p.add_argument("--out", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--n-per-class", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    add_fold_args(p)
    args = p.parse_args(argv)
    args.eps = [float(z) for z in args.eps.split(",")]
    args.tau = None if args.tau is None else [float(z) for z in args.tau.split(",")]
    args.fold_dir = args.fold_dir or f"results/pairs_{args.backend}"
    set_seed(args.seed)
    set_bold(args.bold)
    global MS
    MS = args.marker_scale
    device = get_device(args.device)
    out = args.out or f"results/delta_t_{args.backend}"
    os.makedirs(out, exist_ok=True)
    data, Z, y, names_all, model, counts = load_backend(args, device)

    if args.pairs == "all":
        args.pairs = ";".join(f"{i},{j}" for i in range(10) for j in range(i + 1, 10))
    summary = []
    for P in [s for s in args.pairs.split(";") if s.strip()]:
        a, b = (int(z) for z in P.split(","))
        jpath = os.path.join(out, f"delta_t_{a}_{b}.json")
        try:
            if args.skip_existing and os.path.exists(jpath):
                res, err = _floats(load_json(jpath)), None
            else:
                res, err = run_pair(args, a, b, Z, y, names_all, model, counts, device)
        except Exception as ex:                                   # keep going on the other pairs
            res, err = None, f"error: {ex!r}"
        if res is None:
            print(f"{names_all[a]} / {names_all[b]}: skipped, {err}")
            summary.append({"pair": P, "names": f"{names_all[a]} / {names_all[b]}", "note": err})
            continue
        tag = f"{a}_{b}"
        save_json(res, jpath)
        write_md(res, os.path.join(out, f"delta_t_{tag}.md"))
        plot_pair(res, os.path.join(out, f"delta_t_{tag}.png"))
        ru, rd = res["dirs"]["u"][0], res["dirs"]["d_hat"][0]
        row = {"pair": P, "names": f"{res['names'][0]} / {res['names'][1]}", "t_star": res["t_star"],
               "Delta_deg": res["Delta_deg"], "eps": ru["eps"], "dt_u": ru["dt_odd"], "dt_u_lin": ru["dt_lin"],
               "dt_d": rd["dt_odd"], "dt_d_lin": rd["dt_lin"], "ratio": ru["ratio_u_over_d"],
               "ratio_pred": res["pred_ratio"],
               "ratio_pred_right": res.get("pred_ratio_right", 1.0 / res["cos_Delta"]),   # older files: 1/cos Delta
               "slope_u_lin": ru["dt_lin"] / ru["eps"], "slope_d_lin": rd["dt_lin"] / rd["eps"],
               "slope_u_lin_right": ru.get("dt_lin_right", float("nan")) / ru["eps"],
               "slope_d_lin_right": rd.get("dt_lin_right", float("nan")) / rd["eps"],
               "cos_l_u": res.get("cos_l_u", float("nan")), "slope_u": ru["dt_odd"] / ru["eps"],
               "slope_d": rd["dt_odd"] / rd["eps"], "note": ""}
        summary.append(row)
        print(f"{row['names']}: t* = {row['t_star']:.4g}, Delta = {row['Delta_deg']:.1f} deg | eps = {row['eps']:g}: "
              f"dt(u) = {row['dt_u']:+.4g} (lin {row['dt_u_lin']:+.4g}), dt(d) = {row['dt_d']:+.4g} "
              f"(lin {row['dt_d_lin']:+.4g}), ratio {row['ratio']:.4f} vs {row['ratio_pred']:.4f}")
        print(f"    slopes dt*/deps: u {row['slope_u']:+.4g} (left {row['slope_u_lin']:+.4g}, right "
              f"{row['slope_u_lin_right']:+.4g}), d_hat {row['slope_d']:+.4g} (left {row['slope_d_lin']:+.4g}, "
              f"right {row['slope_d_lin_right']:+.4g}); ratio with the right vector {row['ratio_pred_right']:.4f} "
              f"(= 1/cos Delta); cos(l, u) = {row['cos_l_u']:.4f}")
    cols = ["pair", "names", "t_star", "Delta_deg", "eps", "slope_u", "slope_u_lin", "slope_u_lin_right", "slope_d",
            "slope_d_lin", "slope_d_lin_right", "ratio", "ratio_pred", "ratio_pred_right", "cos_l_u", "note"]
    with open(os.path.join(out, "delta_t_summary.md"), "w") as f:
        f.write(f"# Delta t* for guidance along u and d_hat ({args.backend}, constant guidance)\n\n"
                "slope_* = dt*/deps, dt_* = antisymmetric measured shift at the smallest eps, dt_*_lin = first-order prediction; "
                "ratio = dt_u / dt_d, ratio_pred = <l,u>/<l,d_hat>.  *_right: the same first-order formula with the "
                "RIGHT null vector r = u, slope = -<r,v>/<r,d_t S>, ratio = 1/cos Delta (correct only if J is "
                "symmetric).  cos_l_u = cosine between the left and right null vectors.  "
                "Per-eps tables in delta_t_<a>_<b>.md.\n\n")
        f.write(md_table(summary, cols) + "\n")
    plot_summary([r for r in summary if "dt_u" in r], os.path.join(out, "delta_t_summary.png"), args.label_pairs)
    print(f"\ntables and figures in {out}/")


if __name__ == "__main__":
    main()
