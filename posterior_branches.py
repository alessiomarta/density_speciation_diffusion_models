"""
posterior_branches.py -- class posterior gamma_a along the maxima of p_t on both sides of a fold:
the ORIGINAL branch (the maximum that exists before the fold, followed through it) and the NEW
branch (the maximum born at the fold), plus the fold saddle near t*.

    python posterior_branches.py --backend empirical --data data/fmnist_pca30.pt --pair 6,9 \
        --fold-json results/pairs_empirical/pair_6_9.json

Branches
   original : the single maximum at t_hi = --t-hi-factor * t* (mean-shift from the class means),
              continued down in t by Newton on S_t(x) = 0 restricted to the concave region
              (branches.original_branch): it cannot jump to another maximum, it stops if
              its own maximum disappears
   new      : near the fold, the critical curve through (x*, t*) parametrised by a = <x - x*, u>
              (branches.branch_through_fold): index-0 points = new maximum, index-1 points
              = fold saddle.  Below t*(1 - --t-window) the new maximum is continued in t by the same
              concave Newton as the original branch, on a grid dense near t*
   gamma_a  : P(class a | X_t = x) at each point (exact mixture posterior for the empirical score;
              least-squares estimate from the three network outputs for the learned score)

Later folds (--scan-json, --event k): event k of scan_folds.py (e.g. a split inside one class).
   original : the PARENT maximum of the fold, found at t_c = t*(1 - eps) on the far side of the new
              saddle (branches.branch_maxima), continued by concave Newton both UP in t
              (until it disappears, e.g. at its own birth) and DOWN to t_lo
   new      : as above
   A second panel shows the posterior of the NEWBORN GROUP instead of the class: the training images
   of the newborn's class whose rescaled point alpha_{t_c} x_i flows (mean-shift at t_c) to the
   newborn maximum; gamma_G(x, t) = sum_{i in G} w_i(x, t), w_i = softmax_i(-|x - alpha_t x_i|^2 / 2 sigma_t^2)
   over all training images of the pair.  gamma_class ~ 1 on both branches of an intra-class fold;
   gamma_G is the quantity that separates them.

Outputs (--out): posterior_branches_<a>_<b>.png / .pdf (gamma_a against t, reverse time to the right,
t* dotted), posterior_branches_<a>_<b>.csv (branch, t, gamma_a, index), .json summary.
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np
import torch

from branches import branch_maxima, branch_through_fold, continue_max, continue_max_grid, label_points, original_branch
from common import DTYPE, get_device, load_json, set_seed, sigma2, sym, tt
from folds import FoldConfig, find_modes, fold_quantities, jac_x, solve_fold
from generate_paths import posterior_a
from run_pair_tests import add_fold_args, find_fold, load_backend, pair_fields

C_ORIG, C_NEW, C_SAD, INK, MUTED = "#eb6834", "#2a78d6", "#8a8984", "#0b0b0b", "#8a8984"


def gamma_at(F, backend, a, b, x, t):
    return float(posterior_a(F, backend, a, b, x[None, None], np.array([t]))[0, 0])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", choices=["empirical", "learned"], default="empirical")
    p.add_argument("--data", default="data/fmnist_pca30.pt")
    p.add_argument("--ckpt", default=None)
    p.add_argument("--pair", default="6,9")
    p.add_argument("--fold-json", default=None)
    p.add_argument("--scan-json", default=None, help="scan_<a>_<b>.json of scan_folds.py (with --event)")
    p.add_argument("--event", type=int, default=None, help="event number in the scan (1 = first fold)")
    p.add_argument("--eps", type=float, default=1e-3, help="t_c = t*(1 - eps) for the parent / groups")
    p.add_argument("--t-lo", type=float, default=None, help="smallest t (default t*/20)")
    p.add_argument("--t-hi-factor", type=float, default=2.0, help="original branch starts at this * t*")
    p.add_argument("--t-window", type=float, default=0.05, help="relative t-window of the curve through the fold")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--xscale", choices=["log", "linear"], default="log")
    p.add_argument("--class-scale", choices=["linear", "log", "log1m"], default=None,
                   help="class-posterior panel: gamma (linear), gamma on a log axis (log), or 1 - gamma on a log axis (log1m); "
                        "default log1m for --event, linear otherwise")
    p.add_argument("--marker-scale", type=float, default=1.0)
    p.add_argument("--out", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--n-per-class", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    add_fold_args(p)
    args = p.parse_args(argv)
    if args.class_scale is None:
        args.class_scale = "log1m" if args.event else "linear"
    set_seed(args.seed)
    device = get_device(args.device)
    out = args.out or f"results/posterior_branches_{args.backend}"
    os.makedirs(out, exist_ok=True)
    data, Z, y, names_all, model, counts = load_backend(args, device)
    a, b = (int(z) for z in args.pair.split(","))
    names = [names_all[a], names_all[b]]
    F = pair_fields(args, a, b, Z, y, model, counts, len(names_all), device)
    field = F["pair"]

    if args.event is not None:
        ev = load_json(args.scan_json)["events"][args.event - 1]
        x0 = torch.tensor(ev["x_fold"], dtype=DTYPE, device=device)
        t0 = torch.tensor(ev["t_fold"], dtype=DTYPE, device=device)
        _, V = torch.linalg.eigh(sym(jac_x(field, x0, t0)))
        fold = solve_fold(field, x0, t0, V[:, -1], tol=args.newton_tol)
    elif args.fold_json:
        js = load_json(args.fold_json)
        x0 = torch.tensor(js["fold"]["x"], dtype=DTYPE, device=device)
        t0 = torch.tensor(js["fold"]["t"], dtype=DTYPE, device=device)
        _, V = torch.linalg.eigh(sym(jac_x(field, x0, t0)))
        fold = solve_fold(field, x0, t0, V[:, -1], tol=args.newton_tol)
    else:
        fold, info = find_fold(args, field, F, Z, y, a, b)
        if fold is None:
            raise SystemExit(f"no fold: {info.get('reason')}")
    t_star, x_star = float(fold.t), fold.x
    u = fold_quantities(field, fold)["r"]
    t_lo = args.t_lo or t_star / 20
    print(f"{names[0]} / {names[1]}: t* = {t_star:.5g}, Newton {'ok' if fold.converged else 'NOT converged'}")

    rows = []
    group = None
    # ------------------------------------------------ original branch
    if args.event is None:
        orig, stop = original_branch(field, F["means"], t_lo, args.t_hi_factor * t_star, n=args.n)
    else:
        cfg = FoldConfig()
        t_c = t_star * (1 - args.eps)
        x_new, x_par, u = branch_maxima(field, fold, t_c, cfg, u)
        if x_par is None:
            raise SystemExit("parent maximum not found")
        up, stop_up = continue_max_grid(field, x_par, t_c, np.geomspace(t_c, args.t_hi_factor * t_star, args.n + 1)[1:])
        down, stop = continue_max_grid(field, x_par, t_c, np.geomspace(t_c, t_lo, args.n + 1)[1:])
        orig = sorted(up + [(t_c, x_par.clone())] + down, key=lambda z: -z[0])
        print(f"parent (original) branch continued up to t = {orig[0][0]:.4g}"
              + (f" (disappears at t ~ {stop_up:.4g})" if stop_up else ""))
        # newborn group: images of the newborn's class flowing to the newborn maximum at t_c
        g_new = gamma_at(F, args.backend, a, b, x_new, t_c)
        c_new = a if g_new > 0.5 else b
        idx_c = (y == c_new).nonzero(as_tuple=True)[0]
        ac = float(np.exp(-t_c))
        labs = np.concatenate([label_points(field, ac * Z[idx_c[i:i + 1000]].to(DTYPE), t_c, cfg, x_new, x_par)
                               for i in range(0, len(idx_c), 1000)])
        idx_pair = torch.cat([(y == c).nonzero(as_tuple=True)[0] for c in (a, b)])
        Zp = Z[idx_pair].to(DTYPE)
        inG = torch.isin(idx_pair, idx_c[torch.as_tensor(labs == "newborn")])
        inP = torch.isin(idx_pair, idx_c[torch.as_tensor(labs == "parent")])
        group = {"class": names_all[c_new], "n_new": int(inG.sum()), "n_par": int(inP.sum()), "n_class": len(idx_c)}
        print(f"newborn group: {group['n_new']} of {len(idx_c)} {names_all[c_new]} images flow to the newborn "
              f"maximum at t_c, {group['n_par']} to the parent")

        def gamma_group(x, t, mask):
            s2 = float(sigma2(tt(t, x)))
            lw = -((x - float(np.exp(-t)) * Zp) ** 2).sum(1) / (2 * s2)
            return float(torch.softmax(lw, 0)[mask].sum())
    for t, x in orig:
        r = {"branch": "original", "t": t, "gamma_a": gamma_at(F, args.backend, a, b, x, t), "index": 0}
        if group:
            r["gamma_G"], r["gamma_P"] = gamma_group(x, t, inG), gamma_group(x, t, inP)
        rows.append(r)
    print(f"original branch: {len(orig)} points, t = {orig[0][0]:.3g} -> {orig[-1][0]:.3g}"
          + (f" (stopped at t = {stop:.4g})" if stop else ""))

    # ------------------------------------------------ curve through the fold: new maximum + saddle
    sig = float(sigma2(tt(t_star, x_star))) ** 0.5
    t_win = ((1 - args.t_window) * t_star, (1 + args.t_window) * t_star)
    pts = branch_through_fold(field, x_star, fold.t, u, 1.5 * sig, 60, t_win)
    near = []
    for q in pts:
        br = "new" if q["index"] == 0 else ("saddle" if q["index"] == 1 else f"index{q['index']}")
        g = gamma_at(F, args.backend, a, b, q["x"], q["t"])
        r = {"branch": br, "t": q["t"], "gamma_a": g, "index": q["index"]}
        if group:
            r["gamma_G"], r["gamma_P"] = gamma_group(q["x"], q["t"], inG), gamma_group(q["x"], q["t"], inP)
        rows.append(r)
        if br == "new":
            near.append(q)
    # orient: the new maximum lies on one side of a = 0; continue it from its lowest-t point
    if near:
        start = min(near, key=lambda q: q["t"])
        cont, stop_new = continue_max(field, start["x"], start["t"], t_lo, t_star, args.n)
    else:                                                    # fall back: mean-shift just below t*
        tc = t_star * (1 - 1e-3)
        M, ok = find_modes(field, x_star[None], tt(tc, x_star), FoldConfig())
        cont, stop_new = continue_max(field, M[0], tc, t_lo, t_star, args.n)
    for t, x in cont:
        r = {"branch": "new", "t": t, "gamma_a": gamma_at(F, args.backend, a, b, x, t), "index": 0}
        if group:
            r["gamma_G"], r["gamma_P"] = gamma_group(x, t, inG), gamma_group(x, t, inP)
        rows.append(r)
    print(f"new branch: {sum(r['branch'] == 'new' for r in rows)} points down to t = "
          f"{min(r['t'] for r in rows if r['branch'] == 'new'):.3g}" + (f" (stopped at t = {stop_new:.4g})" if stop_new else ""))
    g_fold = gamma_at(F, args.backend, a, b, x_star, t_star)
    gG_fold = gamma_group(x_star, t_star, inG) if group else None

    # ------------------------------------------------ outputs
    tag = f"{a}_{b}" + (f"_ev{args.event}" if args.event else "")
    with open(os.path.join(out, f"posterior_branches_{tag}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["branch", "t", "gamma_a", "index"] + (["gamma_G", "gamma_P"] if group else []))
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["branch"], -r["t"])))

    def series(br, key="gamma_a"):
        R = sorted([r for r in rows if r["branch"] == br], key=lambda r: -r["t"])
        return np.array([r["t"] for r in R]), np.array([r[key] for r in R])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    MS = args.marker_scale
    to, go = series("original")
    tn, gn = series("new")
    ts, gs = series("saddle")
    keys = [("gamma_a", fr"$\gamma_{{\mathrm{{{names[0].split('/')[0]}}}}}$ at the maximum", g_fold)]
    if group:
        keys.append(("gamma_G", r"$\gamma_{G}$ (newborn group) at the maximum", gG_fold))
    fig, axs = plt.subplots(1, len(keys), figsize=(6.0 * len(keys), 4.0), squeeze=False)
    orig_lab = "original branch (parent maximum)" if args.event else "original branch (maximum before the fold)"
    for ax, (key, ylab, gf) in zip(axs[0], keys):
        to, go = series("original", key)
        tn, gn = series("new", key)
        ts, gs = series("saddle", key)
        log1m = key == "gamma_a" and args.class_scale == "log1m"
        logg = key == "gamma_a" and args.class_scale == "log"
        if logg:
            floor = 1e-300
            go, gn, gs, gf = (np.maximum(go, floor), np.maximum(gn, floor), np.maximum(gs, floor), max(gf, floor))
        if log1m:                                  # 1 - gamma on a log axis: separates values all ~ 1
            floor = 1e-16
            go, gn, gs, gf = (np.maximum(1 - go, floor), np.maximum(1 - gn, floor),
                              np.maximum(1 - gs, floor), max(1 - gf, floor))
            ylab = "1 - " + ylab
        ax.plot(to, go, color=C_ORIG, lw=2, label=orig_lab)
        ax.plot(tn, gn, color=C_NEW, lw=2, label="new branch (maximum born at the fold)")
        if len(ts):
            ax.plot(ts, gs, color=C_SAD, lw=1.2, ls="--", label="fold saddle")
        ax.scatter([t_star], [gf], s=40 * MS ** 2, color=INK, zorder=5, label=r"fold $(x^*,t^*)$")
        ax.axvline(t_star, color=MUTED, lw=0.8, ls=":")
        ax.axhline(0.5, color=MUTED, lw=0.6)
        if log1m:
            ax.set_yscale("log")
            ax.set_ylim(1e-16, 1.5)
        elif logg:
            ax.set_yscale("log")
            ax.set_ylim(top=2.0)
        else:
            ax.set_ylim(-0.03, 1.03)
        ax.set_xscale(args.xscale)
        ax.invert_xaxis()
        ax.set_xlabel(r"$t$ (reverse time $\rightarrow$)")
        ax.set_ylabel(ylab)
        ax.legend(fontsize=7, frameon=False, loc="best")
    ev_txt = f", fold #{args.event}" if args.event else ""
    fig.suptitle(f"{names[0]} / {names[1]}{ev_txt}: posterior along the branches, $t^*$ = {t_star:.4f}"
                 + (f"; newborn group G = {group['n_new']} {group['class']} images" if group else ""), fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(out, f"posterior_branches_{tag}.png"), dpi=150)
    fig.savefig(os.path.join(out, f"posterior_branches_{tag}.pdf"))
    plt.close(fig)

    to, go = series("original")
    tn, gn = series("new")

    def at(t_arr, g_arr, t):
        return float(np.interp(t, t_arr[::-1], g_arr[::-1])) if len(t_arr) else float("nan")
    summ = {"pair": [a, b], "names": names, "event": args.event, "group": group, "gamma_G_fold": gG_fold,
            "t_star": t_star, "gamma_a_fold": g_fold,
            "original": {"gamma_a_at_t_hi": float(go[0]), "gamma_a_at_tstar": at(to, go, t_star),
                         "gamma_a_at_t_lo": float(go[-1]), "t_end": float(to[-1])},
            "new": {"gamma_a_near_tstar": float(gn[0]) if len(gn) else float("nan"),
                    "gamma_a_at_t_lo": float(gn[-1]) if len(gn) else float("nan"),
                    "t_end": float(tn[-1]) if len(tn) else float("nan")}}
    json.dump(summ, open(os.path.join(out, f"posterior_branches_{tag}.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
