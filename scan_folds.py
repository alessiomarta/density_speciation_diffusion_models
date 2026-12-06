"""
scan_folds.py -- all mode-creating events of a pair in reverse time (the "speciation tree").

    python scan_folds.py --backend empirical --data data/fmnist_pca30.pt --pair 0,6
    python scan_folds.py --backend learned --ckpt ckpt/score_pca30.pt --pair 0,6

run_pair_tests.py follows only the two maxima reached from the two class means, so it sees the
FIRST fold where those two seeds separate.  Here many seeds are used (the two class means plus
--n-seeds training images of the pair, half per class, each mapped to alpha_t x_i), so that
later splits -- e.g. the T-shirt side splitting again after Shirt got its own maximum -- are
seen too.

Procedure
---------
1. On a geometric t-grid from t_max down to t_min: mean-shift from every seed, distinct maxima,
   seeds per maximum, and gamma_a of each maximum.
2. Every grid interval where the number of maxima INCREASES (reverse time) brackets a
   mode-creating event; it is refined by bisection on the count.  The newborn maximum is the
   one just below the event farthest from every maximum just above it.  Newton on the
   extended system [S=0, Jv=0, |v|=1] from it gives the fold (x*, t*, u); then Test 1
   (spectrum) and the Test 3 geometry (delta_t, u || W^-1 d, Delta) are evaluated there.
   Count DECREASES (maxima disappearing as t decreases, possible for d >= 2) are recorded but
   not solved.  Changes accompanied by unconverged seeds are flagged as unreliable.
3. Class purity of each event: gamma_a of the newborn maximum and of its parent (the maximum
   just above the event that the newborn's seeds came from), and their log-odds gap.

Small t: the empirical measure has one maximum per training image as t -> 0 (memorisation),
so the count eventually grows like the number of seeds.  Choose --t-min above that regime, or
read the late events as memorisation; --max-events caps the number of Newton solves.

Outputs (--out): scan_<a>_<b>.json, scan_<a>_<b>.png (gamma_a of every maximum vs t, marker
area ~ seeds reaching it, fold events marked; number of maxima vs t), scan_<a>_<b>.md.
"""
from __future__ import annotations

import argparse
import math
import os

import numpy as np
import torch

from analysis import geometry_empirical, geometry_learned, spectrum_test
from common import DTYPE, alpha, get_device, md_table, save_json, set_seed, tt
from folds import FoldConfig, fold_quantities, jac_x, lam_max_sym, solve_fold, unique_modes
from run_pair_tests import add_fold_args, fold_cfg, gamma_fn, load_backend, logit, pair_fields

C_A, C_B, INK, MUTED = "#2a78d6", "#eb6834", "#0b0b0b", "#8a8984"


def state_at(field, seeds, t, cfg, gfn):
    tk = tt(t, seeds)
    U, counts, assign, n_unconv = unique_modes(field, alpha(tk) * seeds, tk, cfg)
    g = gfn(U, tk) if U.shape[0] else U[:0, 0]
    return {"t": float(t), "U": U, "counts": counts, "assign": assign, "n_unconv": n_unconv,
            "gamma": [float(v) for v in g], "n": int(U.shape[0])}


def refine_event(field, seeds, st_hi, st_lo, cfg, gfn, rtol, max_bisect=50):
    """Bisection keeping n(lo) > n(hi).  Returns the two bracketing states."""
    hi, lo = st_hi, st_lo
    for _ in range(max_bisect):
        if (hi["t"] - lo["t"]) < rtol * lo["t"]:
            break
        mid = state_at(field, seeds, math.sqrt(hi["t"] * lo["t"]), cfg, gfn)
        if mid["n"] > hi["n"]:
            lo = mid
        else:
            hi = mid
    return hi, lo


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", choices=["empirical", "learned"], required=True)
    p.add_argument("--data", default="data/fmnist_pca30.pt")
    p.add_argument("--ckpt", default=None)
    p.add_argument("--pair", default="0,6")
    p.add_argument("--scan-t-max", type=float, default=4.0)
    p.add_argument("--scan-t-min", type=float, default=1e-2)
    p.add_argument("--scan-n-grid", type=int, default=80)
    p.add_argument("--max-events", type=int, default=8)
    p.add_argument("--seed-classes", default=None,
                   help="take the seeds only from these classes of the pair, e.g. '9' (default: both, half each). "
                        "Folds whose maxima no seed reaches are invisible, so this isolates the splits of one class")
    p.add_argument("--out", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--n-per-class", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    add_fold_args(p)
    args = p.parse_args(argv)

    set_seed(args.seed)
    device = get_device(args.device)
    out = args.out or f"results/scan_{args.backend}"
    os.makedirs(out, exist_ok=True)
    data, Z, y, names_all, model, counts = load_backend(args, device)
    K = len(names_all)
    a, b = (int(z) for z in args.pair.split(","))
    names = [names_all[a], names_all[b]]
    F = pair_fields(args, a, b, Z, y, model, counts, K, device)
    field = F["pair"]
    gfn = gamma_fn(args.backend, F, a, b)
    cfg = fold_cfg(args)

    # seeds: the two class means + training images of the pair, half per class
    gen = torch.Generator().manual_seed(args.seed)
    picks = []
    scls = [a, b] if args.seed_classes is None else [int(c) for c in args.seed_classes.split(",")]
    for c in scls:
        idx = (y.cpu() == c).nonzero(as_tuple=True)[0]
        picks.append(idx[torch.randperm(idx.numel(), generator=gen)[: args.n_seeds // len(scls)]])
    mean_rows = [i for i, c in enumerate((a, b)) if c in scls]
    seeds = torch.cat([F["means"][mean_rows], Z[torch.cat(picks).to(Z.device)]]).to(DTYPE)
    seed_class = np.array([(a, b)[i] for i in mean_rows] + sum(([c] * len(pk) for c, pk in zip(scls, picks)), []))

    grid = np.geomspace(args.scan_t_max, args.scan_t_min, args.scan_n_grid)
    print(f"{names[0]} / {names[1]}: {seeds.shape[0]} seeds, {len(grid)} grid times "
          f"t = {grid[0]:.3g} -> {grid[-1]:.3g}")
    states = []
    stopped_early = None
    bad = 0
    for t in grid:
        st = state_at(field, seeds, t, cfg, gfn)
        states.append(st)
        print(f"  t = {t:8.4g}   maxima = {st['n']:3d}" + (f"   ({st['n_unconv']} seeds unconverged)" if st["n_unconv"] else ""))
        # counts from unconverged mean-shift are meaningless and each such grid time costs the full
        # iteration budget: stop after two consecutive times with more than half the seeds unconverged
        bad = bad + 1 if st["n_unconv"] > 0.5 * seeds.shape[0] else 0
        if bad >= 2:
            stopped_early = float(t)
            print(f"  scan stopped at t = {t:.4g}: more than half of the seeds do not converge (score too rough "
                  f"at small t?); later times are not scanned")
            break

    def process_event(shi, slo):
        """Newborn maximum, Newton fold, purity and Tests 1/3 for one bracketed event."""
        # newborn: maximum below the event farthest from every maximum above it
        D = torch.cdist(slo["U"], shi["U"])
        dmin = D.min(1).values
        j_new = int(torch.argmax(dmin))
        x0, t0 = slo["U"][j_new], tt(slo["t"], seeds)
        _, ev = torch.linalg.eigh(0.5 * (jac_x(field, x0, t0) + jac_x(field, x0, t0).T))
        fold = solve_fold(field, x0, t0, ev[:, -1], tol=args.newton_tol)
        # parent: the maximum above the event where the newborn's seeds were going
        seeds_new = (slo["assign"] == j_new).nonzero(as_tuple=True)[0]
        par = shi["assign"][seeds_new]
        par = par[par >= 0]
        j_par = int(torch.mode(par).values) if par.numel() else int(torch.argmin(D[j_new]))
        g_new, g_par = slo["gamma"][j_new], shi["gamma"][j_par]
        ev_rec = {
            "t_bracket": [slo["t"], shi["t"]], "t_fold": float(fold.t), "newton_converged": fold.converged,
            "x_fold": fold.x, "n_maxima_above": shi["n"], "n_maxima_below": slo["n"],
            "unreliable_count": bool(shi["n_unconv"] or slo["n_unconv"]),
            "gamma_a_newborn": g_new, "gamma_a_parent": g_par,
            "logodds_newborn": logit(g_new), "logodds_parent": logit(g_par),
            "logodds_gap": abs(logit(g_new) - logit(g_par)),
            "seeds_to_newborn": int(seeds_new.numel()),
            "seeds_to_newborn_by_class": {names[0]: int((seed_class[seeds_new.cpu().numpy()] == a).sum()),
                                          names[1]: int((seed_class[seeds_new.cpu().numpy()] == b).sum())},
        }
        if fold.converged:
            q0 = fold_quantities(field, fold)
            if args.backend == "empirical":
                geom = geometry_empirical(F["mix"], a, b, fold.x, fold.t, q0["r"])
            else:
                geom = geometry_learned(F["a"], F["b"], field, fold.x, fold.t, q0["r"])
            q = fold_quantities(field, fold, orient=geom["d_hat"])
            spec = spectrum_test(field, fold, q, W=geom["W"])
            ev_rec.update({"spectrum_pass": spec["pass"], "lambda2_rel": spec["lambda2_rel"],
                           "W_pd": geom["W_pd"], "delta_minus_1": geom["delta_minus_1"],
                           "sin_u_vs_Winv_d": geom["sin_u_vs_Winv_d"], "Delta_deg": geom["Delta_deg"],
                           "gamma_a_at_xstar": geom["gamma_a"]})
        events.append(ev_rec)
        print(f"  EVENT {len(events)}: t* = {float(fold.t):.5g} ({'Newton ok' if fold.converged else 'Newton FAILED'}), "
              f"maxima {shi['n']} -> {slo['n']}, gamma_{names[0]}: parent {g_par:.3f} -> newborn {g_new:.3f}, "
              f"log-odds gap {ev_rec['logodds_gap']:.2f}" + ("  [unconverged seeds]" if ev_rec["unreliable_count"] else ""))

    events, decreases = [], []
    for k in range(len(states) - 1):
        hi, lo = states[k], states[k + 1]
        if lo["n"] < hi["n"]:
            decreases.append({"t_hi": hi["t"], "t_lo": lo["t"], "n_hi": hi["n"], "n_lo": lo["n"]})
            continue
        # several events may fall in one grid interval: after each one, keep scanning the
        # rest of the interval, from the state just below the event down to `lo`
        cur = hi
        while lo["n"] > cur["n"] and len(events) < args.max_events:
            shi, slo = refine_event(field, seeds, cur, lo, cfg, gfn, args.bisect_rtol)
            process_event(shi, slo)
            if slo is lo or slo["t"] <= lo["t"]:
                break
            cur = slo

    # ---- figure: gamma of every maximum vs t + count vs t
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6})
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(6.4, 5.6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    for st in states:
        if st["n"]:
            ax.scatter([st["t"]] * st["n"], st["gamma"], s=[6 + 60 * c / seeds.shape[0] for c in st["counts"]],
                       c=[C_A if g > 0.5 else C_B for g in st["gamma"]], edgecolor="white", linewidth=0.4, zorder=3)
    last_lab = None
    for i, e in enumerate(events):
        ax.axvline(e["t_fold"], color=INK, ls="--", lw=0.8)
        ax2.axvline(e["t_fold"], color=INK, ls="--", lw=0.8)
        # label only events separated by > 15% in t from the previous label (they crowd at small t)
        if last_lab is None or last_lab / e["t_fold"] > 1.15:
            ax.annotate(f"{i + 1}", (e["t_fold"], 0.97), xycoords=("data", "axes fraction"), ha="right",
                        va="top", fontsize=7, xytext=(-2, 0), textcoords="offset points")
            last_lab = e["t_fold"]
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_ylim(-0.03, 1.03)
    ax.set_ylabel(fr"$\gamma_{{{names[0]}}}$ at each maximum of $p_t$")
    ax.set_title(f"{names[0]} / {names[1]}: maxima of the pair density in reverse time\n"
                 f"(marker area ~ seeds reaching it; numbers = event index in scan_*.md)", fontsize=9, pad=8)
    ax2.step([s["t"] for s in states], [s["n"] for s in states], where="post", color=INK, lw=1.2)
    ax2.set_ylabel("# maxima")
    ax2.set_xlabel("t   (reverse time runs right to left; dashed: located folds)")
    fig.tight_layout()
    tag = f"{a}_{b}"
    fig.savefig(os.path.join(out, f"scan_{tag}.png"))
    plt.close(fig)

    rows = [{"#": i + 1, "t*": e["t_fold"], "Newton": e["newton_converged"],
             "maxima": f"{e['n_maxima_above']}->{e['n_maxima_below']}",
             f"gamma parent": e["gamma_a_parent"], "gamma newborn": e["gamma_a_newborn"],
             "log-odds gap": e["logodds_gap"], "spectrum": e.get("spectrum_pass"),
             "W>0": e.get("W_pd"), "delta-1": e.get("delta_minus_1", float("nan")),
             "Delta": e.get("Delta_deg", float("nan")), "unreliable": e["unreliable_count"]} for i, e in enumerate(events)]
    table = md_table(rows, list(rows[0].keys())) if rows else "(no mode-creating events on the grid)"
    with open(os.path.join(out, f"scan_{tag}.md"), "w") as f:
        f.write(f"# {names[0]} / {names[1]} ({args.backend}); gamma = gamma_{names[0]}\n\n{table}\n")
    save_json({"pair": [a, b], "names": names, "backend": args.backend, "n_seeds": int(seeds.shape[0]),
               "grid": [{"t": s["t"], "n": s["n"], "gamma": s["gamma"], "counts": s["counts"],
                         "n_unconverged": s["n_unconv"]} for s in states],
               "events": events, "count_decreases": decreases, "stopped_early_at": stopped_early},
              os.path.join(out, f"scan_{tag}.json"))
    print("\n" + table)
    if decreases:
        print(f"\n{len(decreases)} interval(s) where the number of maxima DECREASES as t decreases (recorded, not solved)")


if __name__ == "__main__":
    main()
