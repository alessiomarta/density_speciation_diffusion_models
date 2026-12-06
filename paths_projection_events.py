"""
paths_projection_events.py -- the plot of paths_projection.py repeated at EVERY fold of a pair,
i.e. at every time at which the Hessian of log p_t is degenerate at a newly created maximum.

    # 1. list the folds (mode-creating events) of the pair in reverse time
    python scan_folds.py --backend empirical --data data/fmnist_pca30.pt --pair 6,9 --max-events 8
    # 2. one set of paths, projected on the critical plane of each fold
    python paths_projection_events.py --backend empirical --data data/fmnist_pca30.pt --pair 6,9 \
        --scan-json results/scan_empirical/scan_6_9.json --events all --n-paths 100 --n-images 20

Without --scan-json, scan_folds.py is run first (same --backend/--data/--pair, --scan-t-min,
--max-events) and its JSON is used.

What it does
------------
1. Folds.  Events of scan_folds.py (each: newborn maximum, Newton on the extended system
   [S=0, Jv=0, |v|=1] -> (x*_k, t*_k, u_k)).  Each fold is re-polished by Newton here.  An event is
   SKIPPED when Newton failed, when the converged t* lies outside the bisection bracket of the event
   (Newton then converged to a different fold than the one bracketed; --keep-off-bracket keeps it),
   or when it duplicates an event already kept.
2. Paths.  ONE set of --n-paths reverse-SDE (or ODE) paths from N(0, I), t_start = max(4, 20 t*_1)
   -> t_end = min(t*_last/50, 1e-3), on a geometric grid refined around every t*_k (each t*_k and
   t_c,k below are exact grid points).  The same paths are shown in every fold's plane.
3. Branches of fold k.  Just after the fold, at t_c = t*_k (1 - eps) (eps clamped so that no other
   event lies in (t_c, t*_k)), two maxima matter:
      newborn : the maximum born at the fold = mean-shift at t_c started from x*_k
                (x*_k lies between the newborn maximum and the newborn saddle, in the newborn basin);
      parent  : the maximum on the other side of the newborn saddle = mean-shift at t_c from
                x*_k - s u_k, s = 3, 6, 12, ... times |newborn - x*_k|, until a different maximum.
   u_k is oriented so that the newborn maximum is at a > 0.
   Each path is labelled by its DESTINATION at t_c: mean-shift at t_c from its end point mapped to
   time t_c (alpha_{t_c}/alpha_{t_end} x_end, the convention of scan_folds.py for training seeds):
   'newborn', 'parent', or 'other' (a maximum not involved in this fold, e.g. the other class).
   Also recorded: the basin at t_c of the path's own state x(t_c) (commitment at t_c).
4. Plane of fold k through x*_k:  a = <x - x*_k, u_k>  (critical Hessian direction),
   b = <x - x*_k, e2_k>, e2_k perpendicular to u_k:
      --ydir prev-fold (default): direction from an earlier fold x*_j (--prev-event, --prev-scan-json),
                             rescaled to the scale of t*_k, to x*_k, u-component removed
      --ydir parent        : direction from x*_k to the parent maximum, u-component removed
                             (falls back to fisher if the parent maximum is not found)
      --ydir fisher        : Fisher direction of the pair (class a vs b), u-component removed
                             (natural for the first fold, little meaning for intra-class folds)
   --frame fold (default): coordinates in the frame of the fold,
                             a(t) = < (alpha_{t*}/alpha_t) x_t - x*, u >   (same for b)
      i.e. x_t is rescaled to the scale of time t*.  This removes the drift x_t ~ alpha_t x_0:
      the end points sit at alpha_{t*} x_0, where their branch is decided (mean-shift from
      alpha_{t_c} x_end), so a = 0 is the relevant threshold at every time, not only at t*.
      The rescaling blows up the noise at t >> t* (factor e^{t - t*}): plots start at
      t = 3 t* unless --t-window is given.
   --frame fixed: a(t) = < x_t - x*, u > (paths_projection.py); the threshold between the branches
      then moves with t (a = 0 only at t = t*), which makes the separation look diagonal.
   A second figure shows a(t) against t for the newborn and parent paths, with the AUC of a
   (P[a_newborn > a_parent]) as a function of t: the separation along u alone, in time.
5. Images of fold k: --n-images paths, chosen (--select branch, default) newborn first, then
   parent, then other (random within each group); or random / spread as in paths_projection.py.

Outputs (--out), tag = <a>_<b>, k = event number in the scan
   proj_ev<k>_paths_<tag>.png   paths in the plane of fold k: newborn branch (blue), parent branch
                                (orange), other (grey); selected paths numbered at their end point;
                                grey dots = positions at t*_k; x*_k in black
   proj_ev<k>_images_<tag>.png  final images of the selected paths, "#j (a, b)", frame = branch
   proj_ev<k>_coords_<tag>.csv  per selected path: branch, basin at t_c, final class, gamma_a,
                                final (a, b), (a, b) at t*_k, nearest training image and distance
   proj_events_<tag>.md/.json   per fold: t*, maxima count, Delta, branch counts, commitment at t_c
   proj_events_<tag>.npz        times, final points, branch labels (per fold)
Note: as t decreases the empirical p_t gets one maximum per training image (memorisation), so the
late folds are splits of tiny groups of images; few (often 0) of 100 paths take the newborn branch.
"""
from __future__ import annotations

import argparse
import csv
import math
import os

import numpy as np
import torch

from branches import branch_maxima, label_points
from common import DTYPE, alpha, get_device, load_json, md_table, save_json, set_seed, sym, tt, unit
from folds import fold_quantities, jac_x, solve_fold
from generate_paths import C_A, C_B, INK, MUTED, _plt, integrate, posterior_a, to_pixels
from run_pair_tests import add_fold_args, fold_cfg, load_backend, pair_fields

C_OTHER = "#bdbcb7"
PRE_COL = "#8a8984"                              # paths before the fold (--pre-window)
BRANCH_COL = {"newborn": C_A, "parent": C_B, "other": C_OTHER}


# =========================================================================== folds
def load_events(args, scan_js, field, device):
    """Polished folds of the scan, with the skip rules of the docstring."""
    kept, skipped = [], []
    for k, ev in enumerate(scan_js["events"], start=1):
        if args.events != "all" and k not in args.event_list:
            continue
        if not ev["newton_converged"]:
            skipped.append((k, "Newton failed in the scan"))
            continue
        x0 = torch.tensor(ev["x_fold"], dtype=DTYPE, device=device)
        t0 = torch.tensor(ev["t_fold"], dtype=DTYPE, device=device)
        _, V = torch.linalg.eigh(sym(jac_x(field, x0, t0)))
        fold = solve_fold(field, x0, t0, V[:, -1], tol=args.newton_tol)
        if not fold.converged:
            skipped.append((k, "Newton failed when re-polishing"))
            continue
        t = float(fold.t)
        lo, hi = ev["t_bracket"]
        if not (lo * (1 - args.bracket_tol) <= t <= hi * (1 + args.bracket_tol)) and not args.keep_off_bracket:
            skipped.append((k, f"t* = {t:.5g} outside the bracket [{lo:.5g}, {hi:.5g}]: Newton went to another fold"))
            continue
        dup = [j for j, f in kept if abs(float(f.t) - t) < 1e-6 * t
               and float(torch.linalg.norm(f.x - fold.x)) < 1e-5 * (1 + float(torch.linalg.norm(fold.x)))]
        if dup:
            skipped.append((k, f"duplicate of event {dup[0]}"))
            continue
        kept.append((k, fold))
    return kept, skipped


def make_grid(t_start, t_end, special, n_steps, n_refine):
    """Geometric grid t_start -> t_end, refined on [t/1.5, 1.5 t] around every special time,
    special times included exactly; decreasing."""
    parts = [np.geomspace(t_start, t_end, n_steps), np.asarray(special, dtype=float)]
    for t in special:
        parts.append(np.geomspace(min(1.5 * t, t_start), max(t / 1.5, t_end), n_refine))
    return np.unique(np.concatenate(parts))[::-1].copy()


# =========================================================================== main
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", choices=["empirical", "learned"], default="empirical")
    p.add_argument("--data", default="data/fmnist_pca30.pt")
    p.add_argument("--ckpt", default=None)
    p.add_argument("--pair", default="6,9")
    p.add_argument("--scan-json", default=None, help="scan_<a>_<b>.json of scan_folds.py (run it if missing)")
    p.add_argument("--scan-t-min", type=float, default=1e-2, help="only used when scan_folds.py is run here")
    p.add_argument("--max-events", type=int, default=8, help="only used when scan_folds.py is run here")
    p.add_argument("--events", default="all", help="'all' or event numbers of the scan, e.g. 1,2,3")
    p.add_argument("--keep-off-bracket", action="store_true")
    p.add_argument("--bracket-tol", type=float, default=0.02, help="relative slack on the bisection bracket")
    p.add_argument("--eps", type=float, default=2e-3, help="t_c = t*(1 - eps) for the branch labels")
    p.add_argument("--n-paths", type=int, default=100)
    p.add_argument("--n-images", type=int, default=20)
    p.add_argument("--select", choices=["branch", "random", "spread"], default="branch")
    p.add_argument("--ydir", choices=["prev-fold", "parent", "fisher"], default="prev-fold")
    p.add_argument("--pre-window", type=float, default=None,
                   help="plane figure: also draw the paths for t in [t*, W t*] (before the fold) in grey")
    p.add_argument("--prefer-window", action="store_true",
                   help="--select branch: pick first the paths that enter the --xlim/--ylim window after t*")
    p.add_argument("--max-newborn-images", type=int, default=None,
                   help="--select branch: at most this many newborn paths among the --n-images (rest: parent)")
    p.add_argument("--only-selected", action="store_true", help="plane figure: draw only the selected paths")
    p.add_argument("--no-endpoints", action="store_true", help="plane figure: no end-point dots and numbers")
    p.add_argument("--parent-a-neg", action="store_true",
                   help="--select branch: draw only parent paths that end at a < 0 (hides the parent paths "
                        "that end on the newborn side)")
    p.add_argument("--fold-marker-only", action="store_true",
                   help="plane figure: mark only the fold point x*, not the newborn / parent maxima")
    p.add_argument("--xlim", type=float, nargs=2, default=None, help="plane figure: x range, e.g. -2 2")
    p.add_argument("--ylim", type=float, nargs=2, default=None, help="plane figure: y range, e.g. -2 2")
    p.add_argument("--prev-event", type=int, default=1, help="prev-fold: the earlier fold (scan event number)")
    p.add_argument("--prev-scan-json", default=None, help="prev-fold: scan file of the earlier fold (default --scan-json)")
    p.add_argument("--frame", choices=["fold", "fixed"], default="fold",
                   help="fold: x_t rescaled by alpha_{t*}/alpha_t before projecting; fixed: raw x_t")
    p.add_argument("--plane-window", type=float, default=None,
                   help="plane figure: paths drawn for t <= W t*_k (default 1 in the fold frame, i.e. from t*)")
    p.add_argument("--a-vs-t-window", type=float, default=None,
                   help="a(t) figure: t <= W t*_k only (default: the whole simulation time)")
    p.add_argument("--hide-other", action="store_true", help="do not draw the paths of the 'other' maxima")
    p.add_argument("--max-parent-lines", type=int, default=None,
                   help="draw at most this many (unselected) parent-branch paths, to reduce overplotting")
    p.add_argument("--sampler", choices=["sde", "ode"], default="sde")
    p.add_argument("--t-start", type=float, default=None)
    p.add_argument("--t-end", type=float, default=None)
    p.add_argument("--n-steps", type=int, default=800)
    p.add_argument("--n-refine", type=int, default=150, help="extra grid points around EACH fold time")
    p.add_argument("--show-data", action="store_true",
                   help="also write proj_ev<k>_paths_<tag>_data.png with the training images in the background")
    p.add_argument("--data-classes", default=None,
                   help="classes of the background images, e.g. '6' (default: both classes of the pair)")
    p.add_argument("--t-window", type=float, default=None,
                   help="plot each path only for t <= W t*_k (hides the high-noise start of the paths)")
    p.add_argument("--image-cols", type=int, default=10)
    p.add_argument("--out", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--n-per-class", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    add_fold_args(p)
    args = p.parse_args(argv)
    args.event_list = [] if args.events == "all" else [int(z) for z in args.events.split(",")]

    set_seed(args.seed)
    device = get_device(args.device)
    out = args.out or f"results/projection_events_{args.backend}"
    os.makedirs(out, exist_ok=True)
    a, b = (int(z) for z in args.pair.split(","))
    tag = f"{a}_{b}"

    if args.scan_json is None:                                       # run the scan first
        import scan_folds
        scan_out = f"results/scan_{args.backend}"
        sargs = ["--backend", args.backend, "--data", args.data, "--pair", args.pair,
                 "--scan-t-min", str(args.scan_t_min), "--max-events", str(args.max_events), "--out", scan_out]
        if args.ckpt:
            sargs += ["--ckpt", args.ckpt]
        if args.device:
            sargs += ["--device", args.device]
        scan_folds.main(sargs)
        args.scan_json = os.path.join(scan_out, f"scan_{tag}.json")
    scan_js = load_json(args.scan_json)

    data, Z, y, names_all, model, counts = load_backend(args, device)
    names = [names_all[a], names_all[b]]
    F = pair_fields(args, a, b, Z, y, model, counts, len(names_all), device)
    field = F["pair"]
    cfg = fold_cfg(args)

    kept, skipped = load_events(args, scan_js, field, device)
    for k, why in skipped:
        print(f"event {k} skipped: {why}")
    if not kept:
        print("no fold to plot")
        raise SystemExit(3)
    t_all = sorted(float(e["t_fold"]) for e in scan_js["events"])        # every event, for the eps clamp
    print(f"{names[0]} / {names[1]}: folds kept " +
          ", ".join(f"#{k} (t* = {float(f.t):.5g})" for k, f in kept))

    # ---------------------------------------------------------------- per-fold frame (before paths)
    frames = []
    for k, fold in kept:
        t_s = float(fold.t)
        below = [t for t in t_all if t < t_s * (1 - 1e-9)]
        eps = args.eps if not below else min(args.eps, 0.5 * (1 - max(below) / t_s))
        t_c = t_s * (1 - eps)
        q = fold_quantities(field, fold)
        x_new, x_par, u = branch_maxima(field, fold, t_c, cfg, q["r"])
        if x_new is None:
            print(f"event {k}: newborn maximum not found at t_c = {t_c:.6g}; skipped")
            continue
        if args.ydir == "prev-fold":
            # direction from an earlier fold point to this one, both at the scale of t*_k (fold frame:
            # x*_j is rescaled by alpha_{t*_k} / alpha_{t*_j})
            evj = (load_json(args.prev_scan_json) if args.prev_scan_json else scan_js)["events"][args.prev_event - 1]
            xj = torch.tensor(evj["x_fold"], dtype=DTYPE, device=device)
            tj = torch.tensor(evj["t_fold"], dtype=DTYPE, device=device)
            _, Vj = torch.linalg.eigh(sym(jac_x(field, xj, tj)))
            fj = solve_fold(field, xj, tj, Vj[:, -1], tol=args.newton_tol)
            scale = math.exp(float(fj.t) - t_s)                 # alpha_{t*_k} / alpha_{t*_j}
            dgp = fold.x - scale * fj.x
            cosv = float(unit(dgp) @ u)
            print(f"  fold #{k}: direction from fold #{args.prev_event} (t* = {float(fj.t):.4g}) to fold #{k}: "
                  f"|x*_k - (alpha_k/alpha_j) x*_j| = {float(dgp.norm()):.3g}, angle with u = "
                  f"{math.degrees(math.acos(min(1.0, abs(cosv)))):.1f} deg (cos = {cosv:+.4f})")
            e2 = unit(dgp - (dgp @ u) * u)
            ylab = (fr"$b=\langle x-x^*,e_{{\mathrm{{prev}}}}\rangle$  (from fold #{args.prev_event} to fold #{k}"
                    r" $\perp u$)")
        elif args.ydir == "parent" and x_par is not None:
            dpar = x_par - fold.x
            e2 = unit(dpar - (dpar @ u) * u)
            ylab = r"$b=\langle x-x^*,e_\mathrm{par}\rangle$  (towards parent max $\perp u$)"
        else:
            from analysis import geometry_empirical, geometry_learned
            geom = (geometry_empirical(F["mix"], a, b, fold.x, fold.t, u) if args.backend == "empirical"
                    else geometry_learned(F["a"], F["b"], field, fold.x, fold.t, u))
            e2 = unit(geom["d_hat"] - (geom["d_hat"] @ u) * u)
            ylab = r"$b=\langle x-x^*,\hat d_\perp\rangle$  (Fisher direction $\perp u$)"
        ev = scan_js["events"][k - 1]
        frames.append({"k": k, "fold": fold, "t_star": t_s, "t_c": t_c, "eps": eps, "u": u, "e2": e2,
                       "ylab": ylab, "x_new": x_new, "x_par": x_par, "ev": ev,
                       "dist_new_par": float("nan") if x_par is None else float(torch.linalg.norm(x_par - x_new))})
        print(f"  fold #{k}: t* = {t_s:.6g}, t_c = {t_c:.6g}, |newborn - x*| = "
              f"{float(torch.linalg.norm(x_new - fold.x)):.3g}, parent {'found' if x_par is not None else 'NOT found'}")

    # ---------------------------------------------------------------- paths (once)
    t_first, t_last = max(f["t_star"] for f in frames), min(f["t_star"] for f in frames)
    t_start = args.t_start or max(4.0, 20 * t_first)
    t_end = args.t_end or min(t_last / 50, 1e-3)
    special = [f["t_star"] for f in frames] + [f["t_c"] for f in frames]
    ts = make_grid(t_start, t_end, special, args.n_steps, args.n_refine)
    gen = torch.Generator().manual_seed(args.seed)
    x_init = torch.randn(args.n_paths, Z.shape[1], generator=gen, dtype=DTYPE).to(device)
    X, T = integrate(field, x_init, ts, args.sampler, gen)               # (n_times, N, d)
    x_end = X[-1]
    g_end = posterior_a(F, args.backend, a, b, X[-1:], T[-1:]).cpu().numpy()[0]
    end_a = g_end > 0.5
    print(f"{args.n_paths} {args.sampler.upper()} paths, t = {T[0]:.3g} -> {T[-1]:.3g} ({len(T)} steps); "
          f"{int(end_a.sum())} end in {names[0]}, {int((~end_a).sum())} in {names[1]}")

    idx_pair = torch.cat([(y.cpu() == c).nonzero(as_tuple=True)[0] for c in (a, b)])
    Zp = Z[idx_pair.to(Z.device)].to(DTYPE)
    dcls = [a, b] if args.data_classes is None else [int(c) for c in args.data_classes.split(",")]
    Zd = Z[torch.cat([(y.cpu() == c).nonzero(as_tuple=True)[0] for c in dcls]).to(Z.device)].to(DTYPE)
    data_lab = " + ".join(names_all[c] for c in dcls)
    nn_d, nn_i = torch.cdist(x_end, Zp).min(1)
    nn_idx = idx_pair[nn_i.cpu()].numpy()
    nn_d = nn_d.cpu().numpy()

    imgs = None
    if "V" in data and "mu" in data and data["V"].shape[0] == 784:
        scale = float(data.get("scale", 1.0))
        imgs = to_pixels((x_end.cpu().numpy() / scale) @ data["V"].numpy().T, data["mu"].numpy(),
                         data.get("pixel_range", "pm1"))

    plt = _plt()
    from matplotlib.lines import Line2D
    rng = np.random.default_rng(args.seed)
    summary, npz = [], {"T": T, "x_end": x_end.cpu().numpy(), "end_in_a": end_a, "gamma_a_end": g_end}
    for fr in frames:
        k, fold, u, e2 = fr["k"], fr["fold"], fr["u"], fr["e2"]
        t_s, t_c = fr["t_star"], fr["t_c"]
        k_star = int(np.argmin(np.abs(T - t_s)))
        k_c = int(np.argmin(np.abs(T - t_c)))
        # destination of every path at t_c, and basin of its own state at t_c
        a_ratio = float(alpha(tt(t_c, x_end)) / alpha(tt(float(T[-1]), x_end)))
        dest = label_points(field, a_ratio * x_end, t_c, cfg, fr["x_new"], fr["x_par"])
        basin = label_points(field, X[k_c], t_c, cfg, fr["x_new"], fr["x_par"])
        if args.frame == "fold":
            resc = torch.as_tensor(np.exp(T - t_s), dtype=X.dtype, device=X.device)[:, None, None]
            Xf = resc * X
        else:
            Xf = X
        A_ = ((Xf - fold.x) @ u).cpu().numpy()
        B_ = ((Xf - fold.x) @ e2).cpu().numpy()
        del Xf
        isn, isp = dest == "newborn", dest == "parent"
        if isn.any() and isp.any():
            auc_t = np.array([(A_[m, isn][:, None] > A_[m, isp][None, :]).mean() for m in range(len(T))])
        else:
            auc_t = np.full(len(T), np.nan)
        tw = args.t_window if args.t_window is not None else (3.0 if args.frame == "fold" else None)
        pw = args.plane_window if args.plane_window is not None else (1.0 if args.frame == "fold" else tw)
        kp = 0 if pw is None else int(np.argmax(T <= pw * t_s * (1 + 1e-12)))   # first plotted time
        n_by = {c: int((dest == c).sum()) for c in ("newborn", "parent", "other", "unconverged")}
        inv = dest != "other"
        commit = float((basin[inv] == dest[inv]).mean()) if inv.any() else float("nan")

        # selection
        n_img = min(args.n_images, args.n_paths)
        if args.select == "branch":
            sel = []
            if args.prefer_window and (args.xlim or args.ylim):
                # paths that enter the plotted window after t* first (then the others), per branch
                xl = args.xlim or (-np.inf, np.inf)
                yl = args.ylim or (-np.inf, np.inf)
                Aw, Bw = A_[k_star:], B_[k_star:]
                inwin = ((Aw >= xl[0]) & (Aw <= xl[1]) & (Bw >= yl[0]) & (Bw <= yl[1])).any(0)
            else:
                inwin = np.zeros(len(dest), dtype=bool)
            for c in ("newborn", "parent", "other", "unconverged"):
                ids = rng.permutation(np.flatnonzero(dest == c))
                if c == "parent" and args.parent_a_neg:      # only parent paths ending at a < 0
                    ids = ids[A_[-1, ids] < 0]
                ids = np.concatenate([ids[inwin[ids]], ids[~inwin[ids]]])
                cap = n_img - len(sel)
                if c == "newborn" and args.max_newborn_images is not None:
                    cap = min(cap, args.max_newborn_images)
                sel += list(ids[:cap])
            sel = np.array(sel[:n_img])
        elif args.select == "random":
            sel = np.sort(rng.choice(args.n_paths, n_img, replace=False))
        else:
            order = np.argsort(A_[-1])
            sel = order[np.unique(np.linspace(0, args.n_paths - 1, n_img).round().astype(int))]
        sel = sel[np.lexsort((A_[-1][sel], [list(BRANCH_COL).index(d) if d in BRANCH_COL else 3 for d in dest[sel]]))]

        rows = [{"image": j + 1, "path": int(i), "branch": str(dest[i]), "basin_at_tc": str(basin[i]),
                 "final_class": names[0] if end_a[i] else names[1], "gamma_a_end": float(g_end[i]),
                 "a_end": float(A_[-1, i]), "b_end": float(B_[-1, i]),
                 "a_at_tstar": float(A_[k_star, i]), "b_at_tstar": float(B_[k_star, i]),
                 "dist_nearest_train": float(nn_d[i]), "nearest_train_index": int(nn_idx[i])}
                for j, i in enumerate(sel)]
        with open(os.path.join(out, f"proj_ev{k}_coords_{tag}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

        ev = fr["ev"]
        head = (f"fold #{k}: t* = {t_s:.4g}, maxima {ev['n_maxima_above']}->{ev['n_maxima_below']}, "
                f"gamma_{names[0]} newborn {ev['gamma_a_newborn']:.3g}")
        print(f"\n{head}; paths -> newborn {n_by['newborn']}, parent {n_by['parent']}, other {n_by['other']}"
              + (f", unconverged {n_by['unconverged']}" if n_by["unconverged"] else "")
              + f"; commitment at t_c {commit:.2f}")
        if isn.any() and isp.any():
            print(f"  end points ({args.frame} frame): newborn with a > 0: {(A_[-1, isn] > 0).mean():.2f}, "
                  f"parent with a < 0: {(A_[-1, isp] < 0).mean():.2f}; AUC of a at t* {auc_t[k_star]:.3f}, end {auc_t[-1]:.3f}")
        print("  #   path  branch    final class      a_end      b_end    a(t*)    b(t*)")
        for r in rows:
            print(f"  {r['image']:<3d} {r['path']:<5d} {r['branch']:<9s} {r['final_class'][:12]:<12s} "
                  f"{r['a_end']:+9.3f} {r['b_end']:+9.3f} {r['a_at_tstar']:+8.3f} {r['b_at_tstar']:+8.3f}")

        # plane figure: without the training images, and (--show-data) a second one with them
        for with_data in ([False, True] if args.show_data else [False]):
            fig, ax = plt.subplots(figsize=(6.4, 5.4))
            if with_data:
                zs = math.exp(-t_s) if args.frame == "fold" else 1.0       # data at the scale of t*
                P = ((zs * Zd - fold.x) @ torch.stack([u, e2], 1)).cpu().numpy()
                ax.scatter(P[:, 0], P[:, 1], s=3, color="#cfcdc6", zorder=1, rasterized=True)
            selset = set(int(i) for i in sel)
            drawn = {c: np.flatnonzero(dest == c) for c in ("other", "unconverged", "parent", "newborn")}
            if args.hide_other:
                drawn["other"] = drawn["unconverged"] = np.array([], dtype=int)
            if args.max_parent_lines is not None:
                drawn["parent"] = rng.permutation(drawn["parent"])[: args.max_parent_lines]
            if args.only_selected:                 # only the --n-images selected paths
                drawn = {c: np.array([], dtype=int) for c in drawn}
            for c, lw, al, z in (("other", 0.4, 0.5, 2), ("unconverged", 0.4, 0.5, 2),
                                 ("parent", 0.5, 0.45, 3), ("newborn", 0.6, 0.6, 3)):
                for i in drawn[c]:
                    if int(i) not in selset:
                        ax.plot(A_[kp:, i], B_[kp:, i], color=BRANCH_COL.get(c, C_OTHER), lw=lw, alpha=al, zorder=z)
            if args.pre_window:                   # the same paths before the fold, t in [t*, W t*], in grey
                kpre = int(np.argmax(T <= args.pre_window * t_s * (1 + 1e-12)))
                for c in ("other", "unconverged", "parent", "newborn"):
                    for i in drawn[c]:
                        ax.plot(A_[kpre:k_star + 1, i], B_[kpre:k_star + 1, i], color=PRE_COL, lw=0.5, alpha=0.5, zorder=1.5)
                for i in sel:
                    ax.plot(A_[kpre:k_star + 1, i], B_[kpre:k_star + 1, i], color=PRE_COL, lw=0.8, alpha=0.8, zorder=1.6)
            for j, i in enumerate(sel):
                c = BRANCH_COL.get(dest[i], C_OTHER)
                ax.plot(A_[kp:, i], B_[kp:, i], color=c, lw=1.1, alpha=0.95, zorder=4)
                if not args.no_endpoints:
                    ax.scatter([A_[-1, i]], [B_[-1, i]], s=36, color=c, edgecolor="white", linewidth=0.8, zorder=6)
                    ax.annotate(str(j + 1), (A_[-1, i], B_[-1, i]), xytext=(4, 3), textcoords="offset points",
                                fontsize=7, color=INK, zorder=7)
            shown = np.concatenate([drawn[c] for c in drawn] + [np.asarray(sel, dtype=int)]).astype(int)
            shown = np.unique(shown)                          # t* positions only of the paths drawn
            ax.scatter(A_[k_star, shown], B_[k_star, shown], s=6, color=MUTED, zorder=5)
            for xm, lab in ((fr["x_new"], "newborn max"), (fr["x_par"], "parent max")):
                if xm is not None and not args.fold_marker_only:
                    pa, pb = float((xm - fold.x) @ u), float((xm - fold.x) @ e2)
                    ax.scatter([pa], [pb], marker="^", s=50, color=INK, edgecolor="white", zorder=8)
                    ax.annotate(f"{lab} ($t_c$)", (pa, pb), xytext=(5, 6), textcoords="offset points", fontsize=7)
            ax.scatter([0], [0], s=46, color=INK, edgecolor="white", linewidth=1.2, zorder=8)
            ax.annotate(r"$x^*$", (0, 0), xytext=(-14, -12), textcoords="offset points", fontsize=9)
            handles = [Line2D([], [], color=C_A, label=f"newborn branch ({n_by['newborn']})"),
                       Line2D([], [], color=C_B, label=f"parent branch ({n_by['parent']})"),
                       Line2D([], [], marker="o", ls="", color=MUTED, ms=3, label=r"position at $t^*$")]
            if args.pre_window:
                handles.append(Line2D([], [], color=PRE_COL, label=fr"before the fold ($t^* < t \leq {args.pre_window:g}\,t^*$)"))
            if not args.hide_other:
                handles.insert(2, Line2D([], [], color=C_OTHER, label=f"other maxima ({n_by['other']})"))
            if with_data:
                handles.append(Line2D([], [], marker="o", ls="", color="#cfcdc6", ms=3,
                                      label="training images: " + data_lab + r" ($\times\alpha_{t^*}$)"
                                      if args.frame == "fold" else "training images: " + data_lab))
            ax.legend(handles=handles, fontsize=7, frameon=False, loc="best")
            ax.set_xlabel((r"$a=\langle \frac{\alpha_{t^*}}{\alpha_t}x_t-x^*,u\rangle$" if args.frame == "fold"
                           else r"$a=\langle x_t-x^*,u\rangle$") + "  (critical Hessian direction, newborn at $a>0$)")
            ax.set_ylabel(fr["ylab"])
            ax.set_title(f"{names[0]} / {names[1]}, {head}", fontsize=8.5)
            if args.xlim:
                ax.set_xlim(*args.xlim)
            if args.ylim:
                ax.set_ylim(*args.ylim)
            fig.tight_layout()
            fig.savefig(os.path.join(out, f"proj_ev{k}_paths_{tag}{'_data' if with_data else ''}.png"))
            plt.close(fig)

        # a(t) against t, and the AUC of a between the two branches
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.4, 5.6), sharex=True,
                                       gridspec_kw={"height_ratios": [3, 1.3]})
        lp = drawn["parent"] if args.max_parent_lines is not None else np.flatnonzero(isp)
        ka = 0 if args.a_vs_t_window is None else int(np.argmax(T <= args.a_vs_t_window * t_s))
        for i in lp:
            ax1.plot(T[ka:], A_[ka:, i], color=C_B, lw=0.4, alpha=0.35)
        for i in np.flatnonzero(isn):
            ax1.plot(T[ka:], A_[ka:, i], color=C_A, lw=0.9, alpha=0.9)
        amax = float(np.abs(A_[ka:][:, np.concatenate([lp, np.flatnonzero(isn)]).astype(int)]).max())
        if args.frame == "fold" and amax > 30:
            # fold frame: the rescaling alpha_{t*}/alpha_t = e^{t - t*} blows the noise up at t >> t*;
            # symlog keeps |a| <= 10 linear (the region of the fold) and compresses the early part
            ax1.set_yscale("symlog", linthresh=10, linscale=5)
        for axx in (ax1, ax2):
            axx.axvline(t_s, color=INK, lw=0.8, ls=":")
        ax1.axhline(0, color=MUTED, lw=0.6)
        ax1.set_ylabel(r"$a(t)=\langle \frac{\alpha_{t^*}}{\alpha_t}x_t-x^*,u\rangle$" if args.frame == "fold"
                       else r"$a(t)=\langle x_t-x^*,u\rangle$")
        ax1.set_title(f"{names[0]} / {names[1]}, fold #{k}: newborn ({int(isn.sum())}) vs parent ({int(isp.sum())}) "
                      f"paths along u", fontsize=8.5)
        ax2.plot(T[ka:], auc_t[ka:], color=INK, lw=1.2)
        ax2.axhline(0.5, color=MUTED, lw=0.6)
        ax2.set_ylim(0.3, 1.02)
        ax2.set_ylabel("AUC of a", fontsize=8)
        ax2.set_xscale("log")
        ax2.invert_xaxis()
        ax2.set_xlabel(r"$t$ (reverse time $\rightarrow$); dotted: $t^*$")
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"proj_ev{k}_a_vs_t_{tag}.png"))
        plt.close(fig)

        # images
        if imgs is not None:
            ncol = min(args.image_cols, len(sel))
            nrow = int(math.ceil(len(sel) / ncol))
            fig, axs = plt.subplots(nrow, ncol, figsize=(1.05 * ncol, 1.38 * nrow + 0.4))
            axs = np.atleast_1d(axs).reshape(nrow, ncol)
            for m in range(nrow * ncol):
                axx = axs[m // ncol, m % ncol]
                axx.set_xticks([]); axx.set_yticks([]); axx.grid(False)
                if m >= len(sel):
                    axx.axis("off")
                    continue
                i = sel[m]
                axx.imshow(imgs[i], cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
                for sp in axx.spines.values():
                    sp.set_visible(True); sp.set_color(BRANCH_COL.get(dest[i], C_OTHER)); sp.set_linewidth(1.6)
                axx.set_title(f"#{m + 1} ({A_[-1, i]:.2f}, {B_[-1, i]:.2f})", fontsize=6)
            fig.suptitle(f"{names[0]} / {names[1]}, fold #{k} (t* = {t_s:.4g}): final images, #j (a, b); "
                         f"frame: blue newborn, orange parent, grey other", fontsize=8)
            fig.tight_layout()
            fig.savefig(os.path.join(out, f"proj_ev{k}_images_{tag}.png"))
            plt.close(fig)

        summary.append({"event": k, "t_star": t_s, "t_c": t_c,
                        "maxima": f"{ev['n_maxima_above']}->{ev['n_maxima_below']}",
                        "gamma_newborn": ev["gamma_a_newborn"], "gamma_parent": ev["gamma_a_parent"],
                        "Delta": ev.get("Delta_deg", float("nan")), "seeds_newborn": ev["seeds_to_newborn"],
                        "paths_newborn": n_by["newborn"], "paths_parent": n_by["parent"],
                        "paths_other": n_by["other"], "commitment_tc": commit,
                        "AUC_a_tstar": float(auc_t[k_star]), "AUC_a_end": float(auc_t[-1]),
                        "newborn_a_pos_end": float((A_[-1, isn] > 0).mean()) if isn.any() else float("nan"),
                        "parent_a_neg_end": float((A_[-1, isp] < 0).mean()) if isp.any() else float("nan"), "dist_newborn_parent": fr["dist_new_par"]})
        npz[f"ev{k}_branch"] = dest
        npz[f"ev{k}_basin_tc"] = basin
        npz[f"ev{k}_a"], npz[f"ev{k}_b"] = A_, B_
        npz[f"ev{k}_selected"] = sel
        npz[f"ev{k}_auc_a"] = auc_t

    np.savez_compressed(os.path.join(out, f"proj_events_{tag}.npz"), **npz)
    save_json({"pair": [a, b], "names": names, "scan_json": args.scan_json, "ydir": args.ydir, "frame": args.frame,
               "n_paths": args.n_paths, "skipped": [{"event": k, "reason": w} for k, w in skipped],
               "events": summary}, os.path.join(out, f"proj_events_{tag}.json"))
    with open(os.path.join(out, f"proj_events_{tag}.md"), "w") as f:
        f.write(f"# {names[0]} / {names[1]} ({args.backend}): {args.n_paths} paths at every fold\n\n")
        f.write(f"gamma = gamma_{names[0]}.  paths_* = destination of the paths at t_c = t*(1-eps); "
                "commitment_tc = fraction of newborn/parent paths already in that basin at t_c.\n\n")
        f.write(md_table(summary, list(summary[0].keys())) + "\n")
        for k, w in skipped:
            f.write(f"\n- event {k} skipped: {w}")
        f.write("\n")
    print(f"\nfigures, tables and data in {out}/ (proj_ev*_{tag}.*, proj_events_{tag}.*)")


if __name__ == "__main__":
    main()
