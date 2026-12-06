"""
run_pair_tests.py -- Tests 1, 2, 3 on pairs of Fashion-MNIST classes.

    # exact empirical score of the training images of each pair
    python run_pair_tests.py --backend empirical --data data/fmnist_pca30.pt --out results/pairs_emp
    # learned set-conditioned score
    python run_pair_tests.py --backend learned --data data/fmnist_pca30.pt \
                             --ckpt ckpt/score_pca30.pt --out results/pairs_learned

For each pair (a, b), with p_0 = pi_a p_0(.|a) + pi_b p_0(.|b):
  * locate the first mode-creating fold in reverse time (folds.locate_fold);
  * Test 1 : spectrum of H (or of the learned Jacobian J) at the fold;
  * Test 3 : W, Fisher direction, delta_t = 1, u || W^{-1} d_hat, Kantorovich bound;
  * Test 2 : fold time shift under gradient perturbations along soft / Fisher / random /
             d_tS directions, at several magnitudes; leverage ratio soft/Fisher = 1/cos Delta.
One JSON per pair + summary.json / summary.md in --out.
"""
from __future__ import annotations

import argparse
import os
import time

import torch

from analysis import geometry_empirical, geometry_learned, spectrum_test, time_shift_test
from common import (ABSTRACT_PAIRS, DTYPE, POSTERIOR_NOTE, alpha, get_device, load_json, md_table, parse_floats,
                    parse_pairs, posterior_columns, save_json, set_seed)
from empirical import EmpiricalMixture
from fields import EmpiricalField, LearnedField
from folds import FoldConfig, first_fold_scan, fold_quantities, locate_fold


def add_fold_args(p: argparse.ArgumentParser):
    g = p.add_argument_group("fold location")
    g.add_argument("--t-max", type=float, default=4.0)
    g.add_argument("--t-min", type=float, default=1e-3)
    g.add_argument("--n-grid", type=int, default=60)
    g.add_argument("--merge-rtol", type=float, default=1e-6)
    g.add_argument("--bisect-rtol", type=float, default=1e-4)
    g.add_argument("--newton-tol", type=float, default=1e-11)
    g.add_argument("--ms-max-blocks", type=int, default=60)
    g.add_argument("--locate", choices=["scan", "means"], default="scan",
                   help="scan (default): FIRST mode-creating event, seen from many seeds (class means + "
                        "--n-seeds training images); means: first separation of the maxima reached from the "
                        "two class means (can skip the first event when a class mean lies in the basin of the "
                        "other class)")
    g.add_argument("--n-seeds", type=int, default=64, help="training images used as seeds by --locate scan")


def fold_cfg(args) -> FoldConfig:
    return FoldConfig(t_max=args.t_max, t_min=args.t_min, n_grid=args.n_grid, merge_rtol=args.merge_rtol,
                      bisect_rtol=args.bisect_rtol, newton_tol=args.newton_tol, ms_max_blocks=args.ms_max_blocks)


def load_backend(args, device):
    """Returns (data dict, Z, y, names, model|None, class_counts)."""
    data = torch.load(args.data, weights_only=False)
    Z = data["Z_train"].to(device, DTYPE)
    y = data["y_train"].long().to(device)
    names = data["class_names"]
    counts = torch.bincount(y.cpu(), minlength=len(names)).tolist()
    model = None
    if args.backend == "learned":
        from model import load_model
        if not args.ckpt:
            raise SystemExit("--ckpt is required for the learned backend")
        model, _ = load_model(args.ckpt, device)
    return data, Z, y, names, model, counts


def pair_fields(args, a, b, Z, y, model, counts, K, device):
    """Build the pair field and everything needed for the geometry, for either backend."""
    if args.backend == "empirical":
        mix = EmpiricalMixture(Z, y, [a, b], n_per_class=args.n_per_class, seed=args.seed, device=device)
        f_pair = EmpiricalField(mix, [(a, b)])
        means = torch.stack([mix.class_mean(a), mix.class_mean(b)])
        return {"mix": mix, "pair": f_pair, "means": means}
    f_pair = LearnedField(model, [a, b], K, counts)
    fa, fb = LearnedField(model, [a], K, counts), LearnedField(model, [b], K, counts)
    means = torch.stack([Z[y == a].mean(0), Z[y == b].mean(0)])
    return {"pair": f_pair, "a": fa, "b": fb, "means": means}


def pair_seeds(args, F, Z, y, a, b):
    """Seeds for --locate scan: the two class means + n_seeds training images (half per class),
    reproducible from --seed."""
    gen = torch.Generator().manual_seed(getattr(args, "seed", 0))
    picks = []
    for c in (a, b):
        idx = (y.cpu() == c).nonzero(as_tuple=True)[0]
        picks.append(idx[torch.randperm(idx.numel(), generator=gen)[: args.n_seeds // 2]])
    return torch.cat([F["means"], Z[torch.cat(picks).to(Z.device)]]).to(DTYPE)


def find_fold(args, field, F, Z, y, a, b, log=print):
    """Locate the speciation fold of `field` (the pair score, or any field built on the pair)
    with the method chosen by --locate.  Returns (FoldResult | None, info)."""
    cfg = fold_cfg(args)
    if getattr(args, "locate", "scan") == "means":
        fold, info = locate_fold(field, lambda t: alpha(t) * F["means"], cfg, ref=Z, log=log)
        info["method"] = "means"
        return fold, info
    return first_fold_scan(field, pair_seeds(args, F, Z, y, a, b), cfg, ref=Z, log=log)


def gamma_fn(backend, F, a, b):
    """x (B, d), t -> gamma_a(x) for the pair: exact for the empirical backend, least-squares
    estimate from S_pair = gamma_a S^a + gamma_b S^b for the learned one (clipped to [0,1])."""
    from fields import mixture_weight

    @torch.no_grad()
    def g(x, t):
        if backend == "empirical":
            La = F["mix"].logmass_mean(x, t, [a])[0]
            Lb = F["mix"].logmass_mean(x, t, [b])[0]
            return torch.sigmoid(La - Lb)
        return mixture_weight(F["pair"].score(x, t), F["a"].score(x, t), F["b"].score(x, t)).clamp(0, 1)
    return g


def logit(p, eps=1e-15):
    p = min(max(float(p), eps), 1 - eps)
    return float(torch.log(torch.tensor(p / (1 - p))))


def class_purity(gfn, info, fold, names):
    """How class-specific the two maxima involved in the fold are.

    --locate scan:  the newborn maximum just below the event and its parent just above it.
    --locate means: modes_at_t_lo[0] is reached from the class-a seed, [1] from the class-b seed,
                    just below the fold (t_lo).
    A class split shows as a large log-odds gap; gamma cannot approach 0/1 when the noise is
    large, so the gap, not the raw gamma, is the indicator.  Reported only: no pass/fail
    threshold is applied.  gamma_a_modes is [newborn, other] for scan, [from a, from b] for means."""
    if info.get("method") == "scan":
        nb, par = info["newborn"], info["parent"]
        g_new = float(gfn(nb[None], torch.tensor(info["t_lo"], dtype=nb.dtype, device=nb.device))[0])
        g_par = float(gfn(par[None], torch.tensor(info["t_hi"], dtype=par.dtype, device=par.device))[0])
        lo = [logit(g_new), logit(g_par)]
        return {"method": "scan", "gamma_a_modes": [g_new, g_par], "logodds_modes": lo,
                "logodds_gap": abs(lo[0] - lo[1]), "same_side": bool((lo[0] > 0) == (lo[1] > 0)),
                "newborn_index": 0, "newborn_reached_from": "scan seeds",
                "gamma_a_newborn": g_new, "gamma_a_other": g_par,
                "gamma_a_at_xstar": float(gfn(fold.x[None], fold.t)[0])}
    modes = info["modes_at_t_lo"]
    tl = torch.tensor(info["t_lo"], dtype=modes.dtype, device=modes.device)
    g = gfn(modes, tl)
    lo = [logit(v) for v in g]
    k = info["newborn_index"]
    return {"gamma_a_modes": [float(v) for v in g], "logodds_modes": lo,
            "logodds_gap": abs(lo[0] - lo[1]),
            "same_side": bool((lo[0] > 0) == (lo[1] > 0)),
            "newborn_index": k, "newborn_reached_from": f"{names[k]} mean",
            "gamma_a_newborn": float(g[k]), "gamma_a_other": float(g[1 - k]),
            "gamma_a_at_xstar": float(gfn(fold.x[None], fold.t)[0])}


def run_pair(args, a, b, ctx, log=print) -> dict:
    Z, y, model, counts, names, device = ctx["Z"], ctx["y"], ctx["model"], ctx["counts"], ctx["names"], ctx["device"]
    K = len(names)
    F = pair_fields(args, a, b, Z, y, model, counts, K, device)
    res = {"pair": [a, b], "names": [names[a], names[b]], "backend": args.backend}
    t0 = time.time()
    fold, info = find_fold(args, F["pair"], F, Z, y, a, b, log=log)
    res["locate"] = info
    if fold is None:
        res["found"] = False
        log(f"  no speciation detected: {info.get('reason')}")
        return res
    res["found"] = True
    res["fold"] = {"x": fold.x, "t": float(fold.t), "converged": fold.converged, "iters": fold.iters,
                   "res_S": fold.res_S, "res_Jv": fold.res_Jv}
    log(f"  fold at t*={float(fold.t):.6g}  (bracket [{info['t_lo']:.5g},{info['t_hi']:.5g}], "
        f"Newton {'ok' if fold.converged else 'NOT converged'} in {fold.iters} it)")
    cp = class_purity(gamma_fn(args.backend, F, a, b), info, fold, res["names"])
    res["class_purity"] = cp
    warn = "  [both maxima on the same side!]" if cp["same_side"] else ""
    if cp.get("method") == "scan":
        log(f"  first fold ({info['n_seeds']} seeds, maxima {info['n_maxima_above']} -> {info['n_maxima_below']}): "
            f"gamma_{names[a]} parent {cp['gamma_a_other']:.3f} -> newborn {cp['gamma_a_newborn']:.3f}; "
            f"log-odds gap {cp['logodds_gap']:.2f}{warn}")
    else:
        log(f"  class purity just below t*: gamma_{names[a]} = {cp['gamma_a_modes'][0]:.3f} (max from {names[a]} mean), "
            f"{cp['gamma_a_modes'][1]:.3f} (max from {names[b]} mean); log-odds gap {cp['logodds_gap']:.2f}"
            f"{warn};  newborn = max from {cp['newborn_reached_from']}")

    # orientation: d_hat first (from the geometry), then the null vectors
    q0 = fold_quantities(F["pair"], fold)
    if args.backend == "empirical":
        geom = geometry_empirical(F["mix"], a, b, fold.x, fold.t, q0["r"])
    else:
        geom = geometry_learned(F["a"], F["b"], F["pair"], fold.x, fold.t, q0["r"])
    q = fold_quantities(F["pair"], fold, orient=geom["d_hat"])
    res["normal_form"] = {"A_l": q["A_l"], "A_r": q["A_r"], "B_l": q["B_l"], "B_r": q["B_r"],
                          "asymmetry": q["asym"], "cos_l_r": q["cos_l_r"]}

    # ---- Test 1
    spec = spectrum_test(F["pair"], fold, q, W=geom["W"])
    res["test1_spectrum"] = spec
    log(f"  T1  lambda1/|lmin|={spec['lambda1_rel']:.2e}  lambda2/|lmin|={spec['lambda2_rel']:.3f}  "
        f"#nonneg(sym)={spec['n_nonneg_sym']}  #nonneg(J)={spec['n_nonneg_eigJ']}  W>0={spec.get('W_pd')}  "
        f"pass={spec['pass']}")

    # ---- Test 3
    geom_out = {k: v for k, v in geom.items() if k not in ("W",)}
    res["test3_geometry"] = geom_out
    log(f"  T3  gamma_a={geom['gamma_a']:.3f}  delta-1={geom['delta_minus_1']:.2e}  "
        f"sin(u,W^-1 d)={geom['sin_u_vs_Winv_d']:.2e}  Delta={geom['Delta_deg']:.2f} deg  "
        f"kappa={geom.get('kappa', float('nan')):.3g}  cos>=bound: {geom.get('kantorovich_holds')}")

    # ---- Test 2
    shift = time_shift_test(F["pair"], fold, q, geom["d_hat"], eps_targets=parse_floats(args.eps_targets),
                            M_scale=args.M_scale, seed=args.seed,
                            newton_kw={"tol": args.newton_tol})
    res["test2_time_shift"] = shift
    errs = {k: v["rows"][min(1, len(v["rows"]) - 1)]["rel_err"] for k, v in shift["directions"].items()}
    log("  T2  slope rel.err: " + "  ".join(f"{k}={v:.1e}" for k, v in errs.items()))
    log(f"      leverage ratio soft/Fisher measured {shift['leverage_ratio_measured']:.6f}  "
        f"predicted {shift['leverage_ratio_pred']:.6f}  1/cos(Delta) {shift['inv_cos_Delta']:.6f}")
    res["seconds"] = time.time() - t0
    return res


def summary_row(r: dict) -> dict:
    row = {"pair": f"{r['names'][0]} / {r['names'][1]}", "found": r["found"]}
    if "error" in r:
        row["T1_pass"] = "ERROR: " + r["error"][:60]
        return row
    if not r["found"]:
        return row
    s, g, ts = r["test1_spectrum"], r["test3_geometry"], r["test2_time_shift"]
    row.update({
        "t*": r["fold"]["t"], "gamma_a": g["gamma_a"],
        **posterior_columns(r),
        "lam1_rel": s["lambda1_rel"] if r["backend"] == "empirical" else s["smin_rel"],
        "lam2_rel": s["lambda2_rel"], "n_nonneg": s["n_nonneg_sym"] if r["backend"] == "empirical" else s["n_nonneg_eigJ"],
        "W_pd": g["W_pd"], "kappa": g.get("kappa", float("nan")),
        "delta-1": g["delta_minus_1"], "sin(u,W^-1d)": g["sin_u_vs_Winv_d"],
        "Delta_deg": g["Delta_deg"], "cosD": g["cos_Delta"], "Kant": g.get("kantorovich_bound", float("nan")),
        "relerr_soft": ts["directions"]["soft"]["rows"][min(1, len(ts["directions"]["soft"]["rows"]) - 1)]["rel_err"],
        "relerr_fisher": ts["directions"]["fisher"]["rows"][min(1, len(ts["directions"]["fisher"]["rows"]) - 1)]["rel_err"],
        "ratio_meas": ts["leverage_ratio_measured"], "1/cosD": ts["inv_cos_Delta"],
        "T1_pass": s["pass"],
    })
    return row


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", choices=["empirical", "learned"], required=True)
    p.add_argument("--data", default="data/fmnist_pca30.pt")
    p.add_argument("--ckpt", default=None)
    p.add_argument("--pairs", default=";".join(f"{a},{b}" for a, b in ABSTRACT_PAIRS),
                   help="'a,b;c,d;...' or 'all' (every unordered pair of classes)")
    p.add_argument("--skip-existing", action="store_true",
                   help="reuse pair_<a>_<b>.json already in --out instead of recomputing (resume a long run)")
    p.add_argument("--out", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--n-per-class", type=int, default=None, help="sub-sample each class (empirical backend)")
    p.add_argument("--eps-targets", default="1e-4,1e-3,1e-2,5e-2",
                   help="perturbation magnitudes, as predicted |dt*|/t*")
    p.add_argument("--M-scale", type=float, default=1.0, help="size of the x-dependent part of dS (units of ||H||)")
    p.add_argument("--seed", type=int, default=0)
    add_fold_args(p)
    args = p.parse_args(argv)

    set_seed(args.seed)
    device = get_device(args.device)
    out = args.out or f"results/pairs_{args.backend}"
    os.makedirs(out, exist_ok=True)
    data, Z, y, names, model, counts = load_backend(args, device)
    ctx = {"Z": Z, "y": y, "model": model, "counts": counts, "names": names, "device": device}
    print(f"backend={args.backend}  device={device}  d={Z.shape[1]}")

    if args.pairs.strip().lower() == "all":
        pairs = [(a, b) for a in range(len(names)) for b in range(a + 1, len(names))]
    else:
        pairs = parse_pairs(args.pairs)
    bad = [(a, b) for a, b in pairs if not (0 <= a < len(names) and 0 <= b < len(names)) or a == b]
    if bad:
        raise SystemExit(f"invalid pair(s) {bad}: classes must be distinct indices in 0..{len(names) - 1}")

    rows, n_err = [], 0
    for a, b in pairs:
        path = os.path.join(out, f"pair_{a}_{b}.json")
        print(f"\n=== pair {a},{b}: {names[a]} / {names[b]}")
        if args.skip_existing and os.path.exists(path):
            try:
                old = load_json(path)
                # reuse only a result located with the same method (older files: class means)
                if old.get("locate", {}).get("method", "means") != args.locate:
                    raise ValueError(f"located with --locate {old.get('locate', {}).get('method', 'means')}, "
                                     f"now --locate {args.locate}")
                rows.append(summary_row(old))
                print("  (existing result reused)")
                continue
            except Exception as e:                       # unreadable / old format: recompute
                print(f"  (existing result not reused: {e}; recomputing)")
        try:
            r = run_pair(args, a, b, ctx)
            save_json(r, path)
            err_path = os.path.join(out, f"pair_{a}_{b}.error.json")
            if os.path.exists(err_path):
                os.remove(err_path)                      # a previous failure is now resolved
        except Exception as e:
            # one failing pair must not stop a long run: record the error and continue.  The
            # error goes to a separate file, so --skip-existing retries this pair next time.
            import traceback
            n_err += 1
            tb = traceback.format_exc()
            print(f"  ERROR on pair {a},{b}: {e!r}\n{tb}")
            r = {"pair": [a, b], "names": [names[a], names[b]], "backend": args.backend,
                 "found": False, "error": repr(e), "traceback": tb}
            save_json(r, os.path.join(out, f"pair_{a}_{b}.error.json"))
        rows.append(summary_row(r))
    if n_err:
        print(f"\n{n_err} pair(s) failed with an error: see pair_*.error.json in {out}")
    save_json({"args": vars(args), "rows": rows}, os.path.join(out, "summary.json"))
    cols = ["pair", "found", "t*", "newborn max", "other max", "log-odds gap", "gamma_a(x*)", "lam1_rel", "lam2_rel", "n_nonneg", "W_pd", "kappa", "delta-1",
            "sin(u,W^-1d)", "Delta_deg", "cosD", "Kant", "relerr_soft", "relerr_fisher", "ratio_meas", "1/cosD",
            "T1_pass"]
    table = md_table(rows, cols)
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write(table + "\n\n" + POSTERIOR_NOTE + "\n")
    print("\n" + table)


if __name__ == "__main__":
    main()
