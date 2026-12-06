"""
run_remote_tests.py -- Test 4: remote classes as a perturbation of the active pair.

    python run_remote_tests.py --backend empirical --pair 5,7 --remotes "9;1;0,2,3,4,6,8"
    python run_remote_tests.py --backend learned --ckpt ckpt/score_pca30.pt --pair 5,7 --remotes "9;1"

For the active pair A = {a, b} and each remote set R:
  p_0 = pi_A p_0^A + pi_R p_0^R  (weights proportional to class counts),
  S   = S^A + dS^R,  dS^R = -grad log gamma_A = gamma_R (S^R - S^A).
  1. fold (x*, t*, u) of S^A;
  2. prediction  dt = -<u, dS^R(x*)>/<u, d_t S^A(x*)>,  and the identity dS^R(x*) = gamma_R S^R(x*);
  3. homotopy S^A + eps dS^R, eps: 0 -> 1, fold followed by continuation -> t*(eps);
     linear fit, curvature c2/c1, error of the prediction at eps = 1 (the full law);
  4. physical family (remote mass eps*pi_R), eps: 1e-8 -> 1, with linear and saturated
     predictions;
  5. spectrum of the full Jacobian at the continued fold (1-d kernel, rest negative?);
  6. cross-check: the fold of the full law located independently by class-seed bracketing.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import traceback

import torch

from analysis import geometry_empirical, geometry_learned, remote_test, spectrum_test
from common import get_device, load_json, md_table, parse_floats, parse_groups, save_json, set_seed
from empirical import EmpiricalMixture
from fields import EmpiricalField, LearnedField, WeightHomotopyField, empirical_logr_fn, learned_logr_fn
from folds import fold_quantities
from run_pair_tests import add_fold_args, find_fold, load_backend


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", choices=["empirical", "learned"], required=True)
    p.add_argument("--data", default="data/fmnist_pca30.pt")
    p.add_argument("--ckpt", default=None)
    p.add_argument("--pair", default="5,7")
    p.add_argument("--remotes", default="9;1;8;0,2,3,4,6,8",
                   help="'c;d,e;...' explicit remote groups, or a keyword: 'others-each' (each other "
                        "class alone), 'others-all' (all other classes together), 'others-both' (both)")
    p.add_argument("--remote-pool", default=None,
                   help="'c,d,...': classes the others-* keywords draw from (default: all classes)")
    p.add_argument("--skip-existing", action="store_true",
                   help="reuse remote_<a>_<b>_R<...>.json already in --out (resume a long run)")
    p.add_argument("--eps-hom", default="0,1e-3,1e-2,0.05,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1")
    p.add_argument("--eps-weight", default=",".join(f"{10 ** e:g}" for e in range(-8, 1)) + ",0.2,0.5")
    p.add_argument("--out", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--n-per-class", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-crosscheck", action="store_true", help="skip independent location of the full fold")
    add_fold_args(p)
    args = p.parse_args(argv)

    set_seed(args.seed)
    device = get_device(args.device)
    out = args.out or f"results/remote_{args.backend}"
    os.makedirs(out, exist_ok=True)
    data, Z, y, names, model, counts = load_backend(args, device)
    K = len(names)
    a, b = (int(z) for z in args.pair.split(","))
    A = [a, b]
    # classes allowed as remotes: --remote-pool (default: all classes), never the pair itself
    pool = [int(c) for c in args.remote_pool.split(",")] if args.remote_pool else list(range(K))
    others = [c for c in pool if c not in A]
    kw = args.remotes.strip().lower()
    if kw == "others-each":
        remotes = [[c] for c in others]
    elif kw == "others-all":
        remotes = [others]
    elif kw == "others-both":
        remotes = [[c] for c in others] + ([others] if len(others) > 1 else [])
    else:
        remotes = parse_groups(args.remotes)
    # A remote group must be disjoint from the active pair: otherwise the "full law"
    # pi_A p^A + pi_R p^R counts the shared class twice.  Drop the pair's classes from each group
    # (with a warning), drop groups that become empty or duplicate.
    clean = []
    for R in remotes:
        R2 = [c for c in R if c not in A]
        if R2 != R:
            print(f"warning: remote group {R} contains a class of the pair {A}; using {R2 or 'nothing (dropped)'}")
        if R2 and R2 not in clean:
            clean.append(R2)
    remotes = clean
    if not remotes:
        # exit code 4: nothing to test for this pair (e.g. the only remote class is one of the pair's
        # classes) -- a skip, not a crash; the shell drivers log it and move on
        print(f"no remote group left for pair {A} (remotes '{args.remotes}', pool {pool}): Test 4 skipped")
        sys.exit(4)
    # a remote group must be disjoint from the active pair (S = S^A + dS^R needs p_0 = pi_A p^A + pi_R p^R
    # with A and R disjoint) and must use valid class indices
    bad = [R for R in remotes if set(R) & set(A) or any(not 0 <= c < K for c in R) or not R]
    if bad:
        raise SystemExit(f"invalid remote group(s) {bad} for pair {A}: remote classes must be valid indices "
                         f"in 0..{K - 1} and must not include the pair's own classes")
    eps_hom = parse_floats(args.eps_hom)
    eps_w = sorted(set(parse_floats(args.eps_weight)))

    # one mixture over every class involved: absolute weights pi_c ~ counts, shared by all groups
    involved = sorted(set(A).union(*map(set, remotes)))
    if args.backend == "empirical":
        mix = EmpiricalMixture(Z, y, involved, n_per_class=args.n_per_class, seed=args.seed, device=device)
        fA = EmpiricalField(mix, [tuple(A)])
        means = torch.stack([mix.class_mean(a), mix.class_mean(b)])
    else:
        fA = LearnedField(model, A, K, counts)
        means = torch.stack([Z[y == a].mean(0), Z[y == b].mean(0)])

    print(f"=== active pair {names[a]} / {names[b]}  ({args.backend})")
    fold, info = find_fold(args, fA, {"means": means}, Z, y, a, b)
    if fold is None:
        # exit code 3: "no fold" is a result, not a crash; the shell driver logs it and moves on
        save_json({"pair": A, "found": False, "locate": info}, os.path.join(out, f"remote_{a}_{b}.json"))
        print("the active pair does not speciate on the grid")
        sys.exit(3)
    q0 = fold_quantities(fA, fold)
    if args.backend == "empirical":
        geom = geometry_empirical(mix, a, b, fold.x, fold.t, q0["r"])
    else:
        geom = geometry_learned(LearnedField(model, [a], K, counts), LearnedField(model, [b], K, counts),
                                fA, fold.x, fold.t, q0["r"])
    q = fold_quantities(fA, fold, orient=geom["d_hat"])
    print(f"  pair fold t*={float(fold.t):.6g}, A={float(q['A_l']):.4g}, Delta={geom['Delta_deg']:.2f} deg")

    rows = []
    def do_remote(R):
        """Test 4 for one remote group R; saves its JSON and returns the summary row."""
        tag = "_".join(map(str, R))
        print(f"\n--- remote R = {[names[c] for c in R]}")
        if args.backend == "empirical":
            fR = EmpiricalField(mix, [tuple(R)])
            fF = EmpiricalField(mix, [tuple(A), tuple(R)])
            logr_fn = empirical_logr_fn(mix, A, R)
            weight_family = lambda e, R=R: EmpiricalField(mix, [tuple(A), tuple(R)], [0.0, math.log(e)])
        else:
            fR = LearnedField(model, R, K, counts)
            fF = LearnedField(model, A + R, K, counts)
            logr_fn = learned_logr_fn(fA, fR, fF)
            weight_family = lambda e, fR=fR, logr_fn=logr_fn: WeightHomotopyField(fA, fR, logr_fn, e)
        res, full_fold = remote_test(fA, fR, fF, fold, q, logr_fn, weight_family, eps_hom, eps_w,
                                     newton_kw={"tol": args.newton_tol},
                                     exact_remote=(args.backend == "empirical"))
        res.update({"pair": A, "remote": R, "remote_names": [names[c] for c in R], "locate_method": args.locate,
                    "t_pair": float(fold.t), "A": float(q["A_l"])})
        print(f"  gamma_R(x*)={res['gamma_R']:.3e}   |dS^R - gamma_R S^R|/|dS^R| = {res['relerr_dS_vs_gammaR_SR']:.2e}"
              + (f"   Lemma via S_F-S_A: {res['lemma_relerr_subtraction']:.2e}" if res["lemma_check_meaningful"] else ""))
        print(f"  predicted dt = {res['pred_dt']:.4e}  ({res['pred_dt_over_t']:.2e} t*)   regime: {res['regime']}")
        if "dt_full_measured" in res:
            print(f"  measured  dt = {res['dt_full_measured']:.4e}  rel.err {res['dt_full_relerr']:.2e}  "
                  f"c2/c1 = {res.get('nonlinearity_c2_over_c1', float('nan')):.2e}")
        else:
            print("  homotopy continuation did not reach eps = 1 (fold lost: non-perturbative regime)")
        if full_fold is not None:
            qf = fold_quantities(fF, full_fold)
            spec = spectrum_test(fF, full_fold, qf)
            res["full_fold_spectrum"] = spec
            res["full_fold_t"] = float(full_fold.t)
            print(f"  full fold spectrum: #nonneg={spec['n_nonneg_sym'] if fF.symmetric else spec['n_nonneg_eigJ']}"
                  f"  pass={spec['pass']}")
            if not args.no_crosscheck:
                fold_ind, info_ind = find_fold(args, fF, {"means": means}, Z, y, a, b, log=lambda *_: None)
                res["crosscheck_independent_t"] = float(fold_ind.t) if fold_ind is not None else None
                res["crosscheck_same_event"] = (fold_ind is not None and
                                                abs(float(fold_ind.t - full_fold.t)) < 1e-6 * float(full_fold.t)
                                                and float(torch.linalg.norm(fold_ind.x - full_fold.x)) < 1e-6 * (1 + float(torch.linalg.norm(full_fold.x))))
                print(f"  independent full-law fold: t={res['crosscheck_independent_t']}  same event: {res['crosscheck_same_event']}")
        save_json(res, os.path.join(out, f"remote_{a}_{b}_R{tag}.json"))
        return_row = {"remote": "+".join(names[c] for c in R), "gamma_R": res["gamma_R"],
                     "resolvable": res["resolvable"],
                     "pred_dt/t*": res["pred_dt_over_t"],
                     "meas_dt/t*": res.get("dt_full_measured", float("nan")) / float(fold.t),
                     "relerr_full": res.get("dt_full_relerr", float("nan")),
                     "c2/c1": res.get("nonlinearity_c2_over_c1", float("nan")),
                     "small_eps_relerr": res.get("small_eps_slope_relerr", float("nan")),
                     "reached_full": res["homotopy_reached_1"],
                     "full_spec_pass": res.get("full_fold_spectrum", {}).get("pass")}
        return return_row

    rows, n_err = [], 0
    for R in remotes:
        tag = "_".join(map(str, R))
        path = os.path.join(out, f"remote_{a}_{b}_R{tag}.json")
        if args.skip_existing and os.path.exists(path):
            try:
                res = load_json(path)
                if res.get("locate_method", "means") != args.locate:     # older files: class means
                    raise ValueError(f"located with --locate {res.get('locate_method', 'means')}, now {args.locate}")
                rows.append({"remote": "+".join(names[c] for c in R), "gamma_R": res["gamma_R"],
                             "resolvable": res["resolvable"], "pred_dt/t*": res["pred_dt_over_t"],
                             "meas_dt/t*": res.get("dt_full_measured", float("nan")) / float(fold.t),
                             "relerr_full": res.get("dt_full_relerr", float("nan")),
                             "c2/c1": res.get("nonlinearity_c2_over_c1", float("nan")),
                             "small_eps_relerr": res.get("small_eps_slope_relerr", float("nan")),
                             "reached_full": res["homotopy_reached_1"],
                             "full_spec_pass": res.get("full_fold_spectrum", {}).get("pass")})
                print(f"\n--- remote R = {[names[c] for c in R]}: existing result reused")
                continue
            except Exception as e:
                print(f"(existing {path} not reused: {e}; recomputing)")
        try:
            rows.append(do_remote(R))
        except Exception as e:
            # one failing remote must not stop the others: record and continue
            n_err += 1
            tb = traceback.format_exc()
            print(f"  ERROR on remote {R}: {e!r}\n{tb}")
            save_json({"pair": A, "remote": R, "error": repr(e), "traceback": tb},
                      os.path.join(out, f"remote_{a}_{b}_R{tag}.error.json"))
            rows.append({"remote": "+".join(names[c] for c in R), "full_spec_pass": "ERROR: " + repr(e)[:50]})
    if n_err:
        print(f"\n{n_err} remote(s) failed with an error: see remote_{a}_{b}_R*.error.json")
    save_json({"args": vars(args), "pair_fold_t": float(fold.t), "rows": rows}, os.path.join(out, f"summary_{a}_{b}.json"))
    table = md_table(rows, ["remote", "gamma_R", "resolvable", "pred_dt/t*", "meas_dt/t*", "relerr_full", "c2/c1",
                            "small_eps_relerr", "reached_full", "full_spec_pass"])
    with open(os.path.join(out, f"summary_{a}_{b}.md"), "w") as f:
        f.write(table + "\n")
    print("\n" + table)


if __name__ == "__main__":
    main()
