"""
selftest.py -- end-to-end check of the pipeline on synthetic data (no FMNIST, no GPU needed).

    python selftest.py            # ~ a few minutes on CPU
    python selftest.py --full     # also trains a tiny network and runs the learned backend

What is checked
---------------
A  Synthetic "dataset" with K = 10 anisotropic Gaussian classes in d = 6, saved in the same
   format as prepare_data.py (so the run_* scripts are exercised unchanged).
B  Empirical backend, one pair: fold found, Newton converged, Tests 1-3 identities at
   machine precision (lambda_1 ~ 0, one nonnegative eigenvalue, delta_t = 1,
   u || W^{-1} d_hat, H = I - W, Kantorovich), Test 2 slope error O(eps).
C  Non-symmetric path: the empirical pair score plus a small *non-conservative* linear field
   (symmetric = False).  Checks that the time shift is governed by the LEFT null vector
   (rel. error small) and that the naive right-vector formula is measurably wrong.
D  Test 4 (remote): the homotopy slope at small eps matches -<u, dS^R>/A, and the identity
   dS^R(x*) = gamma_R S^R(x*) holds.
E  (--full) a tiny set-conditioned network, then run_pair_tests --backend learned.
"""
from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
import time

import torch

from common import DTYPE, alpha, load_json, save_json, set_seed, unit

HERE = os.path.dirname(os.path.abspath(__file__))


def make_synthetic(path, d=6, K=10, n=400, seed=0):
    """K anisotropic Gaussian classes; class means on a ring of moderate radius."""
    g = torch.Generator().manual_seed(seed)
    Zs, ys = [], []
    for c in range(K):
        ang = 2 * math.pi * c / K
        mu = torch.zeros(d, dtype=DTYPE)
        mu[0], mu[1] = 1.2 * math.cos(ang), 1.2 * math.sin(ang)
        Q, _ = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=DTYPE))
        sc = torch.linspace(0.15, 0.6, d, dtype=DTYPE)
        X = mu + (torch.randn(n, d, generator=g, dtype=DTYPE) * sc) @ Q.T
        Zs.append(X)
        ys.append(torch.full((n,), c, dtype=torch.long))
    Z, y = torch.cat(Zs), torch.cat(ys)
    torch.save({"Z_train": Z, "y_train": y, "Z_test": Z[:10], "y_test": y[:10],
                "class_names": [f"c{c}" for c in range(K)], "dim": d, "source": "synthetic"}, path)
    return Z, y


def check(name, cond, val=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {val}")
    return bool(cond)


def run(cmd):
    print("  $ " + " ".join(cmd))
    t0 = time.time()
    r = subprocess.run([sys.executable] + cmd, cwd=HERE, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit(f"command failed: {cmd}")
    print(f"    ... done in {time.time() - t0:.0f}s")
    return r.stdout


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--full", action="store_true")
    p.add_argument("--workdir", default=os.path.join(HERE, "selftest_out"))
    args = p.parse_args(argv)
    set_seed(0)
    os.makedirs(args.workdir, exist_ok=True)
    data_path = os.path.join(args.workdir, "synthetic.pt")
    make_synthetic(data_path)
    ok = []

    # ------------------------------------------------------------------ B: pair tests (empirical)
    print("\n[B] empirical pair tests on synthetic data")
    outB = os.path.join(args.workdir, "pairs_emp")
    run(["run_pair_tests.py", "--backend", "empirical", "--data", data_path, "--pairs", "0,1;0,3",
         "--out", outB, "--device", "cpu", "--n-grid", "40"])
    for pair in ["0_1", "0_3"]:
        r = load_json(os.path.join(outB, f"pair_{pair}.json"))
        print(f" pair {pair}")
        if not r["found"]:
            ok.append(check("fold found", False))
            continue
        s, g, ts = r["test1_spectrum"], r["test3_geometry"], r["test2_time_shift"]
        ok.append(check("Newton converged", r["fold"]["converged"]))
        ok.append(check("lambda_1/|lambda_min| ~ 0", abs(s["lambda1_rel"]) < 1e-8, f"{s['lambda1_rel']:.1e}"))
        ok.append(check("exactly one nonneg eigenvalue", s["n_nonneg_sym"] == 1))
        ok.append(check("delta_t = 1", abs(g["delta_minus_1"]) < 1e-7, f"{g['delta_minus_1']:.1e}"))
        ok.append(check("u || W^-1 d", g["sin_u_vs_Winv_d"] < 1e-6, f"{g['sin_u_vs_Winv_d']:.1e}"))
        ok.append(check("H = I - W", g["H_decomp_rel_err"] < 1e-10, f"{g['H_decomp_rel_err']:.1e}"))
        ok.append(check("Tweedie Hessian", g["H_tweedie_rel_err"] < 1e-10, f"{g['H_tweedie_rel_err']:.1e}"))
        ok.append(check("Kantorovich bound", g.get("kantorovich_holds", False)))
        e_soft = ts["directions"]["soft"]["rows"][0]["rel_err"]
        e_rand = ts["directions"]["random"]["rows"][0]["rel_err"]
        ok.append(check("time-shift slope (soft), tau=1e-4", abs(e_soft) < 1e-3, f"{e_soft:.1e}"))
        ok.append(check("time-shift slope (random), tau=1e-4", abs(e_rand) < 1e-3, f"{e_rand:.1e}"))
        ok.append(check("leverage ratio = 1/cos Delta",
                        abs(ts["leverage_ratio_measured"] / ts["inv_cos_Delta"] - 1) < 1e-3,
                        f"{ts['leverage_ratio_measured']:.5f} vs {ts['inv_cos_Delta']:.5f}"))

    # ------------------------------------------------------------------ C: non-symmetric score
    print("\n[C] non-conservative perturbation: left vs right null vector")
    from empirical import EmpiricalMixture
    from fields import EmpiricalField, Field, PerturbedField
    from folds import FoldConfig, fold_quantities, locate_fold, solve_fold
    from analysis import spectrum_test, time_shift_test

    data = torch.load(data_path, weights_only=False)
    Z, y = data["Z_train"], data["y_train"]
    mix = EmpiricalMixture(Z, y, [0, 1])
    base = EmpiricalField(mix, [(0, 1)])
    d = Z.shape[1]
    gen = torch.Generator().manual_seed(1)
    Bm = torch.randn(d, d, generator=gen, dtype=DTYPE)
    Askew = 0.5 * (Bm - Bm.T)

    class Rotational(Field):
        """S + c * K (x - x0): curl-ful, Jacobian non-symmetric."""
        symmetric = False

        def __init__(self, f, K, x0):
            self.f, self.K, self.x0, self.dim = f, K, x0, f.dim

        def score(self, x, t):
            return self.f.score(x, t) + (x - self.x0) @ self.K.T

    means = torch.stack([mix.class_mean(0), mix.class_mean(1)])
    fold0, _ = locate_fold(base, lambda t: alpha(t) * means, FoldConfig(n_grid=40), ref=Z, log=lambda *_: None)
    q0 = fold_quantities(base, fold0)
    scaleH = float(torch.linalg.matrix_norm(q0["Js"], 2))
    field = Rotational(base, 0.3 * scaleH * Askew / torch.linalg.matrix_norm(Askew, 2), fold0.x)
    fold = solve_fold(field, fold0.x, fold0.t, q0["r"])
    ok.append(check("non-symmetric fold converged", fold.converged))
    d_hat = unit(mix.class_mean(0) - mix.class_mean(1))
    q = fold_quantities(field, fold, orient=d_hat)
    spec = spectrum_test(field, fold, q)
    print(f"    asymmetry |J-J^T|/|J| = {spec['asymmetry']:.3f},  cos(l, r) = {float(q['cos_l_r']):.4f}")
    ok.append(check("1 eigenvalue with Re>=0 (the zero one)", spec["n_nonneg_eigJ"] == 1))
    ts = time_shift_test(field, fold, q, d_hat, eps_targets=(1e-4, 1e-3))
    for name in ["soft", "fisher", "random"]:
        row = ts["directions"][name]["rows"][0]
        ok.append(check(f"left-vector formula ({name})", abs(row["rel_err"]) < 1e-3,
                        f"rel.err {row['rel_err']:.1e}   right-vector formula rel.err {row['rel_err_right_formula']:.1e}"))
    worst_right = max(abs(ts["directions"][n]["rows"][0]["rel_err_right_formula"]) for n in ["soft", "fisher", "random"])
    ok.append(check("right-vector formula measurably wrong", worst_right > 1e-2, f"{worst_right:.1e}"))

    # ------------------------------------------------------------------ D: remote
    print("\n[D] remote-cluster perturbation (empirical)")
    outD = os.path.join(args.workdir, "remote_emp")
    run(["run_remote_tests.py", "--backend", "empirical", "--data", data_path, "--pair", "0,1",
         "--remotes", "2;9;2,9;5", "--out", outD, "--device", "cpu", "--n-grid", "40"])
    n_resolved = 0
    for tag in ["2", "9", "2_9", "5"]:
        r = load_json(os.path.join(outD, f"remote_0_1_R{tag}.json"))
        print(f" remote {tag}: gamma_R = {r['gamma_R']:.2e}, pred dt/t* = {r['pred_dt_over_t']:.2e}, regime: {r['regime']}")
        ok.append(check("dS^R(x*) = gamma_R S^R(x*)", r["relerr_dS_vs_gammaR_SR"] < 1e-6, f"{r['relerr_dS_vs_gammaR_SR']:.1e}"))
        if r["lemma_check_meaningful"]:
            ok.append(check("Lemma S - S^A = gamma_R(S^R - S^A) via subtraction", r["lemma_relerr_subtraction"] < 1e-6,
                            f"{r['lemma_relerr_subtraction']:.1e}"))
        if not r["resolvable"]:
            continue
        n_resolved += 1
        ok.append(check("homotopy slope at small eps", abs(r["small_eps_slope_relerr"]) < 1e-2,
                        f"{r['small_eps_slope_relerr']:.1e}"))
        if r["homotopy_reached_1"]:
            print(f"    eps=1: measured dt/t*={r['dt_full_measured'] / r['t_pair']:.3e}, first-order rel.err {r['dt_full_relerr']:.2e}, "
                  f"c2/c1={r.get('nonlinearity_c2_over_c1', float('nan')):.2e}")
        if "weights_error_order" in r:
            ok.append(check("weight family: error of linear prediction is O(eps)",
                            0.8 < r["weights_error_order"] < 1.3,
                            f"order {r['weights_error_order']:.2f}, coeff {r['weights_error_coeff']:.2g}, "
                            f"fold lost at eps={r['weights_lost_fold_at_eps']}"))
    ok.append(check("at least one resolvable remote", n_resolved >= 1, str(n_resolved)))

    # ------------------------------------------------------------------ F: network derivatives
    print("\n[F] second derivatives of the score network vs finite differences")
    from torch.func import jvp
    from model import SetConditionedDenoiser
    torch.manual_seed(0)
    net = SetConditionedDenoiser(6, 10, width=64, depth=2, emb_dim=32).double().eval()
    with torch.no_grad():                         # zero-initialised output layers would hide the test
        for prm in net.parameters():
            prm.add_(0.3 * torch.randn_like(prm))
    w_set = torch.zeros(10, dtype=DTYPE); w_set[0] = w_set[3] = 0.5
    x = torch.randn(6, dtype=DTYPE); t = torch.tensor(0.3, dtype=DTYPE)
    v, w = torch.randn(6, dtype=DTYPE), torch.randn(6, dtype=DTYPE)
    sc = lambda y: net.score(y[None], t, w_set)[0]
    Jv = lambda y: jvp(sc, (y,), (v,))[1]
    ff = jvp(Jv, (x,), (w,))[1]
    h = 1e-4
    fd = (Jv(x + h * w) - Jv(x - h * w)) / (2 * h)
    err = float(torch.linalg.norm(ff - fd) / torch.linalg.norm(fd))
    ok.append(check("D^2 s_theta[v, w]: forward-over-forward = finite differences", err < 1e-5, f"rel.err {err:.1e}"))

    # ------------------------------------------------------------------ E: learned backend (optional)
    if args.full:
        print("\n[E] tiny learned model + learned backend")
        ck = os.path.join(args.workdir, "tiny.pt")
        run(["train_score.py", "--data", data_path, "--out", ck, "--device", "cpu", "--steps", "3000",
             "--batch", "512", "--width", "128", "--depth", "3", "--emb-dim", "64", "--warmup", "200",
             "--log-every", "500", "--eval-pairs", "0,1"])
        outE = os.path.join(args.workdir, "pairs_learned")
        # pair 0,3 speciates at t ~ 0.2 (empirical); pair 0,1 at t ~ 0.017, where a 40 s CPU
        # model has ~50% score error and does not reproduce the fold.
        run(["run_pair_tests.py", "--backend", "learned", "--data", data_path, "--ckpt", ck, "--pairs", "0,3",
             "--out", outE, "--device", "cpu", "--n-grid", "40", "--eps-targets", "1e-4,1e-3"])
        r = load_json(os.path.join(outE, "pair_0_3.json"))
        ok.append(check("learned: fold found", r["found"]))
        if r["found"]:
            ok.append(check("learned: Newton converged", r["fold"]["converged"]))
            ok.append(check("learned: spectrum (1 eig. Re>=0, J r = 0)", r["test1_spectrum"]["pass"]))
            ts = r["test2_time_shift"]
            for name in ["soft", "fisher", "random"]:
                e = ts["directions"][name]["rows"][0]["rel_err"]
                ok.append(check(f"learned: left-vector time shift ({name})", abs(e) < 1e-2, f"{e:.1e}"))
            ok.append(check("learned: leverage ratio = <l,r>/<l,d>",
                            abs(ts["leverage_ratio_measured"] / ts["leverage_ratio_pred"] - 1) < 1e-2,
                            f"{ts['leverage_ratio_measured']:.5f} vs {ts['leverage_ratio_pred']:.5f}"))
            g = r["test3_geometry"]
            print(f"    (info) learned-model consistency: delta-1 = {g['delta_minus_1']:.2e}, "
                  f"sin(u, W^-1 d) = {g['sin_u_vs_Winv_d']:.2e}, mixture residual = {g['score_mixture_consistency']:.2e}")
        run(["make_report.py", "--pairs", os.path.join(args.workdir, "pairs_emp"), outE,
             "--remote", os.path.join(args.workdir, "remote_emp"), "--out", os.path.join(args.workdir, "report")])
        ok.append(check("report figures written", os.path.exists(os.path.join(args.workdir, "report", "fig_leverage.png"))))

    print(f"\n{sum(ok)}/{len(ok)} checks passed")
    save_json({"passed": sum(ok), "total": len(ok)}, os.path.join(args.workdir, "selftest.json"))
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
