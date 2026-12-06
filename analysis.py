"""
analysis.py -- the four tests, as functions of a located fold.

Test 1  spectrum_test        ker H one-dimensional, all other eigenvalues negative;
                              mu_2(H) <= lambda_max(-W)  (Thm. two-class (iii)).
Test 2  time_shift_test      fold displacement  dt*/de = -<l, dS(x*)>/<l, d_t S(x*)>
                              (u = l = r for a true Hessian; left null vector for a learned,
                              non-conservative score), measured by re-solving the perturbed
                              extended system at +-eps for several magnitudes of eps.
Test 3  geometry_empirical    H = I - W (Louis/Tweedie), delta_t(x*) = 1, u || W^{-1} d_hat,
        geometry_learned      cos Delta >= 2 sqrt(kappa)/(1+kappa)  (Kantorovich).
Test 4  remote_test           remote classes as a perturbation of the active pair:
                              dt* ~ -<u, dS^R(x*)>/A  with dS^R = gamma_R S^R at x*,
                              validity of the linear regime along two homotopies.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch.func import jacfwd

from common import alpha, kantorovich_bound, rho, sigma2, sin_angle, sym, unit
from fields import EmpiricalField, LinearHomotopyField, PerturbedField, RemoteHomotopyField, mixture_weight
from folds import FoldResult, fold_quantities, jac_x, solve_fold


# =========================================================================== Test 1
def spectrum_test(field, fold: FoldResult, q: dict, W: torch.Tensor | None = None,
                  zero_rtol: float = 1e-6, neg_rtol: float = 1e-9) -> dict:
    """Spectral structure of the score Jacobian at the fold.

    Symmetric case: eigenvalues of H; expected  lambda_1 = 0 (relative to |lambda_min|),
    exactly one eigenvalue >= -tol, eigenvector of lambda_1 parallel to the soft mode.
    Non-symmetric (learned) case: J r = 0 is enforced by Newton, so the test is on the rest
    of the spectrum: exactly one eigenvalue of J with real part >= -tol (the zero one).
    """
    J, Js, r = q["J"], q["Js"], q["r"]
    ev, evec = torch.linalg.eigh(Js)                       # ascending
    scale = ev.abs().max()
    lam1, lam2 = ev[-1], ev[-2]
    n_nonneg = int((ev > -neg_rtol * scale).sum())
    eJ = torch.linalg.eigvals(J)
    eJ = eJ[torch.argsort(eJ.real, descending=True)]
    n_nonneg_J = int((eJ.real > -neg_rtol * scale).sum())
    sv = q["sv"]
    out = {
        "eig_sym_top5_rel": (ev.flip(0)[:5] / scale),
        "eig_sym_top5": ev.flip(0)[:5],              # unnormalised top-5 eigenvalues of sym(J)
        "eig_scale": float(scale),                   # = |lambda_min|: the normalisation used above
        "lambda1_rel": float(lam1 / scale),
        "lambda2_rel": float(lam2 / scale),
        "lambda_min": float(ev[0]),
        "n_nonneg_sym": n_nonneg,
        "kernel_vec_alignment": float(abs(evec[:, -1] @ r)),
        "eigJ_top3_real_rel": (eJ.real[:3] / scale),
        "eigJ_top5_real": eJ.real[:5],               # unnormalised: largest real parts of eig(J)
        "eigJ_max_abs_imag_rel": float(eJ.imag.abs().max() / scale),
        "n_nonneg_eigJ": n_nonneg_J,
        "smin_rel": float(sv[-1] / sv[0]),
        "s2_rel": float(sv[-2] / sv[0]),
        "asymmetry": float(q["asym"]),
    }
    if field.symmetric:
        out["pass"] = bool(abs(out["lambda1_rel"]) < zero_rtol and n_nonneg == 1 and lam2 < 0)
    else:
        out["pass"] = bool(out["smin_rel"] < zero_rtol and n_nonneg_J == 1 and float(eJ.real[1]) < 0)
    if W is not None:
        lamW = torch.linalg.eigvalsh(sym(W))
        out["W_pd"] = bool(lamW[0] > 0)
        out["lambda_max_minusW"] = float(-lamW[0])
        # Thm two-class (iii): mu_2(H) <= lambda_max(-W) < 0   (only meaningful if W > 0)
        out["thm_iii_holds"] = bool(lam2 <= -lamW[0] + 1e-10 * scale)
    return out


# =========================================================================== Test 3
def _misalignment_block(W, d_hat, u, lam_fisher):
    """Common geometry given W, Fisher direction, kernel vector and Fisher eigenvalue."""
    lamW = torch.linalg.eigvalsh(sym(W))
    out = {"eig_W_min": float(lamW[0]), "eig_W_max": float(lamW[-1]), "W_pd": bool(lamW[0] > 0)}
    Winv_d = torch.linalg.solve(W, d_hat)
    out["delta_t"] = float(lam_fisher * (d_hat @ Winv_d))         # = 1 at the fold
    out["delta_minus_1"] = out["delta_t"] - 1.0
    u_pred = unit(Winv_d)
    if u_pred @ d_hat < 0:
        u_pred = -u_pred
    out["u_pred"] = u_pred
    out["sin_u_vs_Winv_d"] = sin_angle(u, u_pred)                  # = 0 (Thm two-class (ii))
    cos_D = float(u @ d_hat)
    out["cos_Delta"] = cos_D
    out["Delta_deg"] = math.degrees(math.acos(max(-1.0, min(1.0, cos_D))))
    out["cos_Delta_pred"] = float((d_hat @ Winv_d) / torch.linalg.norm(Winv_d))
    if out["W_pd"]:
        kappa = float(lamW[-1] / lamW[0])
        out["kappa"] = kappa
        out["kantorovich_bound"] = kantorovich_bound(kappa)
        out["kantorovich_slack"] = cos_D - out["kantorovich_bound"]
        out["kantorovich_holds"] = bool(out["kantorovich_slack"] >= -1e-12)
    return out


def geometry_empirical(mix, a: int, b: int, x, t, u) -> dict:
    """Exact geometry of the pair (a = '+', b = '-') at (x, t) from posterior moments."""
    at, s2, rh = alpha(t), sigma2(t), rho(t)
    d = x.numel()
    Id = torch.eye(d, dtype=x.dtype, device=x.device)
    La, ma, Sa = mix.moments(x, t, [a])
    Lb, mb, Sb = mix.moments(x, t, [b])
    ga, gb = torch.softmax(torch.stack([La, Lb]), 0)
    SW = ga * Sa + gb * Sb                                    # within-class posterior covariance
    W = (Id - rh * SW) / s2                                   # posterior-averaged precision
    dm = ma - mb
    d_hat = unit(dm)
    lam = at ** 2 / s2 ** 2 * ga * gb * (dm @ dm)             # nonzero eigenvalue of I
    Ifish = lam * torch.outer(d_hat, d_hat)
    u = u if u @ d_hat >= 0 else -u
    out = {"gamma_a": float(ga), "gamma_b": float(gb), "W": W, "d_hat": d_hat,
           "lambda_fisher": float(lam)}
    out.update(_misalignment_block(W, d_hat, u, lam))
    # --- identities: Tweedie Hessian and Louis decomposition H = I - W
    _, _, Sp = mix.moments(x, t, [a, b])
    H_tw = -Id / s2 + at ** 2 / s2 ** 2 * Sp
    H_auto = sym(jac_x(EmpiricalField(mix, [(a, b)]), x, t))
    nH = torch.linalg.norm(H_auto)
    out["H_tweedie_rel_err"] = float(torch.linalg.norm(H_auto - H_tw) / nH)
    out["H_decomp_rel_err"] = float(torch.linalg.norm(H_auto - (Ifish - W)) / nH)

    # --- classifier gradient is parallel to d_hat
    def log_gamma_a(y):
        L = torch.stack([mix.logmass_mean(y, t, [a])[0], mix.logmass_mean(y, t, [b])[0]])
        return torch.log_softmax(L, 0)[0]
    out["sin_gradloggamma_vs_dhat"] = sin_angle(jacfwd(log_gamma_a)(x), d_hat)
    # --- Prop. trace (ii): sigma^2 tr I in [1 - rho lmax(SW), 1 - rho lmin(SW)]
    eSW = torch.linalg.eigvalsh(SW)
    out["sigma2_trI"] = float(s2 * lam)
    out["trace_interval"] = [float(1 - rh * eSW[-1]), float(1 - rh * eSW[0])]
    return out


def geometry_learned(fa, fb, fpair, x, t, u) -> dict:
    """Geometry of the pair from the learned class-conditional and pair scores.

    d_hat ~ S^a - S^b = grad log(gamma_a/gamma_b);  gamma_a from S = gamma_a S^a + gamma_b S^b
    (projection); W1 = -(gamma_a H^a + gamma_b H^b) from the *class* models -> the test
    u || W1^{-1} d_hat is non-tautological (W2 = I - H_pair would make it an identity)."""
    Sa, Sb, S = fa.score(x, t), fb.score(x, t), fpair.score(x, t)
    g = Sa - Sb
    d_hat = unit(g)
    ga = mixture_weight(S, Sa, Sb)
    gb = 1 - ga
    cons = torch.linalg.norm(S - (ga * Sa + gb * Sb)) / torch.maximum(torch.linalg.norm(Sa), torch.linalg.norm(Sb))
    Ha, Hb, H = sym(jac_x(fa, x, t)), sym(jac_x(fb, x, t)), sym(jac_x(fpair, x, t))
    W1 = -(ga * Ha + gb * Hb)
    lam = ga * gb * (g @ g)
    Ifish = lam * torch.outer(d_hat, d_hat)
    u = u if u @ d_hat >= 0 else -u
    out = {"gamma_a": float(ga), "gamma_b": float(gb), "W": W1, "d_hat": d_hat,
           "lambda_fisher": float(lam), "score_mixture_consistency": float(cons),
           "H_decomp_rel_err": float(torch.linalg.norm(H - (Ifish - W1)) / torch.linalg.norm(H))}
    out.update(_misalignment_block(W1, d_hat, u, lam))
    out["sigma2_trI"] = float(sigma2(t) * lam)
    return out


# =========================================================================== Test 2
def _make_delta(v, M, x0):
    """Gradient perturbation dS = grad phi,  phi(x) = <v,x> + (x-x0)^T M (x-x0)/2, M = M^T.
    Its value at x* is v; M tests that only dS(x*) matters at first order."""
    def delta(y, t):
        return v + (y - x0) @ M
    return delta


def time_shift_test(field, fold: FoldResult, q: dict, d_hat, eps_targets=(1e-4, 1e-3, 1e-2, 5e-2),
                    M_scale: float = 1.0, seed: int = 0, newton_kw=None) -> dict:
    """Measure dt*/deps for several perturbation directions and magnitudes.

    eps is chosen so that the *predicted* shift is tau * t* for tau in eps_targets: small
    tau tests the first-order formula, large tau probes the limit of the linear regime
    (one-sided 'nonlin' = (t(+eps)-t*)/(eps * pred) - 1 measures the O(eps) correction)."""
    newton_kw = newton_kw or {}
    x, t = fold.x, fold.t
    r, l, A = q["r"], q["l"], q["A_l"]
    d = x.numel()
    gen = torch.Generator().manual_seed(seed)
    G = torch.randn(d, d, generator=gen, dtype=torch.float64).to(x)
    M = 0.5 * (G + G.T)
    M = M / torch.linalg.matrix_norm(M, 2) * M_scale * torch.linalg.matrix_norm(q["Js"], 2)
    rand = unit(torch.randn(d, generator=gen, dtype=torch.float64).to(x))
    dirs = {"soft": (r, M), "soft_noM": (r, 0 * M), "fisher": (d_hat, M),
            "random": (rand, M), "dtS": (unit(q["dSdt"]), M)}
    if not field.symmetric:
        dirs["left"] = (l, M)
    out = {"A": float(A), "A_right": float(q["A_r"]), "directions": {}}
    for name, (v, Mv) in dirs.items():
        proj = float(l @ v)
        pred = -proj / float(A)
        pred_r = -float(r @ v) / float(q["A_r"])
        rows = []
        for tau in eps_targets:
            eps = tau * float(t) * abs(float(A)) / max(abs(proj), 0.05)
            delta = _make_delta(v, Mv, x)
            fp = solve_fold(PerturbedField(field, delta, +eps), x, t, r, **newton_kw)
            fm = solve_fold(PerturbedField(field, delta, -eps), x, t, r, **newton_kw)
            # a slope from an unconverged solve is meaningless: report NaN, never a number
            slope = float(fp.t - fm.t) / (2 * eps) if (fp.converged and fm.converged) else float("nan")
            row = {"tau": tau, "eps": eps, "t_plus": float(fp.t), "t_minus": float(fm.t),
                   "converged": fp.converged and fm.converged, "slope": slope,
                   "rel_err": (slope - pred) / abs(pred) if abs(pred) > 1e-14 else slope - pred,
                   "rel_err_right_formula": (slope - pred_r) / abs(pred_r) if abs(pred_r) > 1e-14 else slope - pred_r,
                   "nonlin_plus": (float(fp.t - t) / (eps * pred) - 1) if abs(pred) > 1e-14 else float("nan"),
                   "x_shift_plus": float(torch.linalg.norm(fp.x - x))}
            if tau == eps_targets[-1] and fp.converged:
                # the perturbed fold must still have a 1-d kernel and a negative rest
                qp = fold_quantities(PerturbedField(field, delta, +eps), fp, orient=r)
                row["persist_spectrum_pass"] = spectrum_test(PerturbedField(field, delta, eps), fp, qp)["pass"]
            rows.append(row)
        out["directions"][name] = {"v_dot_l": proj, "pred_slope": pred, "pred_slope_right": pred_r, "rows": rows}
    # leverage ratio soft / Fisher at the second magnitude (first order, well-conditioned)
    k = min(1, len(eps_targets) - 1)
    s_soft = out["directions"]["soft"]["rows"][k]["slope"]
    s_fish = out["directions"]["fisher"]["rows"][k]["slope"]
    out["leverage_ratio_measured"] = s_soft / s_fish if s_fish == s_fish and s_fish != 0 else float("nan")
    out["leverage_ratio_pred"] = float((l @ r) / (l @ d_hat))
    out["inv_cos_Delta"] = 1.0 / float(r @ d_hat)
    out["only_value_at_xstar_matters_relerr"] = (
        (out["directions"]["soft"]["rows"][0]["slope"] - out["directions"]["soft_noM"]["rows"][0]["slope"])
        / abs(out["directions"]["soft_noM"]["rows"][0]["slope"]))
    return out


# =========================================================================== Test 4
def _continuation(builder, eps_list, fold0: FoldResult, newton_kw):
    """Follow the fold of builder(eps) along increasing eps, warm-starting Newton."""
    cur, rows = fold0, []
    for e in sorted(eps_list):
        if e == 0:
            rows.append({"eps": 0.0, "t": float(fold0.t), "dt": 0.0, "converged": True, "x_shift": 0.0})
            continue
        fr = solve_fold(builder(e), cur.x, cur.t, cur.v, **newton_kw)
        rows.append({"eps": e, "t": float(fr.t), "dt": float(fr.t - fold0.t), "converged": fr.converged,
                     "x_shift": float(torch.linalg.norm(fr.x - fold0.x)), "iters": fr.iters})
        if not fr.converged:
            break
        cur = fr
    return rows, cur


def remote_test(fA, fR, fF, fold: FoldResult, q: dict, logr_fn, weight_family,
                eps_hom, eps_weight, newton_kw=None, exact_remote: bool = True,
                resolution: float = 1e-9) -> dict:
    """Remote classes R as a perturbation of the active pair A.

    S_F = S_A + dS^R,  dS^R = gamma_R (S^R - S^A) (Lemma remote), = gamma_R S^R at a critical
    point of S_A (Remark).  First-order fold shift:  dt = -<l, dS^R(x*)> / <l, d_t S_A(x*)>.

    Two homotopies from the pair (eps=0) to the full law (eps=1):
      'homotopy': S_A + eps dS^R   -- tests the formula as a linearisation in dS^R; the
                   prediction along it is exactly eps * dt_pred.
      'weights' : remote mass eps * pi_R  -- physical family; first order slope at eps=0 is
                   -<l, r S^R>/A with r = pi_R p^R/(pi_A p^A) at x*; the 'saturated'
                   predictor uses gamma_R(eps) = eps r/(1+eps r) (= Prop. formula at that eps).
    Validity of the perturbative regime: gamma_R(x*), |dt|/t*, and the curvature c2/c1 of a
    quadratic fit dt(eps) = c1 eps + c2 eps^2 along the homotopy (|c2/c1| << 1 <=> linear).

    exact_remote=True (empirical): dS^R = sigmoid(l)(S^R - S^A) with l in closed form; the
    cancellation S_F - S_A is used only to *check* the Lemma when gamma_R is large enough.
    exact_remote=False (learned): dS^R = S_F - S_A as the network outputs it; contributions
    below the network's score error are not resolvable (flagged).
    If the predicted |dt|/t* < `resolution` the shift is below what the Newton tolerance can
    measure: the remote is reported as negligible and the measured-vs-predicted checks skipped.
    """
    newton_kw = newton_kw or {}
    x, t = fold.x, fold.t
    l, A = q["l"], float(q["A_l"])
    SA, SR, SF = fA.score(x, t), fR.score(x, t), fF.score(x, t)
    logr = float(logr_fn(x, t))
    gR = 1.0 / (1.0 + math.exp(-logr))
    dS_sub = SF - SA
    dS_lemma = gR * (SR - SA)
    dS = dS_lemma if exact_remote else dS_sub
    nd = torch.linalg.norm(dS)
    out = {
        "log_r": logr, "gamma_R": gR, "exact_remote": exact_remote,
        "SA_res_at_fold": float(torch.linalg.norm(SA) * sigma2(t) / (1 + torch.linalg.norm(x))),
        "dS_norm_sigma2": float(nd * sigma2(t)),
        # Remark (eq. rm-atcrit): dS^R(x*) = gamma_R S^R(x*) since S^A(x*) = 0
        "relerr_dS_vs_gammaR_SR": float(torch.linalg.norm(dS - gR * SR) / nd),
        # Lemma remote, checked through the cancellation S_F - S_A: meaningful only if
        # |dS| >> eps_machine |S_A|-scale, i.e. gamma_R not tiny
        "lemma_relerr_subtraction": float(torch.linalg.norm(dS_sub - dS_lemma) / torch.linalg.norm(dS_lemma)),
        "lemma_check_meaningful": bool(gR > 1e-8),
        "cos_dS_l": float((l @ dS) / nd),
    }
    pred = -float(l @ dS) / A
    out["pred_dt"] = pred
    out["pred_dt_over_t"] = pred / float(t)
    out["resolvable"] = bool(abs(pred) / float(t) > resolution)
    out["regime"] = "negligible (below solver resolution)" if not out["resolvable"] else "tested"

    # ---- homotopy S_A + eps dS^R
    if exact_remote:
        builder = lambda e: RemoteHomotopyField(fA, fR, logr_fn, e)
    else:
        builder = lambda e: LinearHomotopyField(fA, fF, e)
    rows, last = _continuation(builder, eps_hom, fold, newton_kw)
    for rw in rows:
        rw["pred_dt"] = rw["eps"] * pred
    ok = [rw for rw in rows if rw["converged"] and rw["eps"] > 0]
    out["homotopy"] = rows
    out["homotopy_reached_1"] = bool(rows and rows[-1]["eps"] == max(eps_hom) and rows[-1]["converged"])
    if len(ok) >= 2:
        E = np.array([rw["eps"] for rw in ok])
        Y = np.array([rw["dt"] for rw in ok])
        c1, c2 = np.linalg.lstsq(np.stack([E, E ** 2], 1), Y, rcond=None)[0]
        out["fit_c1"], out["fit_c2"] = float(c1), float(c2)
        out["fit_c1_relerr_vs_pred"] = float((c1 - pred) / abs(pred)) if pred != 0 else float("nan")
        out["nonlinearity_c2_over_c1"] = float(c2 / c1) if c1 != 0 else float("nan")
        small = ok[0]
        out["small_eps_slope_relerr"] = float((small["dt"] / small["eps"] - pred) / abs(pred))
    if out["homotopy_reached_1"]:
        out["dt_full_measured"] = rows[-1]["dt"]
        out["dt_full_relerr"] = float((rows[-1]["dt"] - pred) / abs(rows[-1]["dt"])) if rows[-1]["dt"] != 0 else float("nan")
    full_fold = last if out["homotopy_reached_1"] else None

    # ---- physical family: remote weight eps * pi_R
    proj_SR = float(l @ SR)
    wrows, _ = _continuation(weight_family, [e for e in eps_weight if e > 0], fold, newton_kw)
    for rw in wrows:
        e = rw["eps"]
        g_e = 1.0 / (1.0 + math.exp(-(math.log(e) + logr)))
        rw["pred_linear"] = -e * math.exp(logr) * proj_SR / A
        rw["pred_saturated"] = -g_e * proj_SR / A
        rw["relerr_linear"] = (rw["dt"] - rw["pred_linear"]) / abs(rw["dt"]) if rw["dt"] != 0 else float("nan")
        rw["relerr_saturated"] = (rw["dt"] - rw["pred_saturated"]) / abs(rw["dt"]) if rw["dt"] != 0 else float("nan")
        rw["eps_r"] = e * math.exp(logr)
    out["weights"] = wrows
    # Order of the first-order error along the weight family: |relerr_linear| ~ C eps^p with
    # p = 1 if the formula is the exact derivative (fit on rows above roundoff, below breakdown).
    good = [rw for rw in wrows if rw["converged"] and 1e-6 < abs(rw["relerr_linear"]) < 0.2
            and abs(rw["dt"]) > 1e3 * resolution * float(t)]
    if len(good) >= 2:
        E = np.log([rw["eps"] for rw in good])
        Y = np.log([abs(rw["relerr_linear"]) for rw in good])
        p, logC = np.polyfit(E, Y, 1)
        out["weights_error_order"] = float(p)
        out["weights_error_coeff"] = float(math.exp(logC))
    out["weights_lost_fold_at_eps"] = next((rw["eps"] for rw in wrows if not rw["converged"]), None)
    return out, full_fold
