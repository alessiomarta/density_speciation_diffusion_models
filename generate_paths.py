"""
generate_paths.py -- reverse-time paths of a class pair, for visual inspection of speciation.

    python generate_paths.py --backend empirical --data data/fmnist_pca30.pt --pair 5,7
    python generate_paths.py --backend learned --ckpt ckpt/score_pca30.pt --pair 5,7 --sampler ode
    # reuse the fold found by run_pair_tests (skips the bracketing):
    python generate_paths.py --backend empirical --pair 5,7 --fold-json results/pairs_empirical/pair_5_7.json

What it does
------------
1. Fold (x*, t*, u) of the pair score (located, or read from a run_pair_tests JSON and polished
   by Newton on the extended system).
2. N paths of the reverse dynamics from t_max down to t_min, on a geometric grid with extra
   points around t*:
      reverse SDE   dX = [X + 2 S_t(X)] dτ + sqrt(2) dW̄        (--sampler sde, default)
      prob. flow    dX = [X + S_t(X)] dτ                        (--sampler ode)
   with τ = reverse time (t decreasing).  Initial points are pure noise N(0, I) (--init noise,
   default) or exact samples of p_{t_max} of the pair (--init marginal: alpha x_0 + sigma z);
   with --shared-start all paths start from one point, so that only the noise decides the class.
   The run ends at t_end = min(t*/50, 1e-3), so the last pictures are essentially noise-free.
   With the EMPIRICAL score the endpoints are training images of the pair (the exact score of
   the empirical measure memorises): the paths show how noise is resolved into one class and
   then into one training image.
3. Figures (in --out):
   paths_<a>_<b>.png    three panels vs t (log): <x - x*, d_hat>, <x - x*, u_perp>, gamma_a(x_t).
                        Paths coloured by the class they end in; the class-mode branches
                        (maxima of p_t found by mean-shift from the class seeds) in dark ink;
                        dashed line at t*.  u_perp = soft mode orthogonalised against d_hat, so
                        the two coordinates are orthonormal; the angle Delta is in the title.
   plane_<a>_<b>.png    the same paths in the (d_hat, u_perp) plane for t <= 3 t*, faded before
                        t* and solid after, with x*, the modes and the u / d_hat arrows.
   profile_<a>_<b>.png  1-D log-density along the line x* + s u for several t around t*
                        (line integral of <u, S_t>): the A2 fold -- an inflection at t* that
                        becomes a max/saddle pair for t < t*.
   images_<a>_<b>.png   noise -> image: for each shown path two rows, the state x_t and the
                        denoised E[X_0 | X_t] = (x + sigma^2 S)/alpha, decoded to pixels, with
                        columns spanning the whole run (t* framed).  x_t includes the exact
                        reverse dynamics in the 784-d pixel directions orthogonal to the PCA basis
                        (score -x/sigma^2 there), so the early columns look like pixel noise
                        (--no-pixel-noise to show the PCA part only).
   images_zoom_<a>_<b>.png  denoised estimate only, between 8 t* and t*/8.
                        (Both image grids need the PCA basis V and mean mu in the data file,
                        i.e. a file written by prepare_data.py.)
   paths_<a>_<b>.npz    raw trajectories, times, projections, posteriors, fold data.
   paths_<a>_<b>.json   summary: t*, Delta, fraction ending in each class, commitment times.

Conventions (as everywhere in the package, see common.py)
---------------------------------------------------------
Forward OU process  dX = -X dt + sqrt(2) dW,  X_t = alpha_t X_0 + sigma_t Z,
alpha_t = e^{-t},  sigma_t^2 = 1 - e^{-2t}.  "Reverse time" means t DEcreasing: every time
grid below is stored in decreasing order and figures put large t on the left.
Class a is the first class of --pair (blue in all figures), class b the second (orange).
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np
import torch

from analysis import geometry_empirical, geometry_learned
from common import DTYPE, alpha, get_device, load_json, save_json, set_seed, sigma2, sym, tt, unit
from fields import mixture_weight
from folds import FoldConfig, find_modes, fold_quantities, jac_x, solve_fold
from run_pair_tests import add_fold_args, find_fold, load_backend, pair_fields

# Colours: slots 1-2 of the reference categorical palette for class a / class b, dark ink for
# the modes of p_t and for t*, muted grey for path segments before t* in the plane figure.
C_A, C_B, INK, MUTED = "#2a78d6", "#eb6834", "#0b0b0b", "#8a8984"


# =========================================================================== time grid
def time_grid(t_max, t_min, t_star, n_steps, n_refine):
    """Decreasing time grid for the integration.

    * n_steps points geometrically spaced on [t_min, t_max]: a constant ratio h/t between step
      size and time.  This is what keeps explicit Euler stable at small t, where the score is
      stiff (its Jacobian scales like 1/sigma_t^2 ~ 1/(2t)): stability needs h/sigma_t^2 < ~1.
      With the defaults (1200 points over ~8 decades) h/t is about 1e-2.
    * n_refine extra points geometrically spaced on [t*/3, 3 t*], so that the passage through
      the fold is finely resolved and the recorded states are dense around t*.
    * t* itself, so that the state AT the fold time is recorded exactly.
    np.unique sorts increasingly and removes duplicates; [::-1] makes the grid decreasing."""
    g = np.geomspace(t_max, t_min, n_steps)
    lo, hi = max(t_star / 3, t_min), min(3 * t_star, t_max)
    r = np.geomspace(hi, lo, n_refine)
    return np.unique(np.concatenate([g, r, [t_star]]))[::-1].copy()


# =========================================================================== integration
@torch.no_grad()
def integrate(field, x0, ts, sampler, gen, record_every=1):
    """Integrate the reverse dynamics on the decreasing grid ts, for a batch of paths.

    Reverse SDE (Anderson): for the forward drift f(x) = -x and diffusion g = sqrt(2), the
    time reversal has drift -f + g^2 S = x + 2 S_t(x) in the reverse time tau = t_max - t:
        x <- x + h (x + 2 S_t(x)) + sqrt(2 h) z,      z ~ N(0, I)       (Euler-Maruyama)
    Probability-flow ODE: same marginals p_t, deterministic, drift -f + g^2 S / 2 = x + S_t(x):
        x <- x + h (x + S_t(x))                                         (explicit Euler)
    In both cases h = t_k - t_{k+1} > 0 and the drift is evaluated at the left end of the step,
    i.e. at the LARGER time t_k (explicit scheme in reverse time).

    x0  : (B, d) initial points at t = ts[0]
    gen : torch.Generator, so that the Brownian increments are reproducible (seeded in main)
    Returns X of shape (n_recorded, B, d) and the recorded times (record_every=1: every step)."""
    x = x0.clone()
    X, T = [x.clone()], [ts[0]]
    for k in range(len(ts) - 1):
        t, h = ts[k], ts[k] - ts[k + 1]
        tk = tt(t, x)                                # 0-dim tensor with x's dtype/device
        S = field.score(x, tk)                       # (B, d) score at the current states
        if sampler == "sde":
            # noise drawn on CPU with the seeded generator, then moved: reproducible on any device
            z = torch.randn(x.shape, generator=gen, dtype=x.dtype).to(x.device)
            x = x + h * (x + 2.0 * S) + math.sqrt(2.0 * h) * z
        else:
            x = x + h * (x + S)
        if (k + 1) % record_every == 0 or k == len(ts) - 2:
            X.append(x.clone())
            T.append(ts[k + 1])
    return torch.stack(X), np.array(T)


# =========================================================================== posteriors
@torch.no_grad()
def posterior_a(F, backend, a, b, X, T):
    """gamma_a(x_t) = P(class a | X_t = x_t) along every path, shape (n_times, B).

    Empirical backend: exact, gamma_a = sigmoid(L_a - L_b) with L_c the log-mass of class c
    (log of pi_c p_t(x | c), see empirical.py).
    Learned backend: there is no density, only scores.  For a two-class mixture
    S_pair = gamma_a S^a + gamma_b S^b holds identically, so gamma_a is recovered by least
    squares from the three network outputs (fields.mixture_weight) and clipped to [0, 1]; it is
    an estimate whose quality depends on how consistent the three conditional outputs are."""
    out = []
    for k in range(X.shape[0]):
        t = tt(T[k], X)
        if backend == "empirical":
            La = F["mix"].logmass_mean(X[k], t, [a])[0]
            Lb = F["mix"].logmass_mean(X[k], t, [b])[0]
            out.append(torch.sigmoid(La - Lb))
        else:
            g = mixture_weight(F["pair"].score(X[k], t), F["a"].score(X[k], t), F["b"].score(X[k], t))
            out.append(g.clamp(0, 1))
    return torch.stack(out)


# =========================================================================== mode branches
def mode_branches(field, means, t_star, t_max, t_min, n=40):
    """Maxima of p_t reached by mean-shift from the two class seeds alpha_t m_a, alpha_t m_b,
    on a geometric grid of n times between 6 t* and t*/6 (clipped to the run), plus t* (1-0.001)
    just below the fold.

    Above t* both seeds usually end on the same maximum (one mode).  Below t* they end on two
    different maxima.  Near t* one of the two branches JUMPS: that seed switches to the newborn
    maximum created at the fold -- the jump in the figure is the fold, not a numerical glitch.
    Returns a list of (t, modes (2, d), all_converged).  Seeds that did not converge (slow
    mean-shift very close to the fold) are still plotted at their last iterate."""
    cfg = FoldConfig(ms_max_blocks=30)              # cheaper than the fold location defaults
    ts = np.unique(np.concatenate([np.geomspace(min(t_max, 6 * t_star), max(t_min, t_star / 6), n),
                                   [t_star * 0.999]]))[::-1]
    rows = []
    for t in ts:
        tk = tt(t, means)
        M, conv = find_modes(field, alpha(tk) * means, tk, cfg)
        rows.append((t, M.clone(), bool(conv.all())))
    return rows


# =========================================================================== 1-D profile
@torch.no_grad()
def profile_along(field, x_star, u, t_list, s_max, n=401):
    """1-D section of log p_t along the soft mode through the fold point:
        log p_t(x* + s u) - log p_t(x*) = int_0^s <u, S_t(x* + s' u)> ds'
    computed with the cumulative trapezoid rule on n points of [-s_max, s_max], normalised to 0
    at s = 0 (the middle point; n odd).  Using the score instead of the density makes the same
    code work for both backends.

    Caveats: (i) the Lyapunov-Schmidt reduction follows a curve tangent to u at x*, not the
    straight line, so the section is accurate near x* only; (ii) for the learned score (not a
    gradient) this is the line integral of a non-conservative field: read the shape, not the
    values.  Returns s (n,) and the profiles (len(t_list), n)."""
    s = torch.linspace(-s_max, s_max, n, dtype=x_star.dtype, device=x_star.device)
    P = x_star[None, :] + s[:, None] * u[None, :]          # (n, d) points on the line
    out = []
    for t in t_list:
        g = field.score(P, tt(t, x_star)) @ u              # directional derivative <u, S_t>
        cum = torch.cat([torch.zeros(1, dtype=g.dtype, device=g.device),
                         torch.cumsum(0.5 * (g[1:] + g[:-1]) * (s[1:] - s[:-1]), 0)])
        out.append((cum - cum[n // 2]).cpu().numpy())
    return s.cpu().numpy(), np.stack(out)


# =========================================================================== figures
def _plt():
    """matplotlib with a non-interactive backend (works on headless GPU nodes) and a quiet style:
    no top/right spines, light grid, grey axes, so that the data carry the contrast."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "figure.dpi": 150, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#52514e",
                         "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e", "ytick.color": "#52514e",
                         "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6})
    return plt


def fig_paths(path, T, Pd, Pu, G, end_a, branches, x_star, e1, e2, t_star, names, delta_deg, sampler):
    """Three stacked panels sharing a log t axis (inverted: reverse time runs left to right):
        top     <x_t - x*, d_hat>    coordinate along the Fisher (classifier) direction
        middle  <x_t - x*, u_perp>   coordinate along the soft mode, orthogonalised
        bottom  gamma_a(x_t)         class posterior
    One thin line per path, coloured by the class it ends in (end_a); the two mode branches in
    thick dark ink (top two panels); dashed vertical line at t*."""
    plt = _plt()
    fig, axs = plt.subplots(3, 1, figsize=(6.4, 7.2), sharex=True)
    for i in range(Pd.shape[1]):
        c = C_A if end_a[i] else C_B
        axs[0].plot(T, Pd[:, i], color=c, lw=0.7, alpha=0.55)
        axs[1].plot(T, Pu[:, i], color=c, lw=0.7, alpha=0.55)
        axs[2].plot(T, G[:, i], color=c, lw=0.7, alpha=0.55)
    # mode branches projected on the same two coordinates
    bt = np.array([b[0] for b in branches])
    for j in range(2):
        bd = np.array([float((b[1][j] - x_star) @ e1) for b in branches])
        bu = np.array([float((b[1][j] - x_star) @ e2) for b in branches])
        axs[0].plot(bt, bd, color=INK, lw=2.0, label="modes of $p_t$" if j == 0 else None)
        axs[1].plot(bt, bu, color=INK, lw=2.0)
    for ax in axs:
        ax.axvline(t_star, color=INK, ls="--", lw=0.9)
        ax.set_xscale("log")
    axs[0].text(t_star, 1.0, f" $t^*$={t_star:.3g}", transform=axs[0].get_xaxis_transform(), va="top", fontsize=8)
    axs[0].set_ylabel(r"$\langle x-x^*,\hat d\rangle$")
    axs[1].set_ylabel(r"$\langle x-x^*,u_\perp\rangle$")
    axs[2].set_ylabel(fr"$\gamma_{{a}}(x_t)$  (a = {names[0]})")
    axs[2].set_ylim(-0.03, 1.03)
    axs[2].set_xlabel("t   (reverse time runs right to left)")
    axs[0].invert_xaxis()                        # shared x: inverting one inverts all three
    from matplotlib.lines import Line2D
    axs[0].legend(handles=[Line2D([], [], color=C_A, label=f"ends in {names[0]}"),
                           Line2D([], [], color=C_B, label=f"ends in {names[1]}"),
                           Line2D([], [], color=INK, lw=2, label="modes of $p_t$")],
                  fontsize=7, frameon=False, loc="best")
    fig.suptitle(f"{names[0]} / {names[1]} -- {sampler.upper()} paths;  $\\Delta$ = {delta_deg:.1f}°", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_plane(path, T, Pd, Pu, end_a, branches, x_star, e1, e2, u, d_hat, t_star, names):
    """Paths in the orthonormal plane (d_hat, u_perp) through x*, restricted to t <= 3 t*
    (earlier states are dominated by noise and would only fill the picture).  Segments before
    t* in grey, after t* in the colour of the final class; mode branches in dark ink; x* as a
    dot; arrows for d_hat and for the soft mode u itself (u is NOT u_perp: the angle between the
    two arrows is the Fisher / soft-mode misalignment Delta)."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    win = T <= 3 * t_star
    T, Pd, Pu = T[win], Pd[win], Pu[win]
    branches = [b_ for b_ in branches if b_[0] <= 3 * t_star]
    before = T >= t_star
    for i in range(Pd.shape[1]):
        c = C_A if end_a[i] else C_B
        ax.plot(Pd[before, i], Pu[before, i], color=MUTED, lw=0.5, alpha=0.35)
        ax.plot(Pd[~before, i], Pu[~before, i], color=c, lw=0.7, alpha=0.6)
    for j in range(2):
        bd = [float((b[1][j] - x_star) @ e1) for b in branches]
        bu = [float((b[1][j] - x_star) @ e2) for b in branches]
        ax.plot(bd, bu, color=INK, lw=2.0)
    ax.scatter([0], [0], s=40, color=INK, zorder=5, edgecolor="white", linewidth=1.5)
    ax.annotate("$x^*$", (0, 0), xytext=(6, 6), textcoords="offset points")
    L = 0.25 * max(np.ptp(Pd), np.ptp(Pu))       # arrow length: a quarter of the data extent
    for v, lab in [(d_hat, r"$\hat d$"), (u, r"$u$")]:
        vx, vy = float(v @ e1) * L, float(v @ e2) * L
        ax.annotate("", xy=(vx, vy), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=INK, lw=1.2))
        ax.annotate(lab, (vx, vy), xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel(r"$\langle x-x^*,\hat d\rangle$")
    ax.set_ylabel(r"$\langle x-x^*,u_\perp\rangle$")
    ax.set_title(f"{names[0]} / {names[1]}, t <= 3t*: grey = before t*, colour = after; black = modes", fontsize=9)
    ax.set_aspect("equal", adjustable="datalim")  # equal scales, so the angle Delta is not distorted
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_profile(path, s, prof, t_list, t_star, names):
    """The 1-D sections of log p_t along x* + s u, one curve per time in t_list, in a single-hue
    ramp (lighter = larger t); the curve at t = t* dashed in dark ink.  Expected picture of an
    A2 fold: no critical point near s = 0 for t > t*, a degenerate one (flat inflection) at t*,
    a max/saddle pair separating for t < t*."""
    plt = _plt()
    import matplotlib
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    cmap = matplotlib.colormaps["Blues"]
    for k, (t, p) in enumerate(zip(t_list, prof)):
        is_star = abs(t / t_star - 1) < 1e-9
        ax.plot(s, p, color=INK if is_star else cmap(0.35 + 0.6 * k / max(1, len(t_list) - 1)),
                lw=2.0 if is_star else 1.2, ls="--" if is_star else "-",
                label=f"t = {t / t_star:.2f} t*" + (" (fold)" if is_star else ""))
    ax.set_xlabel(r"$s$  along $x^* + s\,u$")
    ax.set_ylabel(r"$\log p_t(x^*+su) - \log p_t(x^*)$")
    ax.set_title(f"{names[0]} / {names[1]}: 1-D section along the soft mode", fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def to_pixels(centered, mu, pixel_range):
    """Centred pixel vectors (..., 784) -> displayable images in [0, 1], shape (..., 28, 28).

    prepare_data.py centres the pixels with the training mean mu before the PCA, so the OU
    process acts on CENTRED images: the picture of a state is mu + (centred state).  Pixels in
    [-1, 1] ("pm1") are mapped back to [0, 1]; values outside are clipped (large noise)."""
    img = centered + mu
    if pixel_range == "pm1":
        img = (img + 1) / 2
    return np.clip(img, 0, 1).reshape(*centered.shape[:-1], 28, 28)


def fig_image_paths(path, rows, T, t_star, title):
    """Grid of 28x28 images: one row per entry of `rows` = (images (n_times, 28, 28), row label,
    label colour), one column per time in T.  Inverted grey map (garments dark on white, as
    FMNIST pixels are bright on dark).  The column closest to t* (in log t) gets a thick frame
    and the bold title "t*"; the other columns are labelled in units of t*."""
    plt = _plt()
    nt, nr = len(T), len(rows)
    fig, axs = plt.subplots(nr, nt, figsize=(0.82 * nt + 0.6, 0.86 * nr + 0.5))
    axs = np.atleast_2d(axs)
    j_star = int(np.argmin(np.abs(np.log(T / t_star))))
    for i, (imgs, lab, col) in enumerate(rows):
        for j in range(nt):
            ax = axs[i, j]
            ax.imshow(imgs[j], cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color(INK if j == j_star else "#d6d5d0")
                sp.set_linewidth(1.8 if j == j_star else 0.5)
            if i == 0:
                ax.set_title("t*" if j == j_star else f"{T[j] / t_star:.2g}t*", fontsize=7,
                             fontweight="bold" if j == j_star else "normal")
            if j == 0:
                ax.set_ylabel(lab, fontsize=6.5, color=col, rotation=0, ha="right", va="center")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


@torch.no_grad()
def complement_paths(V, ts, rec_idx, n, sampler, gen, device):
    """Exact reverse dynamics in the 784 - d pixel directions orthogonal to the PCA basis.

    Why: the model lives in the d PCA coordinates, so decoding x_t through V alone gives smooth
    blobs instead of pixel noise.  But the data were TRUNCATED to span(V) (prepare_data keeps d
    components), so p_0 restricted to the orthogonal complement is a Dirac at 0.  There the score
    is exactly -x_perp / sigma_t^2 and x_perp_t ~ N(0, sigma_t^2 P_perp): adding this component
    is part of the same diffusion on R^784, not decoration.

    How: same Euler(-Maruyama) scheme and same grid as the PCA part.  The dynamics is linear and
    isotropic, so it commutes with the projector P_perp = I - V V^T: integrate in R^784 and
    project only the recorded states.  Starts from sigma_{ts[0]} xi (exact marginal; for
    --init noise this differs from N(0, I) by O(alpha^2), negligible at the default start).
    The noise uses the same generator as the main integration (drawn after it, so the PCA
    paths are unaffected).

    rec_idx: indices into ts of the states to return.  Returns (len(rec_idx), n, 784)."""
    Vt = torch.as_tensor(V, dtype=DTYPE, device=device)
    Vt = Vt / torch.linalg.norm(Vt, dim=0, keepdim=True)    # orthonormal columns (unit PCs)
    P = lambda w: w - (w @ Vt) @ Vt.T                        # projector on span(V)^perp
    t0 = torch.tensor(ts[0], dtype=DTYPE)
    x = torch.sqrt(sigma2(t0)).to(device) * torch.randn(n, 784, generator=gen, dtype=DTYPE).to(device)
    out, want = [], set(int(k) for k in rec_idx)
    if 0 in want:
        out.append((0, P(x)))
    for k in range(len(ts) - 1):
        t, h = ts[k], ts[k] - ts[k + 1]
        s2 = float(-np.expm1(-2 * t))                       # sigma_t^2, accurate for small t
        S = -x / s2                                          # exact score of N(0, sigma^2 I)
        if sampler == "sde":
            x = x + h * (x + 2 * S) + math.sqrt(2 * h) * torch.randn(n, 784, generator=gen, dtype=DTYPE).to(device)
        else:
            x = x + h * (x + S)
        if k + 1 in want:
            out.append((k + 1, P(x)))
    order = {k: i for i, k in enumerate(rec_idx)}
    res = [None] * len(rec_idx)
    for k, v in out:
        res[order[k]] = v
    return torch.stack(res).cpu().numpy()


# =========================================================================== main
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", choices=["empirical", "learned"], required=True)
    p.add_argument("--data", default="data/fmnist_pca30.pt")
    p.add_argument("--ckpt", default=None)
    p.add_argument("--pair", default="5,7")
    p.add_argument("--fold-json", default=None, help="pair_<a>_<b>.json from run_pair_tests (skips bracketing)")
    p.add_argument("--sampler", choices=["sde", "ode"], default="sde")
    p.add_argument("--n-paths", type=int, default=64)
    p.add_argument("--shared-start", action="store_true", help="all paths start from the same initial point")
    p.add_argument("--init", choices=["noise", "marginal"], default="noise",
                   help="noise: x ~ N(0, I) (pure noise, default); marginal: exact sample of p_{t_start} of the pair")
    p.add_argument("--t-start", type=float, default=None, help="default: max(4, 20 t*)")
    p.add_argument("--t-end", type=float, default=None, help="default: min(t*/50, 1e-3)")
    p.add_argument("--n-steps", type=int, default=800, help="geometric steps over the whole run")
    p.add_argument("--n-refine", type=int, default=400, help="extra steps on [t*/3, 3t*]")
    p.add_argument("--n-images", type=int, default=6, help="paths shown in the image grid")
    p.add_argument("--n-image-times", type=int, default=12, help="columns of the image grids")
    p.add_argument("--no-pixel-noise", dest="pixel_noise", action="store_false",
                   help="show x_t decoded from the PCA coordinates only (no noise in the other 784-d pixels)")
    p.add_argument("--out", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--n-per-class", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    add_fold_args(p)                                  # --t-max, --newton-tol, ... (fold location)
    args = p.parse_args(argv)

    # ------------------------------------------------------------------ data and score field
    set_seed(args.seed)
    device = get_device(args.device)
    out = args.out or f"results/paths_{args.backend}"
    os.makedirs(out, exist_ok=True)
    data, Z, y, names_all, model, counts = load_backend(args, device)   # model is None for empirical
    K = len(names_all)
    a, b = (int(z) for z in args.pair.split(","))
    names = [names_all[a], names_all[b]]
    # F["pair"] is the score field of the pair; F also holds the class-conditional fields
    # (learned) or the EmpiricalMixture (empirical), and the two class means used as seeds
    F = pair_fields(args, a, b, Z, y, model, counts, K, device)
    field, means = F["pair"], F["means"]

    # ------------------------------------------------------------------ fold (x*, t*, u)
    if args.fold_json:
        # reuse the fold of run_pair_tests: its (x, t) is a converged solution; v is not stored,
        # so take the top eigenvector of sym(J) as initial null vector and re-polish by Newton
        js = load_json(args.fold_json)
        x0 = torch.tensor(js["fold"]["x"], dtype=DTYPE, device=device)
        t0 = torch.tensor(js["fold"]["t"], dtype=DTYPE, device=device)
        _, ev = torch.linalg.eigh(sym(jac_x(field, x0, t0)))
        fold = solve_fold(field, x0, t0, ev[:, -1], tol=args.newton_tol)
    else:
        fold, info = find_fold(args, field, F, Z, y, a, b)
        if fold is None:
            # exit code 3: "no fold" is a result, not a crash (the shell drivers rely on it)
            print(f"no speciation detected for {names}: {info.get('reason')}")
            sys.exit(3)
    t_star = float(fold.t)
    # Fisher direction d_hat from the geometry at the fold, then the null vectors oriented so
    # that <u, d_hat> > 0 (sign conventions only; the figures do not depend on them otherwise)
    q0 = fold_quantities(field, fold)
    if args.backend == "empirical":
        geom = geometry_empirical(F["mix"], a, b, fold.x, fold.t, q0["r"])
    else:
        geom = geometry_learned(F["a"], F["b"], field, fold.x, fold.t, q0["r"])
    d_hat = geom["d_hat"]
    q = fold_quantities(field, fold, orient=d_hat)
    u, x_star = q["r"], fold.x                        # u = right null vector (= soft mode if J sym)
    # orthonormal plotting basis: e1 = Fisher direction, e2 = soft mode with its d_hat part removed
    e1 = d_hat
    e2 = unit(u - (u @ e1) * e1)
    print(f"{names[0]} / {names[1]}: t* = {t_star:.5g}, Delta = {geom['Delta_deg']:.2f} deg, "
          f"Newton {'ok' if fold.converged else 'NOT converged'}")

    # ------------------------------------------------------------------ paths
    # start where p_t is (essentially) N(0, I); end where the remaining noise is small
    t_start = args.t_start or max(4.0, 20 * t_star)
    t_end = args.t_end or min(t_star / 50, 1e-3)     # sigma ~ 0.045 at t = 1e-3
    ts = time_grid(t_start, t_end, t_star, args.n_steps, args.n_refine)
    gen = torch.Generator().manual_seed(args.seed)    # one generator for all randomness below
    idx_pair = torch.cat([(y.cpu() == c).nonzero(as_tuple=True)[0] for c in (a, b)])
    n0 = 1 if args.shared_start else args.n_paths     # number of distinct initial points
    t0 = tt(ts[0], Z)
    noise = torch.randn(n0, Z.shape[1], generator=gen, dtype=DTYPE).to(device)
    if args.init == "noise":
        # pure noise: the OU stationary law N(0, I), as in standard generation; it differs from
        # p_{t_start} by O(alpha_{t_start}) (printed below)
        x0 = noise
    else:
        # exact sample of p_{t_start} of the pair: alpha x_0 + sigma z, x_0 a training image
        pick = idx_pair[torch.randint(0, idx_pair.numel(), (n0,), generator=gen)]
        x0 = alpha(t0) * Z[pick.to(Z.device)] + torch.sqrt(sigma2(t0)) * noise
    print(f"start: {'pure noise N(0,I)' if args.init == 'noise' else 'exact sample of p_t'} at t = {ts[0]:.3g} "
          f"(alpha = {float(alpha(t0)):.2e});  end: t = {ts[-1]:.3g} (sigma = {math.sqrt(float(sigma2(tt(ts[-1], Z)))):.3f})")
    if args.shared_start:
        x0 = x0.expand(args.n_paths, -1).clone()      # same point, independent noise afterwards
    X, T = integrate(field, x0, ts, args.sampler, gen)   # X: (n_times, n_paths, d)
    print(f"integrated {args.n_paths} {args.sampler.upper()} paths on {len(ts)} steps, t: {ts[0]:.3g} -> {ts[-1]:.3g}")

    # ------------------------------------------------------------------ per-path diagnostics
    G = posterior_a(F, args.backend, a, b, X, T)      # (n_times, n_paths)
    end_a = (G[-1] > 0.5).cpu().numpy()               # final class of each path (True = class a)
    Pd = ((X - x_star) @ e1).cpu().numpy()            # coordinate along d_hat
    Pu = ((X - x_star) @ e2).cpu().numpy()            # coordinate along u_perp
    Gn = G.cpu().numpy()
    # "commitment time" of a path: the LAST time (in reverse time) at which gamma_a crosses 1/2,
    # i.e. after it the path never changes side again.  NaN if it never crosses (typical of
    # ODE paths, which mostly stay on the side they start on).  This is a descriptive statistic,
    # not a quantity predicted by the theory: compare it with t*.
    commit = []
    for i in range(Gn.shape[1]):
        side = Gn[:, i] > 0.5
        flips = np.nonzero(side[1:] != side[:-1])[0]
        commit.append(T[flips[-1] + 1] if len(flips) else np.nan)
    commit = np.array(commit)
    crossed = ~np.isnan(commit)
    med = float(np.median(commit[crossed])) if crossed.any() else float("nan")
    print(f"ends in {names[0]}: {int(end_a.sum())}/{len(end_a)};  {int(crossed.sum())} paths cross gamma_a = 1/2, "
          f"median last crossing = {med:.4g} = {med / t_star:.2f} t*")

    # ------------------------------------------------------------------ mode branches and profile
    branches = mode_branches(field, means, t_star, t_start, t_end)
    s_max = 3.0 * math.sqrt(float(sigma2(fold.t)))    # +-3 noise std at t* along u
    t_list = [2.0 * t_star, 1.3 * t_star, t_star, 0.75 * t_star, 0.5 * t_star]
    s, prof = profile_along(field, x_star, u, t_list, s_max)

    # ------------------------------------------------------------------ figures
    tag = f"{a}_{b}"
    fig_paths(os.path.join(out, f"paths_{tag}.png"), T, Pd, Pu, Gn, end_a, branches, x_star, e1, e2,
              t_star, names, geom["Delta_deg"], args.sampler)
    fig_plane(os.path.join(out, f"plane_{tag}.png"), T, Pd, Pu, end_a, branches, x_star, e1, e2, u, d_hat, t_star, names)
    fig_profile(os.path.join(out, f"profile_{tag}.png"), s, prof, t_list, t_star, names)

    # image grids: only if the data file has the PCA basis (prepare_data.py output)
    if "V" in data and "mu" in data and data["V"].shape[0] == 784:
        V, mu = data["V"].numpy(), data["mu"].numpy()       # V: (784, d) PCs, mu: (784,) mean
        prange, scale = data.get("pixel_range", "pm1"), float(data.get("scale", 1.0))
        # paths shown: half from each final class when possible (fills up from the other class)
        ia, ib = np.nonzero(end_a)[0], np.nonzero(~end_a)[0]
        h = args.n_images // 2
        idx = np.concatenate([ia[:h], ib[:args.n_images - min(h, len(ia))]])[: args.n_images]
        lab = lambda i: names[0][:8] if end_a[i] else names[1][:8]
        col = lambda i: C_A if end_a[i] else C_B

        def columns(t_hi, t_lo, n):
            """Indices into T of ~n recorded times, geometric from t_hi to t_lo, t* always
            included (nearest recorded time in log t; duplicates removed)."""
            tg = np.unique(np.concatenate([np.geomspace(t_hi, t_lo, n - 1), [t_star]]))[::-1]
            kk = sorted(set(int(np.argmin(np.abs(np.log(T / g)))) for g in tg))
            return kk

        def denoised(kk):
            """Tweedie estimate E[X_0 | X_t = x] = (x + sigma_t^2 S_t(x)) / alpha_t for the shown
            paths at the recorded times kk, in centred pixels: (len(kk), n_shown, 784).
            For the empirical score this is a posterior-weighted AVERAGE of training images, so
            it never looks noisy: blurry pair mean at large t, one class / one image at small t."""
            with torch.no_grad():
                D = torch.stack([(X[k, idx] + sigma2(tt(T[k], X)) * field.score(X[k, idx], tt(T[k], X)))
                                 / alpha(tt(T[k], X)) for k in kk])
            return (D.cpu().numpy() / scale) @ V.T            # undo --scale, back to pixels

        # (a) full path: noise -> image. Columns geometric over the whole run, t* included.
        kk = columns(T[0], T[-1], args.n_image_times)
        Xpca = (X[kk][:, idx].cpu().numpy() / scale) @ V.T     # centred pixels, PCA part of x_t
        if args.pixel_noise:
            Xpix = Xpca + complement_paths(V, ts, kk, len(idx), args.sampler, gen, device)
        else:
            Xpix = Xpca
        D = denoised(kk)
        rows = []
        for i_loc, i in enumerate(idx):                         # two rows per path
            rows.append((to_pixels(Xpix[:, i_loc], mu, prange), f"{lab(i)}\n$x_t$", col(i)))
            rows.append((to_pixels(D[:, i_loc], mu, prange), r"$E[X_0|X_t]$", col(i)))
        noise_note = "PCA part + exact complement noise" if args.pixel_noise else "PCA part only"
        fig_image_paths(os.path.join(out, f"images_{tag}.png"), rows, T[kk], t_star,
                        f"{names[0]} / {names[1]}: noise $\\to$ image ({args.sampler.upper()}); "
                        f"rows: state $x_t$ ({noise_note}) and denoised $E[X_0|X_t]$; framed: $t^*$")
        # (b) zoom on the speciation window, denoised only (what the path is committing to)
        kz = columns(min(8 * t_star, T[0]), max(t_star / 8, T[-1]), args.n_image_times)
        Dz = denoised(kz)
        rows_z = [(to_pixels(Dz[:, i_loc], mu, prange), lab(i), col(i)) for i_loc, i in enumerate(idx)]
        fig_image_paths(os.path.join(out, f"images_zoom_{tag}.png"), rows_z, T[kz], t_star,
                        f"{names[0]} / {names[1]}: denoised $E[X_0|X_t]$ around speciation (8t* $\\to$ t*/8)")
    else:
        print("(no PCA basis in the data file: image grids skipped)")

    # ------------------------------------------------------------------ raw data and summary
    np.savez_compressed(os.path.join(out, f"paths_{tag}.npz"), X=X.cpu().numpy(), T=T, gamma_a=Gn,
                        proj_dhat=Pd, proj_uperp=Pu, end_in_a=end_a, commit_time=commit,
                        x_star=x_star.cpu().numpy(), t_star=t_star, u=u.cpu().numpy(), d_hat=d_hat.cpu().numpy())
    save_json({"pair": [a, b], "names": names, "t_star": t_star, "Delta_deg": geom["Delta_deg"],
               "sampler": args.sampler, "n_paths": args.n_paths, "shared_start": args.shared_start,
               "frac_end_in_a": float(end_a.mean()), "n_crossing_half": int(crossed.sum()),
               "median_commit_time": med, "median_commit_over_tstar": med / t_star},
              os.path.join(out, f"paths_{tag}.json"))
    print(f"figures in {out}/")


if __name__ == "__main__":
    main()
