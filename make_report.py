"""
make_report.py -- figures and a markdown report from the JSON outputs.

    python make_report.py --pairs results/pairs_empirical results/pairs_learned \
                          --remote results/remote_empirical results/remote_learned --out results/report

Figures
  fig_leverage.png      measured soft/Fisher leverage ratio vs 1/cos(Delta)        (Test 3 + 2)
  fig_timeshift.png     measured dt*/deps vs -<l, dS>/A, all directions and pairs   (Test 2)
  fig_spectrum.png      top eigenvalues of H at the fold, per pair                  (Test 1)
Tables (report.md): Tests 1-3 per pair, Test 4 (remote clusters) per (pair, remote).
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np

from common import POSTERIOR_NOTE, load_json, md_table, posterior_columns


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False})
    return plt


def load_pairs(dirs):
    out = {}
    for dname in dirs:
        rs = [load_json(f) for f in sorted(glob.glob(os.path.join(dname, "pair_*.json")))]
        out[os.path.basename(os.path.normpath(dname))] = [r for r in rs if r.get("found")]
    return out


def load_remote(dirs):
    out = {}
    for dname in dirs:
        out[os.path.basename(os.path.normpath(dname))] = [load_json(f) for f in sorted(glob.glob(os.path.join(dname, "remote_*_R*.json")))]
    return out


def top_eigs(r, learned_spectrum="J"):
    """Unnormalised top eigenvalues stored by Test 1 for one pair result.

    empirical score: eigenvalues of H = sym(J) (J is a true Hessian);
    learned score:   real parts of eig(J) (what Test 1 checks: J is not symmetric), or the
                     eigenvalues of sym(J) with learned_spectrum="sym".
    Results written before the unnormalised values were stored are rescaled exactly: the stored
    values are divided by max|eig sym(J)| = |lambda_min|."""
    s = r["test1_spectrum"]
    scale = abs(float(s.get("eig_scale", s["lambda_min"])))
    if r["backend"] == "empirical" or learned_spectrum == "sym":
        ev = s.get("eig_sym_top5")
        return np.array(ev if ev is not None else np.array(s["eig_sym_top5_rel"]) * scale, dtype=float)
    ev = s.get("eigJ_top5_real")
    return np.array(ev if ev is not None else np.array(s["eigJ_top3_real_rel"]) * scale, dtype=float)


def fig_spectrum(P, path, learned_spectrum="J", yscale="linear"):
    """Top eigenvalues at the fold for every pair, NOT normalised: squares = empirical score,
    dots = learned score.  Pairs are matched by name across the result folders, so the two
    backends of the same pair share a column (side by side)."""
    plt = _plt()
    order, label = [], {}
    for rs in P.values():
        for r in rs:
            key = tuple(r["pair"])
            if key not in label:
                order.append(key)
                label[key] = " / ".join(n.split("/")[0] for n in r["names"])   # "T-shirt/top" -> "T-shirt"
    col = {k: i for i, k in enumerate(order)}
    style = {"empirical": dict(marker="s", color="#2a78d6", off=-0.14,
                               lab=r"empirical: eigenvalues of $H_{t^*}$"),
             "learned": dict(marker="o", color="#eb6834", off=+0.14,
                             lab=(r"learned: Re eig$(J_{t^*})$" if learned_spectrum == "J"
                                  else r"learned: eigenvalues of sym$(J_{t^*})$"))}
    fig, ax = plt.subplots(figsize=(max(4.5, 0.6 * len(order) + 1.5), 3.4))
    seen = set()
    for rs in P.values():
        for r in rs:
            b = r["backend"]
            st = style[b]
            ev = top_eigs(r, learned_spectrum)
            ax.scatter(np.full_like(ev, col[tuple(r["pair"])]) + st["off"], ev, s=26, marker=st["marker"],
                       color=st["color"], edgecolor="white", linewidth=0.6, zorder=3,
                       label=st["lab"] if b not in seen else None)
            seen.add(b)
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([label[k] for k in order], rotation=45, ha="right", fontsize=7)
    ax.axhline(0, color="#0b0b0b", lw=0.7)
    if yscale == "symlog":
        ax.set_yscale("symlog", linthresh=1e-2)
    ax.set(ylabel="top-5 eigenvalues at the fold")
    ax.legend(fontsize=7, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--pairs", nargs="*", default=[])
    p.add_argument("--remote", nargs="*", default=[])
    p.add_argument("--out", default="results/report")
    p.add_argument("--learned-spectrum", choices=["J", "sym"], default="J",
                   help="learned score in fig_spectrum: J = real parts of eig(J) (default, as in Test 1), "
                        "sym = eigenvalues of sym(J)")
    p.add_argument("--spectrum-yscale", choices=["linear", "symlog"], default="linear",
                   help="y axis of fig_spectrum (symlog helps when the top eigenvalue near 0 is hidden by "
                        "the scale of the others)")
    args = p.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    plt = _plt()
    P, R = load_pairs(args.pairs), load_remote(args.remote)
    md = ["# Speciation tests on Fashion-MNIST\n"]
    markers = ["o", "s", "^", "D"]

    if P:
        # ---------------- leverage ratio
        fig, ax = plt.subplots(figsize=(3.6, 3.2))
        allv = [1.0]
        for k, (name, rs) in enumerate(P.items()):
            x = [r["test2_time_shift"]["inv_cos_Delta"] for r in rs]
            y = [r["test2_time_shift"]["leverage_ratio_measured"] for r in rs]
            allv += x + y
            ax.scatter(x, y, marker=markers[k % 4], label=name, zorder=3)
        lim = [0.98, max(allv) * 1.03]
        ax.plot(lim, lim, "k--", lw=0.8, label="y = x")
        ax.set(xlim=lim, ylim=lim, xlabel=r"$1/\cos\Delta$ (theory)", ylabel="measured soft/Fisher time-shift ratio")
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout(); fig.savefig(os.path.join(args.out, "fig_leverage.png")); plt.close(fig)

        # ---------------- time shift: measured vs predicted
        fig, ax = plt.subplots(figsize=(3.6, 3.2))
        for k, (name, rs) in enumerate(P.items()):
            xs, ys = [], []
            for r in rs:
                t = r["fold"]["t"]
                for dname, dd in r["test2_time_shift"]["directions"].items():
                    row = dd["rows"][min(1, len(dd["rows"]) - 1)]
                    xs.append(dd["pred_slope"] / t); ys.append(row["slope"] / t)
            ax.scatter(xs, ys, s=10, marker=markers[k % 4], label=name)
        lo, hi = ax.get_xlim()
        ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
        ax.set(xlabel=r"predicted $-\langle l,\delta S\rangle/(A\,t^*)$", ylabel=r"measured $(dt^*/d\varepsilon)/t^*$")
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout(); fig.savefig(os.path.join(args.out, "fig_timeshift.png")); plt.close(fig)

        # ---------------- spectra (not normalised)
        fig_spectrum(P, os.path.join(args.out, "fig_spectrum.png"), args.learned_spectrum, args.spectrum_yscale)

        for name, rs in P.items():
            rows = []
            for r in rs:
                s, g, ts = r["test1_spectrum"], r["test3_geometry"], r["test2_time_shift"]
                rows.append({"pair": " / ".join(r["names"]), "t*": r["fold"]["t"], **posterior_columns(r),
                             "mu1/|mu_min|": s["lambda1_rel"] if r["backend"] == "empirical" else s["smin_rel"],
                             "mu2/|mu_min|": s["lambda2_rel"], "#nonneg": s["n_nonneg_sym"] if r["backend"] == "empirical" else s["n_nonneg_eigJ"],
                             "W>0": g["W_pd"], "delta-1": g["delta_minus_1"], "sin(u,W^-1 d)": g["sin_u_vs_Winv_d"],
                             "Delta[deg]": g["Delta_deg"], "Kantorovich": g.get("kantorovich_bound", float("nan")),
                             "ratio": ts["leverage_ratio_measured"], "1/cosDelta": ts["inv_cos_Delta"]})
            md += [f"\n## Pairs -- {name}\n", md_table(rows, list(rows[0].keys())) if rows else "(no folds)",
                   "\n" + POSTERIOR_NOTE + "\n"]

    if R:
        for name, rs in R.items():
            rows = [{"pair": "/".join(map(str, r["pair"])), "remote": "+".join(r["remote_names"]), "gamma_R(x*)": r["gamma_R"],
                     "pred dt/t*": r["pred_dt_over_t"],
                     "meas dt/t*": (r["dt_full_measured"] / r["t_pair"]) if "dt_full_measured" in r else float("nan"),
                     "rel.err": r.get("dt_full_relerr", float("nan")), "c2/c1": r.get("nonlinearity_c2_over_c1", float("nan")),
                     "|dS-gR SR|/|dS|": r["relerr_dS_vs_gammaR_SR"], "reached eps=1": r["homotopy_reached_1"]} for r in rs]
            md += [f"\n## Remote clusters -- {name}\n", md_table(rows, list(rows[0].keys())) if rows else "(none)"]

    with open(os.path.join(args.out, "report.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print(f"report written to {args.out}")


if __name__ == "__main__":
    main()
