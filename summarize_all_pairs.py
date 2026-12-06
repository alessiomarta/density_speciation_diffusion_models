"""
summarize_all_pairs.py -- one table and a few figures over ALL pairs (Tests 1-4).

    python summarize_all_pairs.py --pairs results/all_pairs_empirical/pairs \
                                  --remote results/all_pairs_empirical/remote \
                                  --out results/all_pairs_empirical/summary

make_report.py draws one curve per (pair, remote), which is unreadable with 45 pairs x 9
remotes.  This script aggregates instead.

Outputs (--out)
  pairs.md / pairs.csv     one row per pair: t*, class purity, Test 1 (spectrum), Test 3
                           (delta_t - 1, sin(u, W^-1 d), Delta, Kantorovich), Test 2 (slope errors,
                           leverage ratio vs 1/cos Delta), status (fold / no fold / error)
  remote.md / remote.csv   one row per (pair, remote): gamma_R(x*), predicted and measured dt/t*,
                           first-order error at the full law, error order along the weight
                           family, eps at which the fold is lost, regime
  checks.md                pass counts: how many pairs satisfy each statement, with the worst value
  fig_leverage_all.png     measured soft/Fisher ratio vs 1/cos Delta, all pairs
  fig_remote_validity.png  |relative error of the first-order shift at the full law| vs
                           |predicted dt/t*|, all (pair, remote): inside the perturbative regime the
                           error should scale like the shift itself (slope 1 in log-log)
"""
from __future__ import annotations

import argparse
import csv
import glob
import math
import os

import numpy as np

from common import POSTERIOR_NOTE, load_json, md_table, posterior_columns


def _f(x):
    """Robust float (JSON stores nan/inf as strings)."""
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def pair_rows(d):
    rows = []
    for f in sorted(glob.glob(os.path.join(d, "pair_*_*.json"))):
        if f.endswith(".error.json"):
            continue
        r = load_json(f)
        row = {"pair": f"{r['pair'][0]},{r['pair'][1]}", "names": " / ".join(r["names"])}
        if not r.get("found"):
            row["status"] = "no fold"
            rows.append(row)
            continue
        s, g, ts = r["test1_spectrum"], r["test3_geometry"], r["test2_time_shift"]
        k = min(1, len(ts["directions"]["soft"]["rows"]) - 1)
        emp = r["backend"] == "empirical"
        row.update({
            "status": "fold" if r["fold"]["converged"] else "fold (Newton not converged)",
            "t*": _f(r["fold"]["t"]),
            **posterior_columns(r),
            "T1_pass": s["pass"],
            "mu1_rel": _f(s["lambda1_rel"] if emp else s["smin_rel"]),
            "mu2_rel": _f(s["lambda2_rel"]),
            "n_nonneg": s["n_nonneg_sym"] if emp else s["n_nonneg_eigJ"],
            "W_pd": g["W_pd"],
            "delta-1": _f(g["delta_minus_1"]),
            "sin(u,W^-1d)": _f(g["sin_u_vs_Winv_d"]),
            "Delta_deg": _f(g["Delta_deg"]),
            "kantorovich_ok": g.get("kantorovich_holds"),
            "T2_relerr_soft": _f(ts["directions"]["soft"]["rows"][k]["rel_err"]),
            "T2_relerr_random": _f(ts["directions"]["random"]["rows"][k]["rel_err"]),
            "ratio_meas": _f(ts["leverage_ratio_measured"]),
            "1/cosDelta": _f(ts["inv_cos_Delta"]),
        })
        rows.append(row)
    for f in sorted(glob.glob(os.path.join(d, "pair_*_*.error.json"))):
        r = load_json(f)
        rows.append({"pair": f"{r['pair'][0]},{r['pair'][1]}", "names": " / ".join(r["names"]),
                     "status": "ERROR " + r["error"][:60]})
    return rows


def remote_rows(d):
    rows = []
    for f in sorted(glob.glob(os.path.join(d, "remote_*_R*.json"))):
        if f.endswith(".error.json"):
            continue
        r = load_json(f)
        t = _f(r["t_pair"])
        rows.append({
            "pair": f"{r['pair'][0]},{r['pair'][1]}",
            "remote": "+".join(map(str, r["remote"])),
            "remote_names": "+".join(n[:7] for n in r["remote_names"]) if len(r["remote"]) <= 2 else f"{len(r['remote'])} classes",
            "gamma_R": _f(r["gamma_R"]),
            "regime": r.get("regime", ""),
            "pred_dt/t*": _f(r["pred_dt_over_t"]),
            "meas_dt/t*": _f(r.get("dt_full_measured")) / t,
            "relerr_full": _f(r.get("dt_full_relerr")),
            "small_eps_relerr": _f(r.get("small_eps_slope_relerr")),
            "c2/c1": _f(r.get("nonlinearity_c2_over_c1")),
            "err_order": _f(r.get("weights_error_order")),
            "fold_lost_at_eps": r.get("weights_lost_fold_at_eps"),
            "reached_full": r.get("homotopy_reached_1"),
            "full_spec_pass": r.get("full_fold_spectrum", {}).get("pass"),
        })
    for f in sorted(glob.glob(os.path.join(d, "remote_*_R*.error.json"))):
        r = load_json(f)
        rows.append({"pair": f"{r['pair'][0]},{r['pair'][1]}", "remote": "+".join(map(str, r["remote"])),
                     "regime": "ERROR " + r["error"][:50]})
    for f in sorted(glob.glob(os.path.join(d, "remote_*_*.json"))):
        if "_R" in os.path.basename(f):
            continue
        r = load_json(f)                                  # pair without fold
        if not r.get("found", True):
            rows.append({"pair": f"{r['pair'][0]},{r['pair'][1]}", "regime": "pair has no fold"})
    return rows


def write_table(rows, path_md, path_csv, cols=None, note=None):
    if not rows:
        return
    cols = cols or list(dict.fromkeys(k for r in rows for k in r))
    with open(path_md, "w") as f:
        f.write(md_table(rows, cols) + "\n" + (f"\n{note}\n" if note else ""))
    with open(path_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def checks(prow, rrow):
    """Pass counts with worst values, stated per test."""
    out = ["# Checks over all pairs\n"]
    fp = [r for r in prow if r.get("status", "").startswith("fold")]
    out.append(f"pairs: {len(prow)} total, {len(fp)} with a fold, "
               f"{sum(r.get('status') == 'no fold' for r in prow)} without, "
               f"{sum(str(r.get('status', '')).startswith('ERROR') for r in prow)} errors\n")

    def line(name, vals, ok):
        vals = [v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
        n_ok = sum(ok(v) for v in vals)
        worst = max(vals, key=lambda v: abs(v)) if vals and isinstance(vals[0], float) else ""
        return f"- {name}: {n_ok}/{len(vals)}" + (f"  (worst |value| {abs(worst):.2e})" if worst != "" else "")

    cs = [r for r in fp if "gamma_a newborn" in r and r["gamma_a newborn"] == r["gamma_a newborn"]
          and r["gamma_a other"] == r["gamma_a other"]]
    n_split = sum((r["gamma_a newborn"] - 0.5) * (r["gamma_a other"] - 0.5) < 0 for r in cs)
    out.append(f"\n## Class posterior at the fold\n- class split (newborn and other maximum dominated by different "
               f"classes): {n_split}/{len(cs)}; the others split one class into sub-clusters "
               f"(see the 'newborn max' / 'other max' columns of pairs.md)")
    out.append("\n## Test 1 -- spectrum at the fold")
    out.append(line("one-dimensional kernel and the rest negative", [r["T1_pass"] for r in fp], bool))
    out.append(line("|mu_1|/|mu_min| < 1e-6", [r["mu1_rel"] for r in fp], lambda v: abs(v) < 1e-6))
    out.append(line("W positive definite (hypothesis of the theorem)", [r["W_pd"] for r in fp], bool))
    out.append("\n## Test 3 -- Fisher / soft-mode geometry")
    out.append(line("|delta_t - 1| < 1e-6", [r["delta-1"] for r in fp], lambda v: abs(v) < 1e-6))
    out.append(line("sin(u, W^-1 d) < 1e-6", [r["sin(u,W^-1d)"] for r in fp], lambda v: abs(v) < 1e-6))
    out.append(line("Kantorovich bound", [r["kantorovich_ok"] for r in fp], bool))
    out.append("\n## Test 2 -- time-shift formula (second magnitude, tau = 1e-3 by default)")
    out.append(line("|rel. error| soft direction < 1e-2", [r["T2_relerr_soft"] for r in fp], lambda v: abs(v) < 1e-2))
    out.append(line("|rel. error| random direction < 1e-2", [r["T2_relerr_random"] for r in fp], lambda v: abs(v) < 1e-2))
    out.append(line("|ratio / (1/cos Delta) - 1| < 1e-2",
                    [r["ratio_meas"] / r["1/cosDelta"] - 1 for r in fp if not math.isnan(r["1/cosDelta"])],
                    lambda v: abs(v) < 1e-2))
    rt = [r for r in rrow if r.get("regime") == "tested"]
    out.append("\n## Test 4 -- remote clusters")
    out.append(f"- (pair, remote) combinations: {len(rrow)}; resolvable shift: {len(rt)}; "
               f"negligible: {sum('negligible' in str(r.get('regime')) for r in rrow)}; "
               f"errors: {sum(str(r.get('regime', '')).startswith('ERROR') for r in rrow)}")
    out.append(line("first-order slope at small eps, |rel. error| < 1e-2", [r["small_eps_relerr"] for r in rt],
                    lambda v: abs(v) < 1e-2))
    out.append(line("error of the linear prediction is O(eps) (order in [0.8, 1.3])",
                    [r["err_order"] for r in rt], lambda v: 0.8 <= v <= 1.3))
    out.append(line("fold followed up to the full law (eps = 1)", [r["reached_full"] for r in rt], bool))
    out.append(line("full-law fold: 1-d kernel, rest negative", [r["full_spec_pass"] for r in rt if r["full_spec_pass"] is not None], bool))
    # the perturbative statement is about REMOTE clusters: gamma_R(x*) small.  A "remote" class
    # that overlaps the pair (gamma_R not small) is outside the regime the formula addresses.
    rr = [r for r in rt if r["gamma_R"] < 1e-2]
    out.append(f"\n### restricted to genuinely remote groups, gamma_R(x*) < 1e-2: {len(rr)} of {len(rt)}")
    out.append(line("first-order slope at small eps, |rel. error| < 1e-2", [r["small_eps_relerr"] for r in rr],
                    lambda v: abs(v) < 1e-2))
    out.append(line("fold followed up to the full law (eps = 1)", [r["reached_full"] for r in rr], bool))
    out.append(line("first-order shift at the full law, |rel. error| < 1e-1", [r["relerr_full"] for r in rr if r["reached_full"]],
                    lambda v: abs(v) < 1e-1))
    return "\n".join(out) + "\n"


def figures(prow, rrow, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6})
    BLUE, INK = "#2a78d6", "#0b0b0b"
    fp = [r for r in prow if r.get("status", "").startswith("fold")]
    if fp:
        fig, ax = plt.subplots(figsize=(4.2, 3.8))
        x = [r["1/cosDelta"] for r in fp]
        y = [r["ratio_meas"] for r in fp]
        ax.scatter(x, y, s=18, color=BLUE, zorder=3)
        lim = [min(x + y + [1.0]) * 0.99, max(x + y) * 1.02]
        ax.plot(lim, lim, color=INK, ls="--", lw=0.8)
        ax.set(xlim=lim, ylim=lim, xlabel=r"$1/\cos\Delta$", ylabel="measured soft/Fisher time-shift ratio",
               title="leverage ratio, all pairs")
        fig.tight_layout(); fig.savefig(os.path.join(out, "fig_leverage_all.png")); plt.close(fig)

    rt = [r for r in rrow if r.get("regime") == "tested" and r.get("reached_full")
          and not math.isnan(r["relerr_full"]) and r["pred_dt/t*"] != 0]
    if rt:
        fig, ax = plt.subplots(figsize=(4.6, 3.8))
        px = np.array([abs(r["pred_dt/t*"]) for r in rt])
        py = np.array([abs(r["relerr_full"]) for r in rt])
        single = np.array(["+" not in r["remote"] for r in rt])
        ax.loglog(px[single], py[single], "o", ms=3.5, color=BLUE, label="single remote class")
        ax.loglog(px[~single], py[~single], "s", ms=4, color="#eb6834", label="all other classes")
        g = np.geomspace(px.min(), px.max(), 10)
        ax.loglog(g, g, color=INK, ls="--", lw=0.8, label="slope 1")
        ax.set(xlabel=r"|predicted $\delta t^*$| / $t^*$",
               ylabel="|rel. error of first-order shift| at full law",
               title="perturbative regime, all (pair, remote)")
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout(); fig.savefig(os.path.join(out, "fig_remote_validity.png")); plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pairs", required=True, help="folder with pair_<a>_<b>.json (run_pair_tests --out)")
    p.add_argument("--remote", default=None, help="folder with remote_<a>_<b>_R*.json (run_remote_tests --out)")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    prow = pair_rows(args.pairs)
    rrow = remote_rows(args.remote) if args.remote else []
    write_table(prow, os.path.join(args.out, "pairs.md"), os.path.join(args.out, "pairs.csv"), note=POSTERIOR_NOTE)
    write_table(rrow, os.path.join(args.out, "remote.md"), os.path.join(args.out, "remote.csv"))
    txt = checks(prow, rrow)
    with open(os.path.join(args.out, "checks.md"), "w") as f:
        f.write(txt)
    figures(prow, rrow, args.out)
    print(txt)
    print(f"tables and figures in {args.out}/")


if __name__ == "__main__":
    main()
