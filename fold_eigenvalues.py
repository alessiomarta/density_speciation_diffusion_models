"""
fold_eigenvalues.py -- the first (largest) k eigenvalues of the score Jacobian at the fold, for a list
of pairs, empirical score (squares) and learned score (dots), NOT normalised.

    # from the results of run_pair_tests.py (run_paper.sh, stage pairs), nothing recomputed
    python fold_eigenvalues.py --pairs "5,7;7,0;0,6;1,0;2,0;4,8;6,8;2,1;2,7;6,9;1,7" \
        --empirical-dir results/pairs_empirical --learned-dir results/pairs_learned

    # pairs without a result file: the fold is located and the eigenvalues computed here
    python fold_eigenvalues.py --pairs ... --compute --data data/fmnist_pca30.pt [--ckpt ckpt/score_pca30.pt]

Eigenvalues
   empirical:  eigenvalues of H_{t*}(x*) = sym(J) (J is a true Hessian); lambda_1 = 0 at the fold
   learned:    --learned-spectrum J (default): real parts of eig(J_{t*}(x*)) (J is not symmetric;
               J r = 0 is imposed by Newton, so lambda_1 = 0);  sym: eigenvalues of sym(J)
   Read from test1_spectrum of pair_<a>_<b>.json ('eig_sym_top5' / 'eigJ_top5_real'; older files
   with only the normalised values are rescaled by 'eig_scale' = |lambda_min|).  These files keep 5
   eigenvalues: --k > 5 needs --compute --recompute.

Outputs (--out)
   fold_eigs_pairs.png   one column per pair, its k eigenvalues (squares empirical, dots learned)
   fold_eigs_index.png   eigenvalue index 1..k on the x axis, one line per pair
                         (left panel empirical, right panel learned, if present)
   fold_eigs.md / .tex   table: t*, lambda_1..lambda_k per pair and backend (LaTeX: booktabs)
   fold_eigs.json        all values;  eig_<backend>_<a>_<b>.json for the folds computed here
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

C_EMP, C_LEA, INK, MUTED = "#2a78d6", "#eb6834", "#0b0b0b", "#8a8984"


def _floats(o):
    if isinstance(o, dict):
        return {k: _floats(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_floats(v) for v in o]
    if isinstance(o, str) and o.lower() in ("nan", "inf", "-inf"):
        return float(o)
    return o


def from_pair_json(path, backend, spectrum, k):
    """(t*, eigenvalues, names) from a run_pair_tests.py result, or None."""
    if not os.path.exists(path):
        return None
    r = _floats(json.load(open(path)))
    s = r.get("test1_spectrum")
    if not s or not (r.get("fold") or {}).get("converged"):
        return None
    scale = abs(float(s.get("eig_scale", s.get("lambda_min", float("nan")))))
    if backend == "empirical" or spectrum == "sym":
        ev = s.get("eig_sym_top5")
        ev = ev if ev is not None else list(np.array(s["eig_sym_top5_rel"]) * scale)
    else:
        ev = s.get("eigJ_top5_real")
        ev = ev if ev is not None else list(np.array(s["eigJ_top3_real_rel"]) * scale)
    if len(ev) < k:
        return None
    method = (r.get("locate") or {}).get("method", "means")
    if method != "scan":
        print(f"  warning: {path} was located with '{method}', not 'scan': it may not be the FIRST fold "
              "(e.g. Sandal / Sneaker: t* = 0.40 with 'means', 1.199 with 'scan')")
    return {"t_star": float(r["fold"]["t"]), "eig": [float(e) for e in ev[:k]], "names": r["names"],
            "source": path}


class Computer:
    """Locate the fold and compute the eigenvalues (only with --compute)."""

    def __init__(self, args):
        import torch
        from common import get_device, set_seed
        set_seed(args.seed)
        self.torch, self.args = torch, args
        self.device = get_device(args.device)
        self.cache = {}

    def backend(self, b):
        if b not in self.cache:
            from run_pair_tests import load_backend
            a = argparse.Namespace(**vars(self.args))
            a.backend = b
            if b == "learned" and not a.ckpt:
                raise RuntimeError("--compute for the learned score needs --ckpt")
            self.cache[b] = (a,) + tuple(load_backend(a, self.device))
        return self.cache[b]

    def __call__(self, b, i, j, k, spectrum):
        torch = self.torch
        from common import sym
        from folds import jac_x
        from run_pair_tests import find_fold, pair_fields
        a, data, Z, y, names_all, model, counts = self.backend(b)
        F = pair_fields(a, i, j, Z, y, model, counts, len(names_all), self.device)
        fold, info = find_fold(a, F["pair"], F, Z, y, i, j)
        if fold is None or not fold.converged:
            return None
        J = jac_x(F["pair"], fold.x, fold.t)
        if b == "empirical" or spectrum == "sym":
            ev = torch.linalg.eigvalsh(sym(J)).flip(0)
        else:
            ev = torch.sort(torch.linalg.eigvals(J).real, descending=True).values
        return {"t_star": float(fold.t), "eig": [float(e) for e in ev[:k]],
                "names": [names_all[i], names_all[j]], "source": "computed",
                "x_fold": fold.x.tolist()}


def short(n):
    return n.split("/")[0]                                  # "T-shirt/top" -> "T-shirt"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pairs", default="5,7;7,0;0,6;1,0;2,0;4,8;6,8;2,1;2,7;6,9;1,7")
    p.add_argument("--empirical-dir", default="results/pairs_empirical")
    p.add_argument("--learned-dir", default="results/pairs_learned")
    p.add_argument("--backends", default="empirical,learned", help="which backends to plot (if available)")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--learned-spectrum", choices=["J", "sym"], default="J")
    p.add_argument("--compute", action="store_true", help="locate the fold for pairs without a result file")
    p.add_argument("--recompute", action="store_true", help="with --compute: ignore the result files")
    p.add_argument("--data", default="data/fmnist_pca30.pt")
    p.add_argument("--ckpt", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--n-per-class", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--yscale", choices=["linear", "symlog"], default="linear")
    p.add_argument("--bold", action="store_true")
    p.add_argument("--marker-scale", type=float, default=1.6)
    p.add_argument("--out", default="results/fold_eigenvalues")
    try:
        from run_pair_tests import add_fold_args
        add_fold_args(p)
    except Exception:                                        # plotting only: torch modules not needed
        pass
    args = p.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    pairs = [tuple(int(z) for z in s.split(",")) for s in args.pairs.split(";") if s.strip()]
    backends = [b for b in args.backends.split(",") if b]
    comp = Computer(args) if args.compute else None

    R = {b: {} for b in backends}
    for b in backends:
        d = args.empirical_dir if b == "empirical" else args.learned_dir
        for (i, j) in pairs:
            cache = os.path.join(args.out, f"eig_{b}_{i}_{j}.json")
            res = None
            if not args.recompute:
                res = from_pair_json(os.path.join(d, f"pair_{i}_{j}.json"), b, args.learned_spectrum, args.k)
                if res is None and os.path.exists(cache):
                    c = json.load(open(cache))
                    res = c if len(c["eig"]) >= args.k else None
            if res is None and comp is not None:
                try:
                    res = comp(b, i, j, args.k, args.learned_spectrum)
                except Exception as ex:
                    print(f"{b} {i},{j}: {ex!r}")
                    res = None
                if res is not None:
                    json.dump(res, open(cache, "w"))
            if res is None:
                print(f"{b} {i},{j}: no result (run_pair_tests.py, or --compute)")
                continue
            R[b][(i, j)] = res
            print(f"{b:9s} {short(res['names'][0])} / {short(res['names'][1])}: t* = {res['t_star']:.4g}, "
                  "eigenvalues " + ", ".join(f"{e:+.3g}" for e in res["eig"]))
    backends = [b for b in backends if R[b]]
    if not backends:
        raise SystemExit("nothing to plot")
    names = {}
    for b in backends:
        for key, r in R[b].items():
            names.setdefault(key, f"{short(r['names'][0])} / {short(r['names'][1])}")
    order = [key for key in pairs if key in names]

    import logging
    import matplotlib
    matplotlib.use("Agg")
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)   # no bold variant: silent fallback
    if args.bold:
        matplotlib.rcParams.update({"font.weight": "bold", "axes.labelweight": "bold",
                                    "axes.titleweight": "bold", "mathtext.default": "bf"})
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    MS = args.marker_scale
    style = {"empirical": dict(marker="s", color=C_EMP, lab=r"empirical: eigenvalues of $H_{t^*}(x^*)$"),
             "learned": dict(marker="o", color=C_LEA,
                             lab=(r"learned: Re eig $J_{t^*}(x^*)$" if args.learned_spectrum == "J"
                                  else r"learned: eigenvalues of sym $J_{t^*}(x^*)$"))}
    off = {b: (0.0 if len(backends) == 1 else (-0.15 if b == "empirical" else 0.15)) for b in backends}

    # ---------------------------------------------------------------- 1. one column per pair
    fig, ax = plt.subplots(figsize=(max(5.0, 0.62 * len(order) + 1.6), 3.8))
    for b in backends:
        st = style[b]
        for c, key in enumerate(order):
            if key in R[b]:
                ev = np.array(R[b][key]["eig"])
                ax.scatter(np.full(len(ev), c + off[b]), ev, s=26 * MS ** 2, marker=st["marker"], color=st["color"],
                           edgecolor="white", linewidth=0.7, zorder=3)
    ax.axhline(0, color=INK, lw=0.7)
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([names[k] for k in order], rotation=45, ha="right", fontsize=8)
    if args.yscale == "symlog":
        ax.set_yscale("symlog", linthresh=1e-2)
    ax.set_ylabel(f"first {args.k} eigenvalues at the fold")
    ax.legend(handles=[Line2D([], [], ls="", marker=style[b]["marker"], color=style[b]["color"], ms=6 * MS,
                              label=style[b]["lab"]) for b in backends],
              fontsize=8, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "fold_eigs_pairs.png"), dpi=150)
    fig.savefig(os.path.join(args.out, "fold_eigs_pairs.pdf"))
    plt.close(fig)

    # ---------------------------------------------------------------- 2. eigenvalue index on x
    cmap = plt.get_cmap("tab20")
    fig, axs = plt.subplots(1, len(backends), figsize=(5.2 * len(backends) + 1.8, 4.0), sharey=True, squeeze=False)
    for ax, b in zip(axs[0], backends):
        st = style[b]
        for c, key in enumerate(order):
            if key in R[b]:
                ev = R[b][key]["eig"]
                ax.plot(range(1, len(ev) + 1), ev, marker=st["marker"], ms=5 * MS, lw=1, color=cmap(c % 20),
                        mec="white", label=names[key])
        ax.axhline(0, color=INK, lw=0.7)
        ax.set_xticks(range(1, args.k + 1))
        ax.set_xticklabels([f"$\\lambda_{n}$" for n in range(1, args.k + 1)])
        ax.set_title(st["lab"], fontsize=9)
        if args.yscale == "symlog":
            ax.set_yscale("symlog", linthresh=1e-2)
    axs[0][0].set_ylabel("eigenvalue at the fold")
    axs[0][-1].legend(fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "fold_eigs_index.png"), dpi=150)
    fig.savefig(os.path.join(args.out, "fold_eigs_index.pdf"))
    plt.close(fig)

    # ---------------------------------------------------------------- tables
    md = [f"# First {args.k} eigenvalues at the fold (not normalised)", ""]
    hdr = "| pair | backend | t* | " + " | ".join(f"lambda_{n}" for n in range(1, args.k + 1)) + " |"
    md += [hdr, "|" + "---|" * (3 + args.k)]
    for key in order:
        for b in backends:
            if key in R[b]:
                r = R[b][key]
                md.append(f"| {names[key]} | {b} | {r['t_star']:.4f} | " +
                          " | ".join(f"{e:.4g}" for e in r["eig"]) + " |")
    open(os.path.join(args.out, "fold_eigs.md"), "w").write("\n".join(md) + "\n")

    def tex_num(e):
        return "$0$" if abs(e) < 5e-13 else f"${e:.3f}$"
    two = len(backends) > 1
    cols = "l" + ("l" if two else "") + "c" + "r" * args.k
    tex = ["% requires \\usepackage{booktabs}", "\\begin{table}[t]", "  \\centering", "  \\small",
           f"  \\begin{{tabular}}{{{cols}}}", "    \\toprule",
           "    Pair" + (" & score" if two else "") + " & $t^*$ & " +
           " & ".join(f"$\\lambda_{n}$" for n in range(1, args.k + 1)) + " \\\\", "    \\midrule"]
    for key in order:
        for b in backends:
            if key in R[b]:
                r = R[b][key]
                tex.append(f"    {names[key]}" + (f" & {b}" if two else "") + f" & {r['t_star']:.3f} & " +
                           " & ".join(tex_num(e) for e in r["eig"]) + " \\\\")
        if two and key != order[-1]:
            tex.append("    \\addlinespace")
    spec = ("the eigenvalues of $H_{t^*}(x^*)$ for the empirical score" +
            ("" if not two else (", the real parts of the eigenvalues of $J_{t^*}(x^*)$ for the learned score"
                                 if args.learned_spectrum == "J" else
                                 ", the eigenvalues of $\\mathrm{sym}\\,J_{t^*}(x^*)$ for the learned score")))
    tex += ["    \\bottomrule", "  \\end{tabular}",
            f"  \\caption{{The {args.k} largest eigenvalues at the fold $(x^*,t^*)$ (not normalised): {spec}. "
            "$\\lambda_1$ vanishes to machine precision (the fold is solved by Newton on the extended system) "
            "and the others are negative.}", "  \\label{tab:fold_eigs}", "\\end{table}"]
    open(os.path.join(args.out, "fold_eigs.tex"), "w").write("\n".join(tex) + "\n")
    json.dump({b: {f"{i},{j}": R[b][(i, j)] for (i, j) in R[b]} for b in backends},
              open(os.path.join(args.out, "fold_eigs.json"), "w"), indent=1)
    print(f"\nfigures and tables in {args.out}/ (fold_eigs_pairs.png, fold_eigs_index.png, fold_eigs.md/.tex)")


if __name__ == "__main__":
    main()
