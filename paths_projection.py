"""
paths_projection.py -- reverse-time paths of a pair projected on the critical Hessian direction,
with the final images of a subset of paths and their coordinates.

    python paths_projection.py --backend empirical --data data/fmnist_pca30.pt --pair 6,9 \
                               --fold-json results/pairs_empirical/pair_6_9.json

What it does
------------
1. Fold (x*, t*, u) of the pair score (from --fold-json, polished by Newton, or located with
   --locate).  u = critical Hessian direction (null vector of H_{t*}(x*)).
2. Projection plane through x*:
      x axis   a = <x - x*, u>                       (modal amplitude, as in bifurcation_diagram)
      y axis   b = <x - x*, e2>,  e2 perpendicular to u:
               --ydir fisher (default): Fisher direction d_hat with its u-component removed
               --ydir eig2:             eigenvector of the 2nd largest eigenvalue of sym(H_{t*}(x*))
3. --n-paths reverse-SDE (or ODE) paths from pure noise N(0, I) at t_start = max(4, 20 t*) down
   to t_end = min(t*/50, 1e-3) (same integrator and time grid as generate_paths.py).
4. --n-images of them are selected (--select random: a seeded random subset; spread: evenly
   spaced in the final x coordinate, to see the variation along u) and numbered 1..n.

Outputs (--out), tag = <a>_<b>
   proj_paths_<tag>.png    all paths in the (a, b) plane, coloured by the class they end in
                           (thin), the selected ones thicker and numbered at their end point;
                           a grey dot on every path where it crosses t*; x* in black;
                           with --show-data the training images of the pair projected (light grey)
   proj_images_<tag>.png   final images of the selected paths, labelled "#k (a, b)" and coloured by
                           their final class (needs the PCA basis of prepare_data.py)
   proj_coords_<tag>.csv   for the selected paths: index, path id, final class, gamma_a at the end,
                           final (a, b), (a, b) at t*, distance of the end point to the nearest
                           training image of the pair (empirical score: ~ sigma_{t_end} sqrt(d) means
                           the path ended on that training image), and its index in the data file
   proj_<tag>.npz          all trajectories projected (a, b), times, final classes, selection
   proj_<tag>.json         summary
"""
from __future__ import annotations

import argparse
import csv
import math
import os

import numpy as np
import torch

from analysis import geometry_empirical, geometry_learned
from common import DTYPE, get_device, load_json, save_json, set_seed, sigma2, sym, tt, unit
from folds import fold_quantities, jac_x, solve_fold
from generate_paths import C_A, C_B, INK, MUTED, _plt, integrate, posterior_a, time_grid, to_pixels
from run_pair_tests import add_fold_args, find_fold, load_backend, pair_fields


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", choices=["empirical", "learned"], default="empirical")
    p.add_argument("--data", default="data/fmnist_pca30.pt")
    p.add_argument("--ckpt", default=None)
    p.add_argument("--pair", default="6,9")
    p.add_argument("--fold-json", default=None, help="pair_<a>_<b>.json from run_pair_tests (skips locating)")
    p.add_argument("--n-paths", type=int, default=100)
    p.add_argument("--n-images", type=int, default=20)
    p.add_argument("--select", choices=["random", "spread"], default="random",
                   help="which paths get their final image: random subset, or evenly spaced in the final a")
    p.add_argument("--ydir", choices=["fisher", "eig2"], default="fisher",
                   help="y axis: Fisher direction orthogonalised against u, or 2nd Hessian eigenvector")
    p.add_argument("--sampler", choices=["sde", "ode"], default="sde")
    p.add_argument("--t-start", type=float, default=None, help="default: max(4, 20 t*)")
    p.add_argument("--t-end", type=float, default=None, help="default: min(t*/50, 1e-3)")
    p.add_argument("--n-steps", type=int, default=800)
    p.add_argument("--n-refine", type=int, default=400)
    p.add_argument("--show-data", action="store_true", help="also plot the pair's training images (projected)")
    p.add_argument("--image-cols", type=int, default=10)
    p.add_argument("--out", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--n-per-class", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    add_fold_args(p)
    args = p.parse_args(argv)

    set_seed(args.seed)
    device = get_device(args.device)
    out = args.out or f"results/projection_{args.backend}"
    os.makedirs(out, exist_ok=True)
    data, Z, y, names_all, model, counts = load_backend(args, device)
    a, b = (int(z) for z in args.pair.split(","))
    names = [names_all[a], names_all[b]]
    F = pair_fields(args, a, b, Z, y, model, counts, len(names_all), device)
    field = F["pair"]

    # ---------------------------------------------------------------- fold and projection plane
    if args.fold_json:
        js = load_json(args.fold_json)
        x0 = torch.tensor(js["fold"]["x"], dtype=DTYPE, device=device)
        t0 = torch.tensor(js["fold"]["t"], dtype=DTYPE, device=device)
        _, ev = torch.linalg.eigh(sym(jac_x(field, x0, t0)))
        fold = solve_fold(field, x0, t0, ev[:, -1], tol=args.newton_tol)
    else:
        fold, info = find_fold(args, field, F, Z, y, a, b)
        if fold is None:
            print(f"no speciation detected for {names}: {info.get('reason')}")
            raise SystemExit(3)
    t_star = float(fold.t)
    q0 = fold_quantities(field, fold)
    geom = (geometry_empirical(F["mix"], a, b, fold.x, fold.t, q0["r"]) if args.backend == "empirical"
            else geometry_learned(F["a"], F["b"], field, fold.x, fold.t, q0["r"]))
    d_hat = geom["d_hat"]
    q = fold_quantities(field, fold, orient=d_hat)
    u, x_star = q["r"], fold.x                          # critical Hessian direction, oriented <u, d_hat> > 0
    if args.ydir == "fisher":
        e2 = unit(d_hat - (d_hat @ u) * u)
        ylab = r"$b=\langle x-x^*,\hat d_\perp\rangle$  (Fisher direction $\perp u$)"
    else:
        evals, evecs = torch.linalg.eigh(q["Js"])
        e2 = evecs[:, -2]
        e2 = unit(e2 - (e2 @ u) * u)                    # exactly perpendicular (u is the top eigvec if J sym)
        ylab = r"$b=\langle x-x^*,e_2\rangle$  (2nd Hessian eigenvector)"
    print(f"{names[0]} / {names[1]}: t* = {t_star:.5g}, Delta = {geom['Delta_deg']:.2f} deg, "
          f"Newton {'ok' if fold.converged else 'NOT converged'}, y axis = {args.ydir}")

    # ---------------------------------------------------------------- paths
    t_start = args.t_start or max(4.0, 20 * t_star)
    t_end = args.t_end or min(t_star / 50, 1e-3)
    ts = time_grid(t_start, t_end, t_star, args.n_steps, args.n_refine)
    gen = torch.Generator().manual_seed(args.seed)
    x_init = torch.randn(args.n_paths, Z.shape[1], generator=gen, dtype=DTYPE).to(device)   # pure noise
    X, T = integrate(field, x_init, ts, args.sampler, gen)           # (n_times, N, d)
    G = posterior_a(F, args.backend, a, b, X, T).cpu().numpy()       # gamma_a along the paths
    end_a = G[-1] > 0.5
    A_ = ((X - x_star) @ u).cpu().numpy()                             # (n_times, N)
    B_ = ((X - x_star) @ e2).cpu().numpy()
    k_star = int(np.argmin(np.abs(T - t_star)))                       # t* is on the grid
    print(f"{args.n_paths} {args.sampler.upper()} paths from N(0, I), t = {T[0]:.3g} -> {T[-1]:.3g}; "
          f"{int(end_a.sum())} end in {names[0]}, {int((~end_a).sum())} in {names[1]}")

    # ---------------------------------------------------------------- selection
    n_img = min(args.n_images, args.n_paths)
    if args.select == "random":
        sel = np.sort(np.random.default_rng(args.seed).choice(args.n_paths, n_img, replace=False))
    else:
        order = np.argsort(A_[-1])
        sel = order[np.unique(np.linspace(0, args.n_paths - 1, n_img).round().astype(int))]
        sel = sel[np.argsort(A_[-1][sel])]

    # nearest training image of the pair to each selected end point (memorisation check)
    idx_pair = torch.cat([(y.cpu() == c).nonzero(as_tuple=True)[0] for c in (a, b)])
    Zp = Z[idx_pair.to(Z.device)].to(DTYPE)
    ends = X[-1][torch.as_tensor(sel, device=X.device)]
    dist = torch.cdist(ends, Zp)
    nn_d, nn_i = dist.min(1)
    nn_data_idx = idx_pair[nn_i.cpu()].numpy()
    sig_end = math.sqrt(float(sigma2(tt(T[-1], Z))))
    print(f"end points vs nearest training image of the pair: median distance {float(nn_d.median()):.3g} "
          f"(residual noise sigma_t_end * sqrt(d) = {sig_end * math.sqrt(Z.shape[1]):.3g})")

    # ---------------------------------------------------------------- coordinates table
    tag = f"{a}_{b}"
    rows = []
    for k, i in enumerate(sel):
        rows.append({"image": k + 1, "path": int(i), "final_class": names[0] if end_a[i] else names[1],
                     "gamma_a_end": float(G[-1, i]), "a_end": float(A_[-1, i]), "b_end": float(B_[-1, i]),
                     "a_at_tstar": float(A_[k_star, i]), "b_at_tstar": float(B_[k_star, i]),
                     "dist_nearest_train": float(nn_d[k]), "nearest_train_index": int(nn_data_idx[k])})
    with open(os.path.join(out, f"proj_coords_{tag}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("\n  #   path  final class      a_end      b_end   a(t*)    b(t*)   d(nearest train)")
    for r in rows:
        print(f"  {r['image']:<3d} {r['path']:<5d} {r['final_class'][:12]:<12s} {r['a_end']:+9.3f} {r['b_end']:+9.3f} "
              f"{r['a_at_tstar']:+8.3f} {r['b_at_tstar']:+8.3f}   {r['dist_nearest_train']:.3g}")

    # ---------------------------------------------------------------- plane figure
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    if args.show_data:
        P = ((Zp - x_star) @ torch.stack([u, e2], 1)).cpu().numpy()
        ax.scatter(P[:, 0], P[:, 1], s=2, color="#d6d5d0", zorder=1, label="training images of the pair")
    selset = set(int(i) for i in sel)
    for i in range(args.n_paths):
        c = C_A if end_a[i] else C_B
        if i in selset:
            continue
        ax.plot(A_[:, i], B_[:, i], color=c, lw=0.5, alpha=0.35, zorder=2)
    for k, i in enumerate(sel):
        c = C_A if end_a[i] else C_B
        ax.plot(A_[:, i], B_[:, i], color=c, lw=1.1, alpha=0.9, zorder=3)
        ax.scatter([A_[-1, i]], [B_[-1, i]], s=36, color=c, edgecolor="white", linewidth=0.8, zorder=5)
        ax.annotate(str(k + 1), (A_[-1, i], B_[-1, i]), xytext=(4, 3), textcoords="offset points",
                    fontsize=7, color=INK, zorder=6)
    ax.scatter(A_[k_star], B_[k_star], s=6, color=MUTED, zorder=4, label=r"position at $t^*$")
    ax.scatter([0], [0], s=46, color=INK, edgecolor="white", linewidth=1.2, zorder=7)
    ax.annotate(r"$x^*$", (0, 0), xytext=(6, -10), textcoords="offset points", fontsize=9)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=C_A, label=f"ends in {names[0]}"), Line2D([], [], color=C_B, label=f"ends in {names[1]}"),
               Line2D([], [], marker="o", ls="", color=MUTED, ms=3, label=r"position at $t^*$")]
    if args.show_data:
        handles.append(Line2D([], [], marker="o", ls="", color="#d6d5d0", ms=3, label="training images"))
    ax.legend(handles=handles, fontsize=7, frameon=False, loc="best")
    ax.set_xlabel(r"$a=\langle x-x^*,u\rangle$  (critical Hessian direction)")
    ax.set_ylabel(ylab)
    ax.set_title(f"{names[0]} / {names[1]}: {args.n_paths} {args.sampler.upper()} paths from noise, "
                 f"{n_img} numbered (t* = {t_star:.3g})", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"proj_paths_{tag}.png"))
    plt.close(fig)

    # ---------------------------------------------------------------- final images
    if "V" in data and "mu" in data and data["V"].shape[0] == 784:
        V, mu = data["V"].numpy(), data["mu"].numpy()
        scale = float(data.get("scale", 1.0))
        imgs = to_pixels((ends.cpu().numpy() / scale) @ V.T, mu, data.get("pixel_range", "pm1"))
        ncol = min(args.image_cols, n_img)
        nrow = int(math.ceil(n_img / ncol))
        fig, axs = plt.subplots(nrow, ncol, figsize=(1.05 * ncol, 1.3 * nrow + 0.4))
        axs = np.atleast_1d(axs).reshape(nrow, ncol)
        for k in range(nrow * ncol):
            axx = axs[k // ncol, k % ncol]
            axx.set_xticks([]); axx.set_yticks([]); axx.grid(False)
            if k >= n_img:
                axx.axis("off")
                continue
            i = sel[k]
            axx.imshow(imgs[k], cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
            for sp in axx.spines.values():
                sp.set_visible(True); sp.set_color(C_A if end_a[i] else C_B); sp.set_linewidth(1.4)
            axx.set_title(f"#{k + 1}  ({A_[-1, i]:.2f}, {B_[-1, i]:.2f})", fontsize=6)
        fig.suptitle(f"{names[0]} / {names[1]}: final images, #k (a, b) as in proj_paths_{tag}.png; "
                     f"frame colour = final class", fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"proj_images_{tag}.png"))
        plt.close(fig)
    else:
        print("(no PCA basis in the data file: image grid skipped)")

    np.savez_compressed(os.path.join(out, f"proj_{tag}.npz"), a=A_, b=B_, T=T, gamma_a=G, end_in_a=end_a,
                        selected=sel, u=u.cpu().numpy(), e2=e2.cpu().numpy(), x_star=x_star.cpu().numpy(),
                        t_star=t_star)
    save_json({"pair": [a, b], "names": names, "backend": args.backend, "t_star": t_star,
               "Delta_deg": geom["Delta_deg"], "ydir": args.ydir, "sampler": args.sampler,
               "n_paths": args.n_paths, "n_images": int(n_img), "select": args.select,
               "frac_end_in_a": float(end_a.mean()), "selected": rows},
              os.path.join(out, f"proj_{tag}.json"))
    print(f"\nfigures, table and data in {out}/ (proj_*_{tag}.*)")


if __name__ == "__main__":
    main()
