"""
train_score.py -- train the set-conditioned denoiser by denoising score matching (GPU).

    python train_score.py --data data/fmnist_pca30.pt --out ckpt/score_pca30.pt

Each training example:
  1. draw a class set G:  singleton (p_single), pair (p_pair), random subset of size
     3..K-1 (p_subset), or all classes (remaining probability);
  2. class weights pi_{c|G} proportional to class counts (zeros outside G) -> network input;
  3. draw c ~ pi_{.|G}, then an image x_0 of class c;
  4. t log-uniform in [t_min, t_max];  x_t = alpha_t x_0 + sigma_t n;
  5. EDM loss  |(D(x_t,t,G) - x_0) / c_out(t)|^2.
The minimiser is D = E[X_0 | X_t, G], i.e. the score of p_t(.|G) for every set G at once.

The EMA weights are saved.  At the end the learned score is compared with the exact
empirical score (the population target of DSM on the training set) at several t.
"""
from __future__ import annotations

import argparse
import copy
import math
import os
import time

import torch

from common import alpha, get_device, set_seed, sigma2
from empirical import EmpiricalMixture
from model import SetConditionedDenoiser


def sample_set_weights(B, counts, probs, device):
    """Random class-set weights (B, K), rows summing to one."""
    K = counts.numel()
    p1, p2, p3 = probs
    u = torch.rand(B, device=device)
    typ = torch.full((B,), 3, device=device)
    typ[u < p1 + p2 + p3] = 2
    typ[u < p1 + p2] = 1
    typ[u < p1] = 0
    eye = torch.eye(K, device=device)
    c1 = torch.randint(0, K, (B,), device=device)
    c2 = (c1 + torch.randint(1, K, (B,), device=device)) % K
    Ws = eye[c1]
    Wp = eye[c1] + eye[c2]
    if K >= 4:
        k = torch.randint(3, K, (B,), device=device)                    # subset size 3..K-1
        ranks = torch.rand(B, K, device=device).argsort(-1).argsort(-1)
        Wsub = (ranks < k[:, None]).float()
    else:
        Wsub = torch.ones(B, K, device=device)
    Wall = torch.ones(B, K, device=device)
    sel = [(typ == j).float()[:, None] for j in range(4)]
    W = sel[0] * Ws + sel[1] * Wp + sel[2] * Wsub + sel[3] * Wall
    W = W * counts[None, :].float()
    return W / W.sum(-1, keepdim=True)


@torch.no_grad()
def score_error_report(model, Z, y, K, device, ts=(0.02, 0.05, 0.1, 0.2, 0.5, 1.0), n_eval=512,
                       sets=None, seed=0):
    """Relative L2 error E|s_theta - s_emp|^2 / E|s_emp|^2 on x_t ~ p_t(.|G)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    model64 = copy.deepcopy(model).double().eval()
    counts = torch.bincount(y.cpu(), minlength=K)
    sets = sets or [list(range(K))]
    lines = []
    for G in sets:
        mix = EmpiricalMixture(Z, y, G, device=device)
        w = torch.zeros(K, dtype=torch.float64, device=device)
        w[G] = counts[G].double().to(device)
        w = w / w.sum()
        idxG = torch.cat([(y.cpu() == c).nonzero(as_tuple=True)[0] for c in G])
        for t in ts:
            tt_ = torch.tensor(t, dtype=torch.float64, device=device)
            idx = idxG[torch.randint(0, idxG.numel(), (n_eval,), generator=gen)]
            x0 = Z[idx.to(Z.device)].to(device, torch.float64)
            xt = alpha(tt_) * x0 + torch.sqrt(sigma2(tt_)) * torch.randn(x0.shape, generator=gen, dtype=torch.float64).to(device)
            s_emp = torch.cat([mix.score(xt[i:i + 128], tt_, G) for i in range(0, n_eval, 128)])
            s_net = model64.score(xt, tt_, w)
            err = float(((s_net - s_emp) ** 2).sum() / (s_emp ** 2).sum())
            lines.append({"set": G, "t": t, "rel_err": err})
            print(f"   set={G}  t={t:<5}  rel. score error {err:.3e}")
    return lines


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/fmnist_pca30.pt")
    p.add_argument("--out", default="ckpt/score_pca30.pt")
    p.add_argument("--device", default=None)
    p.add_argument("--steps", type=int, default=150_000)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=2000)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--emb-dim", type=int, default=256)
    p.add_argument("--t-min", type=float, default=1e-3)
    p.add_argument("--t-max", type=float, default=6.0)
    p.add_argument("--ema", type=float, default=0.9995)
    p.add_argument("--p-single", type=float, default=0.35)
    p.add_argument("--p-pair", type=float, default=0.30)
    p.add_argument("--p-subset", type=float, default=0.20)
    p.add_argument("--log-every", type=int, default=1000)
    p.add_argument("--save-every", type=int, default=25_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-eval", action="store_true")
    p.add_argument("--eval-pairs", default="5,7;0,6", help="pairs whose score error is reported at the end")
    args = p.parse_args(argv)

    set_seed(args.seed)
    device = get_device(args.device)
    data = torch.load(args.data, weights_only=False)
    Z, y = data["Z_train"], data["y_train"].long()
    K = len(data["class_names"])
    d = Z.shape[1]

    # sort by class -> class c occupies rows offsets[c] : offsets[c] + counts[c]
    order = torch.argsort(y, stable=True)
    Zs = Z[order].float().to(device)
    ys = y[order].to(device)
    counts = torch.bincount(ys, minlength=K)
    offsets = torch.cumsum(counts, 0) - counts
    sigma_data = float(Zs.pow(2).mean().sqrt())
    print(f"device={device}  N={Zs.shape[0]}  d={d}  K={K}  sigma_data={sigma_data:.3f}")

    model = SetConditionedDenoiser(d, K, width=args.width, depth=args.depth, emb_dim=args.emb_dim,
                                   sigma_data=sigma_data).to(device)
    ema = copy.deepcopy(model).eval()
    ema.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        prog = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * prog)))

    probs = (args.p_single, args.p_pair, args.p_subset)
    log_tmin, log_tmax = math.log(args.t_min), math.log(args.t_max)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    def save(path):
        torch.save({"state_dict": ema.state_dict(), "model_cfg": model.cfg, "K": K,
                    "class_counts": counts.cpu().tolist(), "data": args.data,
                    "train_args": vars(args)}, path)

    t0, run = time.time(), 0.0
    for step in range(args.steps):
        for gp in opt.param_groups:
            gp["lr"] = lr_at(step)
        W = sample_set_weights(args.batch, counts, probs, device)
        c = torch.multinomial(W, 1).squeeze(-1)
        idx = offsets[c] + (torch.rand(args.batch, device=device) * counts[c]).long()
        x0 = Zs[idx]
        t = torch.exp(log_tmin + (log_tmax - log_tmin) * torch.rand(args.batch, device=device))
        a, s = alpha(t)[:, None], torch.sqrt(sigma2(t))[:, None]
        xt = a * x0 + s * torch.randn_like(x0)
        _, c_out, *_ = model.precond(t)
        D = model.denoise(xt, t, W)
        loss = (((D - x0) / c_out[:, None]) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - args.ema)
        run = 0.98 * run + 0.02 * float(loss) if step else float(loss)
        if (step + 1) % args.log_every == 0:
            print(f"step {step + 1:>7d}  loss {run:.4f}  lr {lr_at(step):.2e}  {time.time() - t0:.0f}s", flush=True)
        if (step + 1) % args.save_every == 0:
            save(args.out)
    save(args.out)
    print(f"saved {args.out}")

    if not args.no_eval:
        from common import parse_pairs
        sets = [list(range(K))] + [list(pq) for pq in parse_pairs(args.eval_pairs) if max(pq) < K]
        print("score error vs exact empirical score (EMA weights, float64):")
        rep = score_error_report(ema, data["Z_train"], y, K, device, sets=sets)
        ck = torch.load(args.out, weights_only=False)
        ck["score_error_report"] = rep
        torch.save(ck, args.out)


if __name__ == "__main__":
    main()
