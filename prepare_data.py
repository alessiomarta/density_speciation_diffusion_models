"""
prepare_data.py -- download Fashion-MNIST and project it on its top-d principal components.

    python prepare_data.py --dim 30 --out data/fmnist_pca30.pt

Pixels are mapped to [-1, 1] (default, standard for diffusion models) or kept in [0, 1],
centred with the training mean and rotated onto the top-d PCs of the training covariance.
No whitening: within-class anisotropy is exactly what produces the Fisher / soft-mode
misalignment, so the PCA coordinates keep their natural scale.  `--scale` multiplies all
coordinates (changes speciation times: X_t = alpha_t X_0 + sigma_t Z is not scale-free).

Output (torch.save dict): Z_train (N,d) float64, y_train, Z_test, y_test, V (784,d), mu,
eigenvalues, explained variance, class names, settings.
"""
from __future__ import annotations

import argparse
import os

import torch

from common import FMNIST_CLASSES


def read_idx_pair(raw_dir, split):
    """Read the original IDX files (gzip or not) of one split: images (N, 28, 28) uint8, labels (N,)."""
    import gzip
    import numpy as np

    def load(name, offset):
        for fn in (name + ".gz", name):
            path = os.path.join(raw_dir, fn)
            if os.path.exists(path):
                with (gzip.open(path, "rb") if fn.endswith(".gz") else open(path, "rb")) as f:
                    return np.frombuffer(f.read(), dtype=np.uint8, offset=offset)
        raise FileNotFoundError(f"{name}(.gz) not found in {raw_dir}")

    imgs = load(f"{split}-images-idx3-ubyte", 16).reshape(-1, 28, 28)
    labs = load(f"{split}-labels-idx1-ubyte", 8)
    assert len(imgs) == len(labs), "image / label count mismatch"
    return torch.from_numpy(imgs.copy()), torch.from_numpy(labs.astype(np.int64))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="data", help="torchvision download directory")
    p.add_argument("--out", default="data/fmnist_pca30.pt")
    p.add_argument("--dim", type=int, default=30, help="number of principal components (784 = full rotation)")
    p.add_argument("--pixel-range", choices=["pm1", "01"], default="pm1")
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--raw-dir", default=None,
                   help="folder with the four original files (train-images-idx3-ubyte.gz, "
                        "train-labels-idx1-ubyte.gz, t10k-images-idx3-ubyte.gz, t10k-labels-idx1-ubyte.gz): "
                        "read directly, no torchvision and no download")
    args = p.parse_args(argv)

    if args.raw_dir:
        Xtr_u8, ytr = read_idx_pair(args.raw_dir, "train")
        Xte_u8, yte = read_idx_pair(args.raw_dir, "t10k")
    else:
        from torchvision import datasets  # imported here so the rest of the package does not need torchvision
        tr = datasets.FashionMNIST(args.root, train=True, download=True)
        te = datasets.FashionMNIST(args.root, train=False, download=True)
        Xtr_u8, ytr, Xte_u8, yte = tr.data, tr.targets, te.data, te.targets
    Xtr = Xtr_u8.reshape(-1, 784).double() / 255.0
    Xte = Xte_u8.reshape(-1, 784).double() / 255.0
    if args.pixel_range == "pm1":
        Xtr, Xte = 2 * Xtr - 1, 2 * Xte - 1
    mu = Xtr.mean(0)
    Xc = Xtr - mu
    C = Xc.T @ Xc / (Xc.shape[0] - 1)
    evals, evecs = torch.linalg.eigh(C)
    order = torch.argsort(evals, descending=True)
    evals, evecs = evals[order], evecs[:, order]
    V = evecs[:, : args.dim]
    # deterministic sign convention: largest-|.| loading of each PC positive
    sgn = torch.sign(V.gather(0, V.abs().argmax(0, keepdim=True)))
    V = V * sgn
    Ztr = (Xc @ V) * args.scale
    Zte = ((Xte - mu) @ V) * args.scale
    expl = float(evals[: args.dim].sum() / evals.sum())

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({
        "Z_train": Ztr, "y_train": ytr.clone().long(),
        "Z_test": Zte, "y_test": yte.clone().long(),
        "V": V, "mu": mu, "eigenvalues": evals, "explained_variance": expl,
        "class_names": FMNIST_CLASSES, "dim": args.dim, "scale": args.scale,
        "pixel_range": args.pixel_range, "source": "FashionMNIST",
    }, args.out)
    print(f"saved {args.out}:  d={args.dim}, explained variance {expl:.4f}, "
          f"rms coordinate {Ztr.pow(2).mean().sqrt():.3f}, top PC variances {evals[:5].tolist()}")


if __name__ == "__main__":
    main()
