"""
common.py -- shared conventions and small utilities.

Conventions used in every module
--------------------------------
* Forward OU process  dX = -X dt + sqrt(2) dW, hence
        X_t = alpha_t X_0 + sigma_t Z,   alpha_t = exp(-t),   sigma_t^2 = 1 - exp(-2t),
  and rho_t = alpha_t^2 / sigma_t^2.
* All the *analysis* (fold location, Hessians, Newton solves, finite differences) runs in
  float64.  The tests compare quantities at the 1e-8 .. 1e-12 level, which float32 cannot
  resolve.  Training of the score network is done in float32 and the network is cast to
  float64 afterwards.
* Time t is always a 0-dim torch tensor, so that torch.func can differentiate w.r.t. it
  (needed for  A = <u, d_t S_t(x*)>, the transversality coefficient of the fold).
"""
from __future__ import annotations

import json
import math
import os
import random
from dataclasses import asdict, is_dataclass
from typing import Any, Iterable

import numpy as np
import torch

DTYPE = torch.float64

FMNIST_CLASSES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]

# The seven class pairs of Table 1 of the NLDL abstract (FMNIST class indices).
ABSTRACT_PAIRS = [(1, 7), (7, 9), (5, 7), (0, 6), (2, 4), (4, 6), (2, 6)]


# --------------------------------------------------------------------------- devices / seeds
def get_device(name: str | None = None) -> torch.device:
    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------- OU schedule
def alpha(t: torch.Tensor) -> torch.Tensor:
    return torch.exp(-t)


def sigma2(t: torch.Tensor) -> torch.Tensor:
    # expm1 keeps full relative precision for small t
    return -torch.expm1(-2.0 * t)


def rho(t: torch.Tensor) -> torch.Tensor:
    return torch.exp(-2.0 * t) / sigma2(t)


def tt(t: float, like: torch.Tensor) -> torch.Tensor:
    """Wrap a python float as a 0-dim tensor with the dtype/device of `like`."""
    return torch.tensor(float(t), dtype=like.dtype, device=like.device)


# --------------------------------------------------------------------------- linear algebra
def unit(v: torch.Tensor) -> torch.Tensor:
    return v / torch.linalg.norm(v)


def sym(J: torch.Tensor) -> torch.Tensor:
    return 0.5 * (J + J.T)


def sin_angle(u: torch.Tensor, v: torch.Tensor) -> float:
    """sin of the angle between the *lines* spanned by u and v.
    Computed as |u - (u.v)v| for unit vectors: stable for tiny angles (unlike acos)."""
    u, v = unit(u), unit(v)
    return float(torch.linalg.norm(u - (u @ v) * v))


def angle_deg(u: torch.Tensor, v: torch.Tensor) -> float:
    c = float(abs(unit(u) @ unit(v)))
    return math.degrees(math.acos(min(1.0, c)))


def kantorovich_bound(kappa: float) -> float:
    """Lower bound 2 sqrt(kappa)/(1+kappa) on cos(Delta) (Kantorovich)."""
    return 2.0 * math.sqrt(kappa) / (1.0 + kappa)


# --------------------------------------------------------------------------- I/O helpers
def to_py(o: Any) -> Any:
    """Recursively convert tensors / numpy objects into JSON-serialisable python objects."""
    if isinstance(o, torch.Tensor):
        o = o.detach().cpu()
        if o.is_complex():
            return {"real": to_py(o.real), "imag": to_py(o.imag)}
        return o.item() if o.dim() == 0 else o.tolist()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    if is_dataclass(o) and not isinstance(o, type):
        return to_py(asdict(o))
    if isinstance(o, dict):
        return {str(k): to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_py(v) for v in o]
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return str(o)
    return o


def save_json(obj: Any, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(to_py(obj), f, indent=2)


def load_json(path: str) -> Any:
    with open(path) as f:
        return json.load(f)


def parse_pairs(s: str) -> list[tuple[int, int]]:
    """'5,7;1,7' -> [(5,7),(1,7)]"""
    out = []
    for item in s.split(";"):
        item = item.strip()
        if item:
            a, b = (int(z) for z in item.split(","))
            out.append((a, b))
    return out


def parse_groups(s: str) -> list[list[int]]:
    """'9;1;0,2,3' -> [[9],[1],[0,2,3]]"""
    return [[int(z) for z in item.split(",")] for item in s.split(";") if item.strip()]


def parse_floats(s: str) -> list[float]:
    return [float(z) for z in s.split(",") if z.strip()]


def md_table(rows: list[dict], cols: Iterable[str], fmt: str = "{:.4g}") -> str:
    cols = list(cols)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c, "")
            cells.append(fmt.format(v) if isinstance(v, float) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# --------------------------------------------------------------------------- class posterior columns
POSTERIOR_NOTE = ("gamma_a = class posterior of the FIRST class of the pair.  'newborn max' = the maximum born "
                  "at the fold; 'other max' = its parent (--locate scan) or the maximum reached from the other "
                  "class mean (--locate means); each shown as 'dominant class (its posterior)'.  log-odds gap = "
                  "|logit gamma_a(newborn) - logit gamma_a(other)|; a class split shows as a large gap with the two "
                  "maxima on opposite sides of 1/2.")


def posterior_columns(r: dict) -> dict:
    """Class-posterior columns of one pair result (run_pair_tests JSON), for the report tables."""
    cp = r.get("class_purity") or {}
    if not cp:
        return {}
    na, nb = r["names"]

    def f(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return float("nan")

    gn, go = f(cp.get("gamma_a_newborn")), f(cp.get("gamma_a_other"))

    def lab(g):
        if g != g:
            return "n/a"
        return f"{na if g >= 0.5 else nb} ({max(g, 1 - g):.3f})"

    return {"newborn max": lab(gn), "other max": lab(go), "gamma_a newborn": gn, "gamma_a other": go,
            "log-odds gap": f(cp.get("logodds_gap")), "gamma_a(x*)": f(cp.get("gamma_a_at_xstar")),
            "locate": cp.get("method", "means")}
