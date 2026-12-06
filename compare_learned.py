"""
compare_learned.py -- first fold of each pair, learned vs exact empirical score, side by side
(Table 2 of the paper: t* empirical, t* learned).

    python compare_learned.py --pairs "5,7;7,0;..." --empirical-dir results/pairs_empirical \
        --learned-dir results/pairs_learned --out results/compare_learned.md

Reads the pair_<a>_<b>.json files of run_pair_tests.py; nothing is recomputed.  (Formerly an inline
step of run_learned.sh; the output is unchanged.)
"""
import argparse
import json
import os

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--pairs", required=True)
p.add_argument("--empirical-dir", default="results/pairs_empirical")
p.add_argument("--learned-dir", default="results/pairs_learned")
p.add_argument("--out", default="results/compare_learned.md")
args = p.parse_args()
pairs, emp_dir, lrn_dir, compare = args.pairs, args.empirical_dir, args.learned_dir, True

def load(d, a, b):
    try:
        return json.load(open(os.path.join(d, f"pair_{a}_{b}.json")))
    except Exception:
        return None

def num(x, fmt=".3g"):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "n/a"
    return "n/a" if v != v else format(v, fmt)

def newborn(r):
    cp = (r or {}).get("class_purity") or {}
    g = cp.get("gamma_a_newborn")
    if g is None:
        return "n/a"
    na, nb = r["names"]
    g = float(g)
    return f"{na if g >= 0.5 else nb} ({max(g, 1 - g):.2f})"

def t2(r, key):
    rows = r["test2_time_shift"]["directions"]["random"]["rows"]
    return rows[min(1, len(rows) - 1)][key]

hdr = ["pair", "t* emp", "t* learned", "rel. diff t*", "newborn emp", "newborn learned", "Delta emp", "Delta learned",
       "asymmetry of J", "cos(l,r)", "T1 learned", "T2 err (left l)", "T2 err (right r)", "ratio meas", "ratio <l,r>/<l,d>",
       "1/cosDelta learned"]
lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
for item in pairs.split(";"):
    item = item.strip()
    if not item:
        continue
    a, b = item.split(",")
    L = load(lrn_dir, a, b)
    E = load(emp_dir, a, b) if compare else None
    name = " / ".join((L or E or {"names": [a, b]})["names"])
    if not L or not L.get("found"):
        lines.append(f"| {name} | {num(E['fold']['t'], '.4g') if E and E.get('found') else 'n/a'} | no fold | | {newborn(E)} | | | | | | | | | | | |")
        continue
    te = float(E["fold"]["t"]) if E and E.get("found") else float("nan")
    tl = float(L["fold"]["t"])
    nf, ts = L["normal_form"], L["test2_time_shift"]
    lines.append("| " + " | ".join([
        name, num(te, ".4g"), num(tl, ".4g"), num((tl - te) / te if te == te else float("nan"), "+.2f"),
        newborn(E) if E else "n/a", newborn(L),
        num(E["test3_geometry"]["Delta_deg"], ".1f") if E and E.get("found") else "n/a",
        num(L["test3_geometry"]["Delta_deg"], ".1f"),
        num(nf["asymmetry"], ".2f"), num(nf["cos_l_r"], ".3f"), str(L["test1_spectrum"]["pass"]),
        num(t2(L, "rel_err"), ".1e"), num(t2(L, "rel_err_right_formula"), ".1e"),
        num(ts["leverage_ratio_measured"], ".3f"), num(ts["leverage_ratio_pred"], ".3f"), num(ts["inv_cos_Delta"], ".3f"),
    ]) + " |")
txt = ("# Learned vs exact empirical score\n\n"
       "t*: first fold of the pair density (same locate method for both).  newborn = class of the maximum born at "
       "the fold (its posterior).  For the learned score J is not symmetric: the time-shift formula uses the LEFT "
       "null vector l; 'T2 err (right r)' is the naive formula with u = r, shown for contrast (random direction, "
       "second magnitude).  The leverage ratio is predicted by <l,r>/<l,d_hat>, which equals 1/cos Delta only for "
       "a symmetric J.\n\n" + "\n".join(lines) + "\n")
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
open(args.out, "w").write(txt)
print(txt)
