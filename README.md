# Density speciation events in Diffusion Models: Hessian critical directions and modal leverage

This repository contains the code of the numerical experiments of the paper **Density speciation events in Diffusion Models: Hessian critical directions and modal leverage** (https://arxiv.org/abs/2612.11618).
Please cite the paper, if you use the code. 

```
@misc{marta2026densityspeciationeventsdiffusion,
      title={Density speciation events in Diffusion Models: Hessian critical directions and modal leverage}, 
      author={Alessio Marta and Paola Causin},
      year={2026},
      eprint={2612.11618},
      archivePrefix={arXiv},
      primaryClass={math.ST},
      url={https://arxiv.org/abs/2612.11618}, 
}
```


`bash run_paper.sh` runs all the numerical experiments of the paper.


## :white_check_mark: Tests of the theoretical results

| # | Test | Propositions |
|---|---|---|
| 1 | At a fold, $dim \ ker H = 1$, $\omega_t = 1$, all non-null eigenvalues of $H$ are negative, W invertible| Proposition 5.2 |
| 2 | Time-shift formula | Proposition 6.8, Remark 6.9 |
| 3 | Fisher–soft mode misalignment, Kantorovich lower bound and modal leverage | Proposition 5.3, Remark 6.10  |
| 4 | Effect of remote clusters in the perturbative regime | Proposition 7.5 |


## 📂 Files

```
common.py          OU schedule (alpha=e^{-t}, sigma^2=1-e^{-2t}), utilities, JSON I/O

empirical.py       exact Gaussian-smoothed empirical measure: logits, posterior moments, scores

fields.py          uniform score-field interface: empirical, learned, perturbed, constant guidance

folds.py           fold location: mean-shift bracketing in reverse time + Newton on the
                   extended system [S=0, Jv=0, |v|=1]

branches.py        continuation of critical points around a fold

analysis.py        run the four tests

generate_paths.py  reverse-time paths of a pair (Figure 4)

compare_learned.py t* of the first fold, empirical vs learned (Table 2)

model.py           set-conditioned EDM-style denoiser

prepare_data.py    FMNIST -> top-d PCA coordinates (pixels in [-1,1], no whitening)

train_score.py     DSM training of the set-conditioned score (GPU)

run_pair_tests.py  Tests 1-3 on class pairs (--backend empirical | learned)

run_remote_tests.py Test 4, remote masses (--backend empirical | learned)

delta_t.py         delta t* for constant guidance along u and d_hat

fold_eigenvalues.py eigenvalues at the fold, empirical vs learned

scan_folds.py      scan mode-creating events of a pair in reverse time

paths_projection_events.py  paths projected on the plane of every fold of the scan

posterior_branches.py       class posterior along the original and new maxima of a fold

bifurcation_diagram.py      plot the bifurcation diagram critical

paths_projection.py         paths projected on the plane of the FIRST fold (Figure 5)

make_report.py              figures + markdown tables of Tests 1-4

summarize_all_pairs.py      tables (md + csv)

selftest.py        synthetic end-to-end check (CPU, no download)

run_experiments.sh  run all numerical experiments
```
