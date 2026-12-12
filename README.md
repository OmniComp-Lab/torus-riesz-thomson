# Minimal Riesz Energy Configurations and Topological Defects on Embedded Tori

Source code, certified coordinate archives, continuum equilibrium solutions, and manuscript files for:

> **Minimal Riesz Energy Configurations and Topological Defects on Embedded Tori**  
> G. Cao (ORCID: [0009-0004-9259-835X](https://orcid.org/0009-0004-9259-835X))

## Overview

This repository maps 2,388 putative global-minimum configurations (2,196 distinct $(N, \alpha, s)$ triples plus 192 cross-survey validation records) of $N$ particles confined to a smooth torus of revolution $\mathbb{T}^2(\alpha) \subset \mathbb{R}^3$ ($\alpha = R/r > 1$) interacting via the Euclidean Riesz potential $V_s(r) = r^{-s}$ ($s > 0$) and logarithmic potential $V_0(r) = -\ln r$ ($s = 0$), across $20 \le N \le 340$, $1.10 \le \alpha \le 4.30$, and $0 \le s \le 12$.

Every configuration is verified as a strict local minimum modulo axial $SO(2)$ rotation via exact $2N \times 2N$ orthonormal Riemannian Hessian diagonalization ($\lambda_2^+ \ge 5.92 \times 10^{-15} > 0$) and shift-invariant conformal periodic Delaunay triangulation ($F = 2N$, $\sum_{i=1}^N (6 - z_i) = 0$).

## Repository Layout

- `src/`
  - `torus_riesz_opt.cu` — Parallel double-precision CUDA L-BFGS basin-hopping optimizer with Hermite normal form (HNF) Bravais-lattice seeding and toroidal cut-and-splice crossovers.
  - `run_experiments.py` — Survey driver for Experiments 1, 2A, 2B, and 3, including bidirectional parameter and $N \pm 1$ continuation.
  - `continuum_solver.py` — Spectral and active-set Karush–Kuhn–Tucker (KKT) axisymmetric continuum integral equation solver ($2M = 960$ periodic bands).
  - `certify_strict.py` & `verify_and_analyze.py` — Orthonormal Riemannian Hessian diagonalization, curvilinear Newton polishing, 50-digit `mpmath` evaluation, and exact Shewchuk conformal periodic Delaunay triangulation.
  - `pack_remote_artifacts.py` — Synchronizes scalar JSON summaries, `.xyz` exports, and the compressed IEEE-754 `.npz` archive.
  - `plot_figures.py` — Reproduces all five manuscript figures (`figures/fig1..fig5.{pdf,png}`).
- `results/`
  - `certified_exp1_phase2d.json` (1,087 states), `certified_exp2a_magicN.json` (636 states), `certified_exp2b_alphacurves.json` (585 states), `certified_exp3_scaling.json` (80 states) — Full certified records including angular coordinates `coords` ($[\theta_1,\dots,\theta_N,\varphi_1,\dots,\varphi_N]$) and Delaunay coordination numbers `coord_nums`.
  - `scalars_exp1.json`, `scalars_exp2a.json`, `scalars_exp2b.json`, `scalars_exp3.json` — Lightweight scalar tables including energies, Riemannian gradient norms, defect counts, and leading Riemannian Hessian eigenvalues (`hessian_zero_mode` = $\lambda_1$, `lambda_2_plus` / `hessian_lambda_min` = $\lambda_2^+$, `lambda_3_plus` / `hessian_lambda_2` = $\lambda_3^+$, `hessian_lambda_max` = $\lambda_{\max}$).
  - `all_2388_certified_coords.npz` — Compressed binary archive storing `<survey>__<key>__coords` (`float64`), `<survey>__<key>__z` (`int16`), and `<survey>__<key>__hess_eigs` ($[\lambda_1, \lambda_2^+, \lambda_3^+, \lambda_{\max}]$, `float64`) for all 2,388 records.
  - `continuum_predictions.json` — Axisymmetric continuum equilibrium solutions across 615 $(\alpha, s)$ points, including `psi_shadow_cont` ($\psi_{\mathrm{gap}}^\infty$), `cos_theta_cont` ($\langle\cos\theta\rangle_\infty$), `p_pi_over_p_0` ($p(\pi)/p(0)$), `kkt_gap`, and full folded band profiles (`theta_grid`, `weights`) on representative slices ($\alpha \in \{1.15, 1.35, 1.4, 1.5, 2.0, 2.2, 2.5, 3.0\}$).
  - `paper_quantitative_digest.json`, `certification_summary.json`, `stage0_calibration.json` — Aggregated verification summaries and multi-seed calibration statistics.
- `coordinates_xyz/` — 87 representative configurations in `.xyz` format (`elem x y z theta phi z_coord`, where `elem` = `B`/`C`/`N`/`O` encodes $z_i = 5, 6, 7, \text{other}$), covering all 80 Experiment 3 finite-size scaling states and 7 Figure 1 states at $N = 120, \alpha = 1.45$.
- `figures/` — Vector PDF and 300 DPI PNG figures (`fig1`–`fig5`).
- `paper/` — LaTeX manuscript (`main.tex`), bibliography (`references.bib`), and compiled PDF (`main.pdf`).

## Reproducing Figures and Manuscript

1. Regenerate all figures and synchronized summary archives from `results/`:
   ```bash
   python3 src/plot_figures.py
   ```
   (Requires Python 3.10+ with `numpy`, `scipy`, and `matplotlib`.)

2. Compile the CUDA global optimizer (requires CUDA Toolkit 12+ on an `sm_80`+ GPU):
   ```bash
   # Use -arch=native for the local GPU, or -arch=sm_89 when cross-compiling for NVIDIA L20
   nvcc -O3 -arch=native -shared -Xcompiler -fPIC src/torus_riesz_opt.cu -o build/libtorus_riesz.so
   ```

3. Compile the LaTeX manuscript:
   ```bash
   tectonic -X compile paper/main.tex
   ```

## License

MIT License. See [LICENSE](LICENSE) for details.
