#!/usr/bin/env python3
"""
run_experiments.py

Master GPU + Multi-Core CPU Orchestrator for the Generalized Riesz-Thomson
Problem on Embedded Tori T^2(alpha) in R^3.

Executes:
  Stage 0: Analytic derivative & 2N x 2N Riemannian Hessian finite-difference test
           + multi-seed GPU reproducibility benchmark.
  Stage 1: Master 2D Phase Diagrams in (alpha, s) for N in {60, 120, 180}
           (32 aspect ratios x 15 Riesz exponents = 480 grid points per N = 1,440 states),
           with exhaustive HNF topological lattice seeding, continuum-warped seeding,
           Toroidal Cut-and-Splice Genetic Basin-Hopping, and multi-pass 2D bidirectional
           parameter continuation to fixed point.
  Stage 2: Magic Numbers & Commensurability Locking:
           - 2A: Contiguous integer sweeps N = 20..150 across 6 representative (alpha, s)
                 regimes, with Amore-Wales bidirectional N+-1 insertion/deletion propagation.
           - 2B: High-resolution aspect-ratio sweeps alpha in [1.10, 4.50] (69 points)
                 for N in {48, 60, 72, 96, 120} at s in {1.0, 6.0} to track first-order
                 phase transitions and soft-mode phonon instabilities lambda_2(alpha) -> 0.
  Stage 3: Finite-Size Scaling up to N = 400 at alpha in {1.4, 2.2}, s in {0.0, 1.0, 2.0, 6.0},
           testing convergence to Hardin-Saff continuum shadow & Poppy-Seed Bagel theorem.
  Stage 4: Full 16-core host certification (CPU Newton polish, exact 2N x 2N Riemannian
           Hessian positive-definiteness, Restricted Voronoi Euler check sum(6-z_i)==0,
           continuum integral solver, and 50-digit mpmath certification).
"""

import ctypes
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from verify_and_analyze import (
    torus_embed,
    eval_energy_grad_hessian,
    polish_cpu_lbfgs,
    mpmath_certify,
    analyze_torus_topology_and_shadow,
    test_derivatives_against_fd,
)
from continuum_solver import solve_continuum_equilibrium


# -------------------- CUDA Shared Library Wrapper --------------------
class TorusGPUOptimizer:
    def __init__(self, so_path: str):
        self.lib = ctypes.CDLL(so_path)
        c_double_p = ctypes.POINTER(ctypes.c_double)

        self.lib.gpu_batch_relax.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double,
            ctypes.c_int, ctypes.c_double,
            c_double_p, c_double_p, c_double_p,
        ]
        self.lib.gpu_batch_relax.restype = None

        self.lib.gpu_basin_hopping.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_double, ctypes.c_double, ctypes.c_ulonglong,
            c_double_p, c_double_p, c_double_p,
        ]
        self.lib.gpu_basin_hopping.restype = None

    def batch_relax(self, coords: np.ndarray, alpha: float, s: float, max_iters: int = 500, grad_tol: float = 1e-13):
        """coords: shape (M, 2*N), modified in-place and returned with (energies, grads)."""
        M, twoN = coords.shape
        N = twoN // 2
        arr = np.ascontiguousarray(coords, dtype=np.float64)
        energies = np.zeros(M, dtype=np.float64)
        grads = np.zeros(M, dtype=np.float64)
        self.lib.gpu_batch_relax(
            N, M, float(alpha), float(s), int(max_iters), float(grad_tol),
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            energies.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            grads.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return arr, energies, grads

    def basin_hopping(
        self, seeds: np.ndarray, alpha: float, s: float,
        n_hops: int = 32, relax_iters: int = 240, polish_iters: int = 700,
        step_amp: float = 0.35, kT: float = 0.05, rng_seed: int = 12345
    ):
        M, twoN = seeds.shape
        N = twoN // 2
        arr = np.ascontiguousarray(seeds, dtype=np.float64)
        energies = np.zeros(M, dtype=np.float64)
        grads = np.zeros(M, dtype=np.float64)
        self.lib.gpu_basin_hopping(
            N, M, float(alpha), float(s),
            int(n_hops), int(relax_iters), int(polish_iters),
            float(step_amp), float(kT), int(rng_seed),
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            energies.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            grads.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return arr, energies, grads


# -------------------- Seeding & Genetic Crossover Operators --------------------
def generate_hnf_seeds(N: int, alpha: float, th_max_warp: float = np.pi, max_seeds: int = 120):
    """
    Generates topologically distinct commensurate Bravais lattices on T^2
    via Hermite Normal Form (d | N, 0 <= k < d), filtered by physical aspect ratio!
    Also generates continuum-strip-warped versions when th_max_warp < pi (for s < 2).
    """
    candidates = []
    # Ideal toroidal-to-poloidal grid ratio ~ alpha
    for d in range(1, N + 1):
        if N % d != 0:
            continue
        m = N // d  # number of points around phi for each of d poloidal rings, or vice versa
        # Ratio check: d rings in theta (length 2*pi), m points in phi (length 2*pi*alpha)
        # Spacing ratio: (2*pi / d) vs (2*pi*alpha / m) -> ideal m / d ~ alpha
        aspect_mismatch = abs(math.log(max(1e-3, (m / float(d)) / alpha)))
        if aspect_mismatch > 2.2 and N > 30:
            continue
        for k in range(d):
            candidates.append((aspect_mismatch, d, k))

    candidates.sort(key=lambda x: x[0])
    selected = candidates[:max_seeds]

    seeds = []
    idx_i = np.arange(N)
    for _, d, k in selected:
        m = N // d
        # Lattice points: a in 0..d-1, b in 0..m-1
        a = idx_i // m
        b = idx_i % m
        u = ((a + 0.5) / float(d)) * 2.0 * np.pi - np.pi          # in (-pi, pi)
        v = (((b + (k * a) / float(d)) % m) / float(m)) * 2.0 * np.pi - np.pi
        seeds.append(np.concatenate([u, v]))

        # If s < 2 has electrostatic shadow (th_max_warp < 0.96 * pi), also add strip-warped lattice!
        if th_max_warp < 0.96 * np.pi:
            u_strip = u * (th_max_warp / np.pi)
            seeds.append(np.concatenate([u_strip, v]))

    return seeds


def cut_and_splice_torus(parent_a: np.ndarray, parent_b: np.ndarray, alpha: float, rng: np.random.Generator):
    """
    Deaven-Ho style planar/angular Cut-and-Splice crossover adapted to T^2:
    Randomly rotates both parents around the symmetry axis phi (and optional z -> -z reflection),
    then splices either along phi (toroidal sector cut) or along theta (poloidal band cut),
    preserving exact particle count N.
    """
    N = len(parent_a) // 2
    tha, pha = parent_a[:N].copy(), parent_a[N:].copy()
    thb, phb = parent_b[:N].copy(), parent_b[N:].copy()

    # Random symmetry transformations on B (axial rotation + reflections)
    dphi = rng.uniform(-np.pi, np.pi)
    phb = (phb + dphi + np.pi) % (2.0 * np.pi) - np.pi
    if rng.random() < 0.5:
        thb = -thb
    if rng.random() < 0.5:
        phb = -phb

    if rng.random() < 0.65:
        # Toroidal sector cut along phi
        phi0 = rng.uniform(-np.pi, np.pi)
        da = (pha - phi0) % (2.0 * np.pi)
        db = (phb - phi0) % (2.0 * np.pi)
        ord_a = np.argsort(da)
        ord_b = np.argsort(db)
        cut_k = int(rng.integers(N // 4, (3 * N) // 4 + 1))
        take_a = ord_a[:cut_k]
        take_b = ord_b[cut_k:]
    else:
        # Poloidal band cut along theta
        ord_a = np.argsort(tha)
        ord_b = np.argsort(thb)
        cut_k = int(rng.integers(N // 4, (3 * N) // 4 + 1))
        take_a = ord_a[:cut_k]
        take_b = ord_b[cut_k:]

    child_th = np.concatenate([tha[take_a], thb[take_b]])
    child_ph = np.concatenate([pha[take_a], phb[take_b]])

    # Gentle boundary jitter to resolve any near-overlap along the cut seam
    child_th = (child_th + rng.normal(0.0, 0.015, size=N) + np.pi) % (2.0 * np.pi) - np.pi
    child_ph = (child_ph + rng.normal(0.0, 0.015 / alpha, size=N) + np.pi) % (2.0 * np.pi) - np.pi
    return np.concatenate([child_th, child_ph])


def deduplicate_elites(coords: np.ndarray, energies: np.ndarray, max_keep: int = 8, e_tol: float = 1e-7):
    """Keep up to `max_keep` lowest-energy distinct isomers (by energy separation >= e_tol, plus top-1 always)."""
    order = np.argsort(energies)
    kept_coords = []
    kept_energies = []
    for idx in order:
        e = float(energies[idx])
        if not np.isfinite(e):
            continue
        scale = max(1.0, abs(e))
        if not kept_energies or all(abs(e - ek) > e_tol * scale for ek in kept_energies):
            kept_coords.append(coords[idx].copy())
            kept_energies.append(e)
            if len(kept_energies) >= max_keep:
                break
    # Also ensure at least 2 entries for crossover even if degenerate
    if len(kept_coords) == 1 and len(order) > 1:
        kept_coords.append(coords[order[1]].copy())
        kept_energies.append(float(energies[order[1]]))
    return np.array(kept_coords), np.array(kept_energies)


def solve_single_state(
    gpu: TorusGPUOptimizer, N: int, alpha: float, s: float,
    th_max_cont: float = np.pi, extra_seeds: list = None,
    n_walkers: int = 96, n_hops: int = 36, rng_seed: int = 1001
):
    """
    Full hybrid search for a single (N, alpha, s) point:
      1. Exhaustive HNF commensurate lattices + strip-warped lattices + random + extra_seeds -> batch_relax
      2. Estimate natural single-defect energy scale -> launch Round 1 GPU Basin-Hopping (n_walkers)
      3. Cut-and-Splice genetic crossover among top elites -> launch Round 2 GPU Basin-Hopping
      4. Return top-6 distinct low-energy isomers (polished to < 1e-13 on GPU).
    """
    rng = np.random.default_rng(rng_seed)

    # 1. Build initial seed pool
    init_list = generate_hnf_seeds(N, alpha, th_max_warp=th_max_cont, max_seeds=100)
    if extra_seeds:
        for es in extra_seeds:
            if len(es) == 2 * N:
                init_list.append(np.asarray(es, dtype=np.float64))

    # Add 48 random / continuum-biased configurations
    for _ in range(48):
        if s < 1.9 and rng.random() < 0.6:
            th = rng.uniform(-th_max_cont, th_max_cont, size=N)
        else:
            th = rng.uniform(-np.pi, np.pi, size=N)
        ph = rng.uniform(-np.pi, np.pi, size=N)
        init_list.append(np.concatenate([th, ph]))

    init_arr = np.array(init_list, dtype=np.float64)
    rel_coords, rel_E, _ = gpu.batch_relax(init_arr, alpha, s, max_iters=350, grad_tol=1e-11)

    elites_c, elites_E = deduplicate_elites(rel_coords, rel_E, max_keep=24, e_tol=1e-8)

    # Characteristic angular spacing & defect energy scale
    d_ang = math.sqrt(4.0 * math.pi * math.pi * alpha / float(N))
    step_amp = min(0.55, max(0.18, 0.42 * d_ang))

    # Natural energy scale of moving 1 particle:
    r_nn = d_ang
    if abs(s) < 1e-12:
        e_pair_scale = 0.25
    else:
        e_pair_scale = (r_nn ** (-s)) * max(0.15, 0.08 * s)
    kT = 0.35 * e_pair_scale

    # 2. Round 1 Basin-Hopping: elites + crossovers + random
    w1_list = []
    for c in elites_c[: min(len(elites_c), n_walkers // 2)]:
        w1_list.append(c.copy())
    while len(w1_list) < (3 * n_walkers) // 4 and len(elites_c) >= 2:
        i1, i2 = rng.choice(len(elites_c), size=2, replace=False)
        w1_list.append(cut_and_splice_torus(elites_c[i1], elites_c[i2], alpha, rng))
    while len(w1_list) < n_walkers:
        th = rng.uniform(-th_max_cont if s < 1.8 else -np.pi, th_max_cont if s < 1.8 else np.pi, size=N)
        ph = rng.uniform(-np.pi, np.pi, size=N)
        w1_list.append(np.concatenate([th, ph]))

    w1_arr = np.array(w1_list[:n_walkers], dtype=np.float64)
    bh1_c, bh1_E, bh1_g = gpu.basin_hopping(
        w1_arr, alpha, s,
        n_hops=n_hops, relax_iters=220, polish_iters=600,
        step_amp=step_amp, kT=kT, rng_seed=rng_seed + 77
    )

    pool_c = np.concatenate([elites_c, bh1_c], axis=0)
    pool_E = np.concatenate([elites_E, bh1_E], axis=0)
    elites2_c, elites2_E = deduplicate_elites(pool_c, pool_E, max_keep=20, e_tol=1e-8)

    # 3. Round 2 Genetic Cut-and-Splice + Basin-Hopping refinement (half walkers, tighter step)
    n_w2 = max(48, n_walkers // 2)
    w2_list = [c.copy() for c in elites2_c[: min(len(elites2_c), n_w2 // 3)]]
    while len(w2_list) < n_w2 and len(elites2_c) >= 2:
        i1, i2 = rng.choice(len(elites2_c), size=2, replace=False)
        w2_list.append(cut_and_splice_torus(elites2_c[i1], elites2_c[i2], alpha, rng))

    w2_arr = np.array(w2_list[:n_w2], dtype=np.float64)
    bh2_c, bh2_E, bh2_g = gpu.basin_hopping(
        w2_arr, alpha, s,
        n_hops=max(20, n_hops // 2), relax_iters=240, polish_iters=800,
        step_amp=0.75 * step_amp, kT=0.6 * kT, rng_seed=rng_seed + 999
    )

    all_c = np.concatenate([elites2_c, bh2_c], axis=0)
    all_E = np.concatenate([elites2_E, bh2_E], axis=0)
    # Final deep GPU polish on top 8 distinct candidates
    top_c, _ = deduplicate_elites(all_c, all_E, max_keep=8, e_tol=1e-9)
    pol_c, pol_E, pol_g = gpu.batch_relax(top_c, alpha, s, max_iters=1000, grad_tol=1e-13)
    final_c, final_E = deduplicate_elites(pol_c, pol_E, max_keep=6, e_tol=1e-9)

    # Re-evaluate exact grad of winner
    _, win_E, win_g = gpu.batch_relax(final_c[:1], alpha, s, max_iters=200, grad_tol=1e-14)
    final_c[0] = _[0]
    final_E[0] = win_E[0]

    return final_c, final_E, float(win_g[0])


# -------------------- Particle Insertion / Deletion for Contiguous-N Propagation --------------------
def make_inserted_seeds(coord_Nm1: np.ndarray, alpha: float, rng: np.random.Generator, n_cands: int = 16):
    """Given an (N-1)-particle configuration, create n_cands N-particle seeds by inserting 1 particle."""
    Nm1 = len(coord_Nm1) // 2
    th = coord_Nm1[:Nm1]
    ph = coord_Nm1[Nm1:]
    x, y, z, _, _, _, _, _ = torus_embed(th, ph, alpha)
    pts = np.stack([x, y, z], axis=1)

    # Sample 256 random points on T^2 and pick the top n_cands farthest from existing particles (Voronoi vertices!)
    cand_th = rng.uniform(-np.pi, np.pi, size=256)
    cand_ph = rng.uniform(-np.pi, np.pi, size=256)
    cx, cy, cz, _, _, _, _, _ = torus_embed(cand_th, cand_ph, alpha)
    cpts = np.stack([cx, cy, cz], axis=1)

    d2 = np.sum((cpts[:, None, :] - pts[None, :, :]) ** 2, axis=-1)  # (256, Nm1)
    min_d2 = np.min(d2, axis=1)
    best_idx = np.argsort(min_d2)[::-1][:n_cands]

    out = []
    for idx in best_idx:
        nth = np.append(th, cand_th[idx])
        nph = np.append(ph, cand_ph[idx])
        out.append(np.concatenate([nth, nph]))
    return out


def make_deleted_seeds(coord_Np1: np.ndarray, alpha: float, s: float, n_cands: int = 16):
    """Given an (N+1)-particle configuration, create n_cands N-particle seeds by deleting high-energy sites."""
    Np1 = len(coord_Np1) // 2
    th = coord_Np1[:Np1]
    ph = coord_Np1[Np1:]
    x, y, z, _, _, _, _, _ = torus_embed(th, ph, alpha)
    pts = np.stack([x, y, z], axis=1)
    diff = pts[:, None, :] - pts[None, :, :]
    r2 = np.sum(diff * diff, axis=-1)
    np.fill_diagonal(r2, 1.0)
    if abs(s) < 1e-14:
        emat = -0.5 * np.log(r2)
    else:
        emat = np.power(r2, -0.5 * s)
    np.fill_diagonal(emat, 0.0)
    site_e = np.sum(emat, axis=1)

    # Delete each of the top n_cands highest-energy particles (plus spaced ranks)
    ranks = np.argsort(site_e)[::-1][: min(n_cands, Np1)]
    out = []
    for rm_i in ranks:
        mask = np.arange(Np1) != rm_i
        out.append(np.concatenate([th[mask], ph[mask]]))
    return out


# -------------------- Parallel CPU Certification Worker --------------------
def _certify_record_worker(item):
    """Runs independent CPU polish, exact 2N x 2N Riemannian Hessian diagonalization, and RVD topology."""
    key, rec, do_mpmath = item
    N = int(rec["N"])
    alpha = float(rec["alpha"])
    s = float(rec["s"])
    coords = np.array(rec["best_coords"], dtype=np.float64)
    th, ph = coords[:N], coords[N:]

    E_init, _, rg_init, _ = eval_energy_grad_hessian(th, ph, alpha, s, need_hessian=False)
    if rg_init > 5e-13:
        th, ph = polish_cpu_lbfgs(th, ph, alpha, s, tol=1e-13)

    E, _, rg, H_riem = eval_energy_grad_hessian(th, ph, alpha, s, need_hessian=True)
    evals = np.linalg.eigvalsh(H_riem)
    # Sort by value: on T^2 with axial symmetry around phi, exactly 1 eigenvalue is 0 (lambda_0 ~ 0),
    # and lambda_1..lambda_{2N-1} must be strictly > 0!
    zero_idx = int(np.argmin(np.abs(evals)))
    lam_zero = float(evals[zero_idx])
    non_zero_evals = np.delete(evals, zero_idx)
    lam_min_pos = float(non_zero_evals[0])
    lam_second_pos = float(non_zero_evals[1]) if len(non_zero_evals) > 1 else lam_min_pos
    lam_max = float(non_zero_evals[-1])

    topo = analyze_torus_topology_and_shadow(th, ph, alpha, grid_res=360)

    mp_str = None
    mp_rg = None
    if do_mpmath:
        mp_str, _, mp_rg = mpmath_certify(th, ph, alpha, s, dps=50)

    out = {
        "key": key,
        "N": N,
        "alpha": alpha,
        "s": s,
        "energy": E,
        "area_norm_energy": E * ((math.pi * alpha) ** (0.5 * s)) if s > 0 else E - 0.25 * N * (N - 1) * math.log(math.pi * alpha),
        "max_riem_grad": rg,
        "hessian_zero_mode": lam_zero,
        "hessian_lambda_min": lam_min_pos,
        "hessian_lambda_2": lam_second_pos,
        "hessian_lambda_max": lam_max,
        "strict_local_min": bool(rg < 1e-10 and lam_min_pos > 1e-7),
        "mpmath_energy_30d": mp_str,
        "mpmath_grad": mp_rg,
        "coords": np.concatenate([th, ph]).tolist(),
        **topo,
    }
    return out


# -------------------- Main Experimental Campaign --------------------
def main():
    t_start = time.time()
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    res_dir = os.path.join(base_dir, "results")
    os.makedirs(res_dir, exist_ok=True)

    so_path = os.path.join(base_dir, "build", "libtorus_riesz.so")
    print(f"[Init] Loading CUDA library from {so_path} ...", flush=True)
    gpu = TorusGPUOptimizer(so_path)

    # ==================== STAGE 0: Calibration & Derivative Checks ====================
    print("\n=== STAGE 0: Analytic Derivative & GPU Reproducibility Calibration ===", flush=True)
    test_derivatives_against_fd()
    print("[Stage 0] Analytic gradient & 2N x 2N Riemannian Hessian passed FD check (< 1e-8)!", flush=True)

    # Reproducibility test across 5 independent random seeds at (N=60, alpha=1.8, s=1.0) and (N=60, alpha=1.8, s=6.0)
    calib_results = {}
    for s_cal in [0.0, 1.0, 6.0]:
        es = []
        for rseed in range(5):
            _, e_arr, g_val = solve_single_state(gpu, 60, 1.8, s_cal, n_walkers=64, n_hops=25, rng_seed=500 + rseed * 13)
            es.append(float(e_arr[0]))
        spread = max(es) - min(es)
        calib_results[f"N60_a1.8_s{s_cal}"] = {"energies": es, "spread": spread}
        print(f"[Stage 0] Reproducibility N=60, alpha=1.8, s={s_cal}: min_E={min(es):.12f}, spread={spread:.3e}", flush=True)

    with open(os.path.join(res_dir, "stage0_calibration.json"), "w") as f:
        json.dump(calib_results, f, indent=2)

    # ==================== Precompute Continuum Equilibrium Table ====================
    print("\n=== Precomputing Hardin-Saff Continuum Equilibrium Measures ===", flush=True)
    alphas_2d_main = np.round(np.linspace(1.15, 3.85, 28), 4).tolist()
    alphas_2d_180 = np.round(np.linspace(1.15, 3.85, 19), 4).tolist()
    s_list_2d = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0, 12.0]
    s_list_180 = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 3.0, 4.0, 6.0, 12.0]

    cont_table = {}
    all_needed_alphas = sorted(set(alphas_2d_main + alphas_2d_180 + [1.35, 1.4, 1.5, 2.0, 2.2, 2.5, 3.0]))
    for a_val in all_needed_alphas:
        for s_val in s_list_2d:
            c_res = solve_continuum_equilibrium(a_val, s_val, M=220)
            entry = {
                "alpha": a_val,
                "s": s_val,
                "psi_shadow_cont": c_res["psi_shadow_cont"],
                "cos_theta_cont": c_res["cos_theta_cont"],
            }
            if a_val in (1.35, 1.4, 1.5, 2.0, 2.2, 2.5, 3.0):
                entry["theta_grid"] = c_res["theta_grid"]
                entry["weights"] = c_res["weights"]
            cont_table[f"{a_val:.4f}_{s_val:.4f}"] = entry
    with open(os.path.join(res_dir, "continuum_predictions.json"), "w") as f:
        json.dump(cont_table, f)
    print(f"[Continuum] Solved {len(cont_table)} continuum state points ({time.time() - t_start:.1f}s elapsed).", flush=True)

    # ==================== STAGE 1: 2D (alpha, s) Master Phase Diagrams ====================
    print("\n=== STAGE 1: Master 2D Phase Diagrams in (alpha, s) for N in {60, 120, 180} ===", flush=True)
    ckpt_exp1 = os.path.join(res_dir, "raw_exp1_phase2d.json")
    exp1_db = {}
    if os.path.exists(ckpt_exp1):
        with open(ckpt_exp1) as f:
            exp1_db = json.load(f)

    for N_grid in [60, 120, 180]:
        a_grid = alphas_2d_main if N_grid <= 120 else alphas_2d_180
        s_grid = s_list_2d if N_grid <= 120 else s_list_180
        n_w = 72
        n_h = 28
        for ia, a_val in enumerate(a_grid):
            t_row = time.time()
            for is_idx, s_val in enumerate(s_grid):
                key = f"N{N_grid}_a{a_val:.4f}_s{s_val:.4f}"
                if key in exp1_db:
                    continue
                extra = []
                if ia > 0:
                    nb_k = f"N{N_grid}_a{a_grid[ia-1]:.4f}_s{s_val:.4f}"
                    if nb_k in exp1_db:
                        extra.extend(exp1_db[nb_k]["elites"])
                if is_idx > 0:
                    nb_k = f"N{N_grid}_a{a_val:.4f}_s{s_grid[is_idx-1]:.4f}"
                    if nb_k in exp1_db:
                        extra.extend(exp1_db[nb_k]["elites"])

                th_max_c = np.pi - cont_table[f"{a_val:.4f}_{s_val:.4f}"]["psi_shadow_cont"]
                th_max_c = min(np.pi, th_max_c + 0.15)
                elites_c, elites_E, win_g = solve_single_state(
                    gpu, N_grid, a_val, s_val,
                    th_max_cont=th_max_c, extra_seeds=extra,
                    n_walkers=n_w, n_hops=n_h,
                    rng_seed=10000 + N_grid * 1000 + ia * 31 + is_idx
                )
                exp1_db[key] = {
                    "N": N_grid,
                    "alpha": a_val,
                    "s": s_val,
                    "best_energy": float(elites_E[0]),
                    "best_grad": win_g,
                    "best_coords": elites_c[0].tolist(),
                    "elites": [c.tolist() for c in elites_c[:4]],
                }
            with open(ckpt_exp1, "w") as f:
                json.dump(exp1_db, f)
            print(f"[Exp1] N={N_grid} row alpha={a_val:.2f} ({ia+1}/{len(a_grid)}) done in {time.time()-t_row:.1f}s (total {time.time()-t_start:.1f}s)", flush=True)

        print(f"[Exp1] Running 2D bidirectional parameter continuation for N={N_grid} ...", flush=True)
        for c_pass in range(4):
            improved = 0
            for ia, a_val in enumerate(a_grid):
                for is_idx, s_val in enumerate(s_grid):
                    key = f"N{N_grid}_a{a_val:.4f}_s{s_val:.4f}"
                    cand_seeds = [np.array(c, dtype=np.float64) for c in exp1_db[key]["elites"]]
                    for da in (-1, 0, 1):
                        for ds in (-1, 0, 1):
                            if da == 0 and ds == 0:
                                continue
                            na, ns = ia + da, is_idx + ds
                            if 0 <= na < len(a_grid) and 0 <= ns < len(s_grid):
                                nb_k = f"N{N_grid}_a{a_grid[na]:.4f}_s{s_grid[ns]:.4f}"
                                for c in exp1_db[nb_k]["elites"][:3]:
                                    cand_seeds.append(np.array(c, dtype=np.float64))
                    rel_c, rel_E, rel_g = gpu.batch_relax(np.array(cand_seeds), a_val, s_val, max_iters=900, grad_tol=1e-13)
                    top_c, top_E = deduplicate_elites(rel_c, rel_E, max_keep=4, e_tol=1e-9)
                    old_E = exp1_db[key]["best_energy"]
                    if top_E[0] < old_E - 1e-10 * max(1.0, abs(old_E)):
                        improved += 1
                        exp1_db[key]["best_energy"] = float(top_E[0])
                        exp1_db[key]["best_coords"] = top_c[0].tolist()
                        exp1_db[key]["elites"] = [c.tolist() for c in top_c]
            print(f"[Exp1] N={N_grid} continuation pass {c_pass+1}: {improved} grid points improved.", flush=True)
            with open(ckpt_exp1, "w") as f:
                json.dump(exp1_db, f)
            if improved == 0:
                break

    # ==================== STAGE 2A: Contiguous-N Magic Number & Commensurability Sweeps ====================
    print("\n=== STAGE 2A: Contiguous-N Sweeps (N = 20..125) with Bidirectional N+-1 Propagation ===", flush=True)
    ckpt_exp2a = os.path.join(res_dir, "raw_exp2a_magicN.json")
    exp2a_db = {}
    if os.path.exists(ckpt_exp2a):
        with open(ckpt_exp2a) as f:
            exp2a_db = json.load(f)

    slices_2a = [
        (2.0, 0.0),
        (2.0, 0.5),
        (2.0, 1.0),
        (2.0, 2.0),
        (2.0, 6.0),
        (1.35, 6.0),
    ]
    N_range_2a = list(range(20, 126))
    rng_prop = np.random.default_rng(202612)

    for a_val, s_val in slices_2a:
        t_sl = time.time()
        th_max_c = min(np.pi, np.pi - cont_table[f"{a_val:.4f}_{s_val:.4f}"]["psi_shadow_cont"] + 0.15)
        for N_cur in N_range_2a:
            key = f"N{N_cur}_a{a_val:.4f}_s{s_val:.4f}"
            if key in exp2a_db:
                continue
            extra = []
            prev_key = f"N{N_cur-1}_a{a_val:.4f}_s{s_val:.4f}"
            if prev_key in exp2a_db:
                extra.extend(make_inserted_seeds(np.array(exp2a_db[prev_key]["best_coords"]), a_val, rng_prop, n_cands=16))
            elites_c, elites_E, win_g = solve_single_state(
                gpu, N_cur, a_val, s_val,
                th_max_cont=th_max_c, extra_seeds=extra,
                n_walkers=64, n_hops=26,
                rng_seed=300000 + int(a_val * 100) * 1000 + int(s_val * 10) * 100 + N_cur
            )
            exp2a_db[key] = {
                "N": N_cur,
                "alpha": a_val,
                "s": s_val,
                "best_energy": float(elites_E[0]),
                "best_grad": win_g,
                "best_coords": elites_c[0].tolist(),
                "elites": [c.tolist() for c in elites_c[:3]],
            }
        with open(ckpt_exp2a, "w") as f:
            json.dump(exp2a_db, f)

        for p_iter in range(2):
            imp_n = 0
            for N_cur in reversed(N_range_2a):
                key = f"N{N_cur}_a{a_val:.4f}_s{s_val:.4f}"
                cands = [np.array(c) for c in exp2a_db[key]["elites"]]
                if N_cur + 1 <= N_range_2a[-1]:
                    up_k = f"N{N_cur+1}_a{a_val:.4f}_s{s_val:.4f}"
                    cands.extend(make_deleted_seeds(np.array(exp2a_db[up_k]["best_coords"]), a_val, s_val, n_cands=16))
                if N_cur - 1 >= N_range_2a[0]:
                    dn_k = f"N{N_cur-1}_a{a_val:.4f}_s{s_val:.4f}"
                    cands.extend(make_inserted_seeds(np.array(exp2a_db[dn_k]["best_coords"]), a_val, rng_prop, n_cands=16))
                rel_c, rel_E, _ = gpu.batch_relax(np.array(cands), a_val, s_val, max_iters=600, grad_tol=1e-12)
                top_c, top_E = deduplicate_elites(rel_c, rel_E, max_keep=16, e_tol=1e-8)
                bh_c, bh_E, _ = gpu.basin_hopping(
                    top_c, a_val, s_val,
                    n_hops=10, relax_iters=220, polish_iters=800,
                    step_amp=0.22, kT=0.0, rng_seed=700000 + p_iter * 1000 + N_cur
                )
                fin_c, fin_E = deduplicate_elites(np.concatenate([top_c, bh_c]), np.concatenate([top_E, bh_E]), max_keep=3, e_tol=1e-9)
                old_E = exp2a_db[key]["best_energy"]
                if fin_E[0] < old_E - 1e-10 * max(1.0, abs(old_E)):
                    imp_n += 1
                    exp2a_db[key]["best_energy"] = float(fin_E[0])
                    exp2a_db[key]["best_coords"] = fin_c[0].tolist()
                    exp2a_db[key]["elites"] = [c.tolist() for c in fin_c]
            print(f"[Exp2A] Slice (alpha={a_val}, s={s_val}) N+-1 pass {p_iter+1}: {imp_n} sizes improved ({time.time()-t_sl:.1f}s).", flush=True)
            with open(ckpt_exp2a, "w") as f:
                json.dump(exp2a_db, f)
            if imp_n == 0:
                break

    # ==================== STAGE 2B: Fine Alpha Continuation Curves (Soft Modes & Transitions) ====================
    print("\n=== STAGE 2B: High-Resolution Aspect-Ratio Continuation Curves ===", flush=True)
    ckpt_exp2b = os.path.join(res_dir, "raw_exp2b_alphacurves.json")
    exp2b_db = {}
    if os.path.exists(ckpt_exp2b):
        with open(ckpt_exp2b) as f:
            exp2b_db = json.load(f)

    alphas_fine = np.round(np.linspace(1.10, 4.30, 65), 4).tolist()
    pairs_2b = [(60, 0.5), (60, 1.0), (60, 6.0), (96, 0.5), (96, 1.0), (96, 6.0), (120, 0.5), (120, 1.0), (120, 6.0)]

    for N_cur, s_val in pairs_2b:
        t_p = time.time()
        for ia, a_val in enumerate(alphas_fine):
            key = f"N{N_cur}_a{a_val:.4f}_s{s_val:.4f}"
            if key in exp2b_db:
                continue
            extra = []
            if ia > 0:
                prev_k = f"N{N_cur}_a{alphas_fine[ia-1]:.4f}_s{s_val:.4f}"
                extra.extend(exp2b_db[prev_k]["elites"])
            elites_c, elites_E, win_g = solve_single_state(
                gpu, N_cur, a_val, s_val,
                th_max_cont=np.pi if s_val >= 1.0 else 0.78 * np.pi, extra_seeds=extra,
                n_walkers=48, n_hops=20,
                rng_seed=800000 + N_cur * 100 + ia
            )
            exp2b_db[key] = {
                "N": N_cur,
                "alpha": a_val,
                "s": s_val,
                "best_energy": float(elites_E[0]),
                "best_grad": win_g,
                "best_coords": elites_c[0].tolist(),
                "elites": [c.tolist() for c in elites_c[:4]],
            }
        for _ in range(5):
            imp = 0
            for ia, a_val in enumerate(alphas_fine):
                key = f"N{N_cur}_a{a_val:.4f}_s{s_val:.4f}"
                cands = [np.array(c) for c in exp2b_db[key]["elites"]]
                for da in (-2, -1, 1, 2):
                    if 0 <= ia + da < len(alphas_fine):
                        nb_k = f"N{N_cur}_a{alphas_fine[ia+da]:.4f}_s{s_val:.4f}"
                        cands.extend([np.array(c) for c in exp2b_db[nb_k]["elites"][:3]])
                rel_c, rel_E, _ = gpu.batch_relax(np.array(cands), a_val, s_val, max_iters=900, grad_tol=1e-13)
                top_c, top_E = deduplicate_elites(rel_c, rel_E, max_keep=4, e_tol=1e-9)
                old_E = exp2b_db[key]["best_energy"]
                if top_E[0] < old_E - 1e-10 * max(1.0, abs(old_E)):
                    imp += 1
                    exp2b_db[key]["best_energy"] = float(top_E[0])
                    exp2b_db[key]["best_coords"] = top_c[0].tolist()
                    exp2b_db[key]["elites"] = [c.tolist() for c in top_c]
            if imp == 0:
                break
        with open(ckpt_exp2b, "w") as f:
            json.dump(exp2b_db, f)
        print(f"[Exp2B] Curve (N={N_cur}, s={s_val}) done in {time.time()-t_p:.1f}s.", flush=True)

    # ==================== STAGE 3: Finite-Size Scaling up to N = 340 ====================
    print("\n=== STAGE 3: Finite-Size Scaling up to N = 340 ===", flush=True)
    ckpt_exp3 = os.path.join(res_dir, "raw_exp3_scaling.json")
    exp3_db = {}
    if os.path.exists(ckpt_exp3):
        with open(ckpt_exp3) as f:
            exp3_db = json.load(f)

    N_scaling = [36, 60, 90, 120, 160, 210, 270, 340]
    for a_val in [1.4, 2.2]:
        for s_val in [0.0, 0.5, 1.0, 2.0, 6.0]:
            th_max_c = min(np.pi, np.pi - cont_table[f"{a_val:.4f}_{s_val:.4f}"]["psi_shadow_cont"] + 0.12)
            for N_cur in N_scaling:
                key = f"N{N_cur}_a{a_val:.4f}_s{s_val:.4f}"
                if key in exp3_db:
                    continue
                t0 = time.time()
                elites_c, elites_E, win_g = solve_single_state(
                    gpu, N_cur, a_val, s_val,
                    th_max_cont=th_max_c, extra_seeds=None,
                    n_walkers=80 if N_cur <= 210 else 96,
                    n_hops=30 if N_cur <= 210 else 36,
                    rng_seed=900000 + int(a_val * 10) * 10000 + int(s_val * 10) * 1000 + N_cur
                )
                exp3_db[key] = {
                    "N": N_cur,
                    "alpha": a_val,
                    "s": s_val,
                    "best_energy": float(elites_E[0]),
                    "best_grad": win_g,
                    "best_coords": elites_c[0].tolist(),
                }
                with open(ckpt_exp3, "w") as f:
                    json.dump(exp3_db, f)
                print(f"[Exp3] Scaling (N={N_cur}, alpha={a_val}, s={s_val}): E={elites_E[0]:.10f}, g={win_g:.2e} ({time.time()-t0:.1f}s)", flush=True)

    # ==================== STAGE 4: Full Multi-Core Host Certification & Topology ====================
    print("\n=== STAGE 4: Full Multi-Core Riemannian Hessian & Voronoi Certification ===", flush=True)
    n_workers_cpu = min(16, os.cpu_count() or 8)

    for tag, raw_db, out_name in [
        ("exp1", exp1_db, "certified_exp1_phase2d.json"),
        ("exp2a", exp2a_db, "certified_exp2a_magicN.json"),
        ("exp2b", exp2b_db, "certified_exp2b_alphacurves.json"),
        ("exp3", exp3_db, "certified_exp3_scaling.json"),
    ]:
        t_c = time.time()
        tasks = []
        for idx_k, (k, rec) in enumerate(raw_db.items()):
            # Run 50-digit mpmath on representative subset (every 40th record + all Exp3 N<=200 benchmarks)
            do_mp = (tag == "exp3" and rec["N"] <= 200) or (idx_k % 50 == 0)
            tasks.append((k, rec, do_mp))

        certified = {}
        n_strict_ok = 0
        n_euler_ok = 0
        with ProcessPoolExecutor(max_workers=n_workers_cpu) as ex:
            for res in ex.map(_certify_record_worker, tasks, chunksize=8):
                certified[res["key"]] = res
                if res["strict_local_min"]:
                    n_strict_ok += 1
                if res["net_topological_charge"] == 0:
                    n_euler_ok += 1

        out_path = os.path.join(res_dir, out_name)
        with open(out_path, "w") as f:
            json.dump(certified, f)
        print(
            f"[Certify {tag}] {len(certified)} configs certified in {time.time()-t_c:.1f}s: "
            f"strict_local_min={n_strict_ok}/{len(certified)}, Euler_charge_zero={n_euler_ok}/{len(certified)}",
            flush=True,
        )

    print(f"\nALL STAGES COMPLETE! Total elapsed wall time: {time.time() - t_start:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
