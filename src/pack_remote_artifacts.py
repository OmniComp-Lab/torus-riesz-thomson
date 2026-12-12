#!/usr/bin/env python3
"""
pack_remote_artifacts.py

Deterministic post-certification synchronizer for all repository data archives:
1. Exports all 87 representative & scaling benchmark .xyz coordinate files
   (80 Experiment 3 scaling benchmarks + 7 Fig. 1 N=120, alpha=1.45 configurations).
2. Builds synchronized scalar JSON tables (`scalars_exp*.json`) and binary float64/int16
   coordinate + coordination archive (`all_2388_certified_coords.npz`) across all 2,388 records.
3. Generates `paper_quantitative_digest.json` and `certification_summary.json` with
   complete gradient (absolute & energy-normalized), Hessian, and topological statistics.
"""

import json
import os
import numpy as np


def torus_xyz(th, ph, alpha):
    rho = alpha + np.cos(th)
    return rho * np.cos(ph), rho * np.sin(ph), np.sin(th)


def write_xyz(fname, rec):
    N = rec["N"]
    a = rec["alpha"]
    s = rec["s"]
    coords = np.array(rec["coords"], dtype=np.float64)
    th, ph = coords[:N], coords[N:]
    x, y, z = torus_xyz(th, ph, a)
    zc = rec["coord_nums"]
    with open(fname, "w") as f:
        f.write(f"{N}\n")
        f.write(
            f"Torus_PGM N={N} alpha={a:.4f} s={s:.4f} E={rec['energy']:.15f} "
            f"max_grad={rec['max_riem_grad']:.3e} lambda_2_plus={rec['hessian_lambda_min']:.6e} "
            f"n5={rec['n5']} n6={rec['n6']} n7={rec['n7']} n_other={rec['n_other']}\n"
        )
        for i in range(N):
            elem = "C" if zc[i] == 6 else ("B" if zc[i] == 5 else ("N" if zc[i] == 7 else "O"))
            f.write(f"{elem} {x[i]: .15f} {y[i]: .15f} {z[i]: .15f} {th[i]: .15f} {ph[i]: .15f} {zc[i]}\n")


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    res_dir = os.path.join(base_dir, "results")
    xyz_dir = os.path.join(base_dir, "coordinates_xyz")
    os.makedirs(xyz_dir, exist_ok=True)

    datasets = {
        "exp1": "certified_exp1_phase2d.json",
        "exp2a": "certified_exp2a_magicN.json",
        "exp2b": "certified_exp2b_alphacurves.json",
        "exp3": "certified_exp3_scaling.json",
    }

    loaded = {}
    npz_dict = {}

    for tag, fname in datasets.items():
        with open(os.path.join(res_dir, fname), "r") as f:
            db = json.load(f)
        loaded[tag] = db

        scalars_only = {}
        for k, rec in db.items():
            npz_dict[f"{tag}__{k}__coords"] = np.array(rec["coords"], dtype=np.float64)
            npz_dict[f"{tag}__{k}__z"] = np.array(rec["coord_nums"], dtype=np.int16)
            npz_dict[f"{tag}__{k}__hess_eigs"] = np.array(
                [
                    rec["hessian_zero_mode"],
                    rec["hessian_lambda_min"],
                    rec["hessian_lambda_2"],
                    rec["hessian_lambda_max"],
                ],
                dtype=np.float64,
            )
            sc = {rk: rv for rk, rv in rec.items() if rk not in ("coords", "coord_nums")}
            sc["lambda_2_plus"] = rec["hessian_lambda_min"]
            sc["lambda_3_plus"] = rec["hessian_lambda_2"]
            scalars_only[k] = sc

        with open(os.path.join(res_dir, f"scalars_{tag}.json"), "w") as f:
            json.dump(scalars_only, f)

    npz_path = os.path.join(res_dir, "all_2388_certified_coords.npz")
    np.savez_compressed(npz_path, **npz_dict)

    exp1 = loaded["exp1"]
    exp2a = loaded["exp2a"]
    exp2b = loaded["exp2b"]
    exp3 = loaded["exp3"]

    # Export all 80 Exp3 scaling XYZs + 7 Fig. 1 representative XYZs
    for sv in [0.0, 0.25, 0.5, 1.0, 2.0, 6.0, 12.0]:
        k = f"N120_a1.4500_s{sv:.4f}"
        if k in exp1:
            write_xyz(os.path.join(xyz_dir, f"fig1_torus_N120_alpha1.45_s{sv:.2f}.xyz"), exp1[k])

    for k, rec in exp3.items():
        N = rec["N"]
        a = rec["alpha"]
        s = rec["s"]
        write_xyz(os.path.join(xyz_dir, f"torus_N{N}_alpha{a:.2f}_s{s:.2f}.xyz"), rec)

    with open(os.path.join(res_dir, "continuum_predictions.json"), "r") as f:
        cont = json.load(f)

    # 1. Defect-free onset alpha_c(N, s) and full zero-defect alpha lists across N=60, 120, 180
    alpha_c_table = {}
    zero_defect_windows = {}
    for N_g in [60, 120, 180]:
        a_list = sorted(set(r["alpha"] for r in exp1.values() if r["N"] == N_g))
        s_list = sorted(set(r["s"] for r in exp1.values() if r["N"] == N_g))
        alpha_c_table[str(N_g)] = {}
        zero_defect_windows[str(N_g)] = {}
        for sv in s_list:
            zeros = [a for a in a_list if exp1[f"N{N_g}_a{a:.4f}_s{sv:.4f}"]["total_abs_charge"] == 0]
            alpha_c_table[str(N_g)][f"{sv:g}"] = min(zeros) if zeros else None
            if zeros:
                zero_defect_windows[str(N_g)][f"{sv:g}"] = zeros

    # 2. Magic numbers & defect-free sizes in N=20..125
    magic_summary = {}
    N_vals = list(range(20, 126))
    for a_sl, s_sl in [(2.0, 0.0), (2.0, 0.5), (2.0, 1.0), (2.0, 2.0), (2.0, 6.0), (1.35, 6.0)]:
        E_arr = np.array([exp2a[f"N{n}_a{a_sl:.4f}_s{s_sl:.4f}"]["energy"] for n in N_vals])
        d2 = E_arr[2:] + E_arr[:-2] - 2.0 * E_arr[1:-1]
        norm = np.abs(E_arr[1:-1]) / (np.arange(21, 125, dtype=float) ** 2)
        d2_n = d2 / norm
        top_idx = np.argsort(d2_n)[::-1][:10]
        top_magic = [
            {
                "N": int(21 + idx),
                "d2E_norm": float(d2_n[idx]),
                "q_abs": exp2a[f"N{21+idx}_a{a_sl:.4f}_s{s_sl:.4f}"]["total_abs_charge"],
            }
            for idx in top_idx
        ]
        zero_def_sizes = [n for n in N_vals if exp2a[f"N{n}_a{a_sl:.4f}_s{s_sl:.4f}"]["total_abs_charge"] == 0]
        magic_summary[f"a{a_sl}_s{s_sl}"] = {
            "zero_defect_N_count": len(zero_def_sizes),
            "zero_defect_N_list": zero_def_sizes,
            "top_magic_peaks": top_magic,
        }

    # 3. Benchmark mpmath & finite-size scaling table (Exp3)
    scaling_rows = []
    for a_sc in [1.4, 2.2]:
        for s_sc in [0.0, 0.5, 1.0, 2.0, 6.0]:
            ck = cont[f"{a_sc:.4f}_{s_sc:.4f}"]
            for n_sc in sorted(set(r["N"] for r in exp3.values())):
                r = exp3[f"N{n_sc}_a{a_sc:.4f}_s{s_sc:.4f}"]
                z_arr = np.array(r["coord_nums"], dtype=int)
                other_vals = sorted(set(int(v) for v in z_arr if v not in (5, 6, 7)))
                other_census = {str(v): int(np.sum(z_arr == v)) for v in other_vals}
                scaling_rows.append({
                    "alpha": a_sc,
                    "s": s_sc,
                    "N": n_sc,
                    "energy": r["energy"],
                    "mpmath_energy_30d": r["mpmath_energy_30d"],
                    "max_riem_grad": r["max_riem_grad"],
                    "rel_riem_grad": r["rel_riem_grad"],
                    "hessian_zero_mode": r["hessian_zero_mode"],
                    "hessian_lambda_min": r["hessian_lambda_min"],
                    "hessian_lambda_2": r["hessian_lambda_2"],
                    "lambda_2_plus": r["hessian_lambda_min"],
                    "lambda_3_plus": r["hessian_lambda_2"],
                    "psi_shadow": r["psi_shadow"],
                    "psi_shadow_cont": ck["psi_shadow_cont"],
                    "cos_theta_mean": r["cos_theta_mean"],
                    "cos_theta_cont": ck["cos_theta_cont"],
                    "n5": r["n5"],
                    "n6": r["n6"],
                    "n7": r["n7"],
                    "n_other": r["n_other"],
                    "other_z_census": other_census,
                    "total_abs_charge": r["total_abs_charge"],
                })

    # 4. Overall global certification extrema across all 2,388 state records
    all_recs = [r for db in loaded.values() for r in db.values()]
    unique_triples = {(r["N"], round(r["alpha"], 4), round(r["s"], 4)) for r in all_recs}
    abs_grads = [r["max_riem_grad"] for r in all_recs]
    rel_grads = [r["rel_riem_grad"] for r in all_recs]

    global_cert = {
        "total_states": len(all_recs),
        "unique_state_triples": len(unique_triples),
        "cross_survey_duplicate_records": len(all_recs) - len(unique_triples),
        "survey_counts": {k: len(v) for k, v in loaded.items()},
        "strict_local_min_passed": sum(1 for r in all_recs if r["strict_local_min"]),
        "exact_euler_passed": sum(
            1 for r in all_recs if r["net_topological_charge"] == 0 and r["n_delaunay_triangles"] == 2 * r["N"]
        ),
        "max_riemannian_grad": float(max(abs_grads)),
        "median_riemannian_grad": float(np.median(abs_grads)),
        "max_rel_riemannian_grad": float(max(rel_grads)),
        "median_rel_riemannian_grad": float(np.median(rel_grads)),
        "max_abs_zero_mode": float(max(abs(r["hessian_zero_mode"]) for r in all_recs)),
        "min_positive_eigenvalue": float(min(r["hessian_lambda_min"] for r in all_recs)),
    }

    c115_s1 = cont.get("1.1500_1.0000", {})
    digest = {
        "global_certification": global_cert,
        "kellogg_throat_screening_a1.15_s1.0": {
            "alpha": 1.15,
            "s": 1.0,
            "psi_shadow_cont": c115_s1.get("psi_shadow_cont"),
            "p_pi_over_p_0": c115_s1.get("p_pi_over_p_0"),
            "kkt_gap": c115_s1.get("kkt_gap"),
        },
        "alpha_c_table": alpha_c_table,
        "zero_defect_windows": zero_defect_windows,
        "magic_summary": magic_summary,
        "scaling_table": scaling_rows,
    }
    with open(os.path.join(res_dir, "paper_quantitative_digest.json"), "w") as f:
        json.dump(digest, f, indent=2)

    cert_summary = {
        "total_certified_configs": global_cert["total_states"],
        "unique_state_triples": global_cert["unique_state_triples"],
        "strict_local_min_count": global_cert["strict_local_min_passed"],
        "euler_zero_charge_count": global_cert["exact_euler_passed"],
        "median_riem_grad": global_cert["median_riemannian_grad"],
        "worst_riem_grad": global_cert["max_riemannian_grad"],
        "median_rel_riem_grad": global_cert["median_rel_riemannian_grad"],
        "worst_rel_riem_grad": global_cert["max_rel_riemannian_grad"],
        "max_abs_zero_mode": global_cert["max_abs_zero_mode"],
        "min_lambda2_plus": global_cert["min_positive_eigenvalue"],
    }
    with open(os.path.join(res_dir, "certification_summary.json"), "w") as f:
        json.dump(cert_summary, f, indent=2)

    print("GLOBAL CERTIFICATION SUMMARY:", json.dumps(global_cert, indent=2))


if __name__ == "__main__":
    main()
