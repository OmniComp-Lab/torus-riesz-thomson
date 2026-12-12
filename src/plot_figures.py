#!/usr/bin/env python3
"""
plot_figures.py

Generates publication-grade APS Physical Review E figures (vector PDF + 300 DPI PNG)
at exact 1.0x LaTeX display widths (\textwidth = 7.14 in for figure*, \columnwidth = 3.44 in
for single-column figure) and synchronizes XYZ / summary archives.
"""

import json
import math
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import pack_remote_artifacts

# Publication typography settings (APS Physical Review style at 1.0x native figure scale)
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.6,
    "axes.labelsize": 8.8,
    "axes.titlesize": 8.8,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.2,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
    "axes.linewidth": 0.75,
})


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def torus_xyz(th, ph, alpha):
    rho = alpha + np.cos(th)
    return rho * np.cos(ph), rho * np.sin(ph), np.sin(th)


def _draw_zero_defect_cell_outlines(ax, alphas, y_idx, zero_mask, color="#003049", lw=1.6):
    """
    Draws exact closed rectilinear perimeter outlines around all cells where zero_mask[is_i, ia] is True.
    """
    nS, nA = zero_mask.shape
    a_arr = np.asarray(alphas, dtype=float)
    x_edges = np.empty(nA + 1, dtype=float)
    x_edges[1:-1] = 0.5 * (a_arr[:-1] + a_arr[1:])
    x_edges[0] = a_arr[0] - 0.5 * (a_arr[1] - a_arr[0])
    x_edges[-1] = a_arr[-1] + 0.5 * (a_arr[-1] - a_arr[-2])

    y_arr = np.asarray(y_idx, dtype=float)
    y_edges = np.empty(nS + 1, dtype=float)
    y_edges[1:-1] = 0.5 * (y_arr[:-1] + y_arr[1:])
    y_edges[0] = y_arr[0] - 0.5
    y_edges[-1] = y_arr[-1] + 0.5

    for i in range(nS):
        for j in range(nA):
            if not zero_mask[i, j]:
                continue
            x0, x1 = x_edges[j], x_edges[j + 1]
            y0, y1 = y_edges[i], y_edges[i + 1]
            if i == 0 or not zero_mask[i - 1, j]:
                ax.plot([x0, x1], [y0, y0], color=color, lw=lw, solid_capstyle="projecting", zorder=5)
            if i == nS - 1 or not zero_mask[i + 1, j]:
                ax.plot([x0, x1], [y1, y1], color=color, lw=lw, solid_capstyle="projecting", zorder=5)
            if j == 0 or not zero_mask[i, j - 1]:
                ax.plot([x0, x0], [y0, y1], color=color, lw=lw, solid_capstyle="projecting", zorder=5)
            if j == nA - 1 or not zero_mask[i, j + 1]:
                ax.plot([x1, x1], [y0, y1], color=color, lw=lw, solid_capstyle="projecting", zorder=5)


def plot_fig1_regimes_and_density(res_dir, fig_dir):
    """
    Fig 1 (full-width figure*, figsize=(7.12, 4.45)):
      (a)-(c) 3D torus global minimum configurations and conformal Delaunay coordination defects
              at N=120, alpha=1.45 for s = 0.25, 1.0, 6.0;
      (d) Folded poloidal density profiles p(|theta|) (rad^{-1}) vs. continuum (bins=12 for N=340);
      (e) Poloidal polarization <cos theta> across s in [0, 12] with explicit ticks [0, 1, 2, 6, 12].
    """
    exp1 = load_json(os.path.join(res_dir, "certified_exp1_phase2d.json"))
    exp3 = load_json(os.path.join(res_dir, "certified_exp3_scaling.json"))
    cont = load_json(os.path.join(res_dir, "continuum_predictions.json"))

    fig = plt.figure(figsize=(7.12, 4.45))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.08, 1.0], hspace=0.36, wspace=0.32)

    alpha_target = 1.45
    panels_3d = [
        (0, 0.25, r"(a) Sub-harmonic ($s=0.25$)"),
        (1, 1.00, r"(b) Coulomb ($s=1.0$)"),
        (2, 6.00, r"(c) Hypersingular ($s=6.0$)"),
    ]

    u_m = np.linspace(-np.pi, np.pi, 72)
    v_m = np.linspace(-np.pi, np.pi, 90)
    uu, vv = np.meshgrid(u_m, v_m)
    mx, my, mz = torus_xyz(uu, vv, alpha_target)

    for col, s_val, title_str in panels_3d:
        ax = fig.add_subplot(gs[0, col], projection="3d")
        key = f"N120_a{alpha_target:.4f}_s{s_val:.4f}"
        rec = exp1[key]
        N = rec["N"]
        coords = np.array(rec["coords"])
        th, ph = coords[:N], coords[N:]
        px, py, pz = torus_xyz(th, ph, alpha_target)
        z_coord = np.array(rec["coord_nums"])

        ax.plot_surface(
            mx, my, mz, color="#dce4ec", alpha=0.26, linewidth=0,
            antialiased=True, shade=True, rasterized=True
        )

        for z_val, col_hex, lbl, sz in [
            (6, "#2b5c8f", r"$z=6$", 14),
            (5, "#d62728", r"$z=5\;(+1)$", 28),
            (7, "#00a087", r"$z=7\;(-1)$", 28),
        ]:
            mask = z_coord == z_val
            if np.any(mask):
                ax.scatter(
                    px[mask], py[mask], pz[mask], c=col_hex, s=sz,
                    depthshade=True, edgecolors="k", linewidths=0.3, label=lbl
                )
        mask_other = (z_coord != 5) & (z_coord != 6) & (z_coord != 7)
        if np.any(mask_other):
            ax.scatter(
                px[mask_other], py[mask_other], pz[mask_other], c="#ff9f1c", s=30,
                edgecolors="k", linewidths=0.35, label=r"$z\notin\{5,6,7\}$"
            )

        lim = alpha_target + 1.02
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_zlim(-1.32, 1.32)
        ax.set_box_aspect((2 * lim, 2 * lim, 2.64))
        ax.view_init(elev=36, azim=35)
        ax.set_axis_off()
        sub_hdr = rf"$\psi_{{\mathrm{{gap}}}}={rec['psi_shadow']:.2f}$ rad, $(N_5,N_7)=({rec['n5']},{rec['n7']})$"
        ax.set_title(f"{title_str}\n{sub_hdr}", fontsize=8.0, pad=0)
        if col == 0:
            ax.legend(
                loc="lower left", bbox_to_anchor=(-0.12, -0.10),
                frameon=True, framealpha=0.92, fontsize=6.6, handletextpad=0.2, borderpad=0.25
            )

    # Panel (d): Folded poloidal density p(|theta|) (rad^{-1}) at alpha=1.4, N=340 with bins=12
    ax_d = fig.add_subplot(gs[1, :2])
    a_sc = 1.4
    colors_s = {0.0: "#c1121f", 0.5: "#e76f51", 1.0: "#2a9d8f", 2.0: "#457b9d", 6.0: "#1d3557"}
    for s_val, ls in [(0.0, "-"), (0.5, "--"), (1.0, "-."), (6.0, ":")]:
        ck = f"{a_sc:.4f}_{s_val:.4f}"
        if ck in cont and "theta_grid" in cont[ck]:
            tg = np.array(cont[ck]["theta_grid"])
            wt = np.array(cont[ck]["weights"])
            dth = np.pi / len(tg)
            dens = wt / dth
            psi_c = cont[ck]["psi_shadow_cont"]
            if psi_c > 1e-6:
                nz = np.where(wt > 0)[0]
                cut = max(1, int(nz[-1]) - 1)
                x_edge = (np.pi - psi_c) / np.pi
                x_plot = np.concatenate([tg[:cut] / np.pi, [x_edge, x_edge, 1.0]])
                y_plot = np.concatenate([dens[:cut], [dens[cut - 1] if s_val == 0.0 else 0.0, 0.0, 0.0]])
            else:
                x_plot = tg / np.pi
                y_plot = dens
            lbl_c = rf"Cont. $s={s_val:g}$" if s_val < 2 else r"Area-uniform ($s\geq 2$)"
            ax_d.plot(x_plot, y_plot, linestyle=ls, color=colors_s[s_val], lw=1.5, label=lbl_c)

        ek = f"N340_a{a_sc:.4f}_s{s_val:.4f}"
        if ek in exp3:
            rec3 = exp3[ek]
            N3 = rec3["N"]
            th3 = np.abs((np.array(rec3["coords"][:N3]) + np.pi) % (2.0 * np.pi) - np.pi)
            hist, edges = np.histogram(th3, bins=12, range=(0.0, np.pi), density=True)
            centers = 0.5 * (edges[:-1] + edges[1:])
            ax_d.scatter(
                centers / np.pi, hist, color=colors_s[s_val], s=18,
                marker="o", alpha=0.88, edgecolors="k", linewidths=0.25, zorder=4
            )

    ax_d.set_xlabel(r"Normalized poloidal angle $|\theta| / \pi$ ($0$: outer $K>0$, $1$: inner $K<0$)")
    ax_d.set_ylabel(r"Folded density $p(|\theta|)$ ($\mathrm{rad}^{-1}$)")
    ax_d.set_title(r"(d) Poloidal density vs. continuum ($\alpha=1.4$; markers: $N=340$)", fontsize=8.5)
    ax_d.set_xlim(0.0, 1.0)
    ax_d.set_ylim(-0.04, 1.18)
    ax_d.grid(True, linestyle=":", alpha=0.45)
    ax_d.legend(ncol=2, frameon=True, loc="upper right", fontsize=6.9)

    # Panel (e): Continuum <cos theta> across s in [0, 12] with explicit [0, 1, 2, 6, 12] ticks
    ax_e = fig.add_subplot(gs[1, 2])
    s_grid = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0, 12.0]
    handles_e = []
    for a_show, col_a in [(1.25, "#d62828"), (1.75, "#0077b6"), (2.75, "#2a9d8f")]:
        c_vals = [cont[f"{a_show:.4f}_{sv:.4f}"]["cos_theta_cont"] for sv in s_grid]
        g_vals = [exp1[f"N120_a{a_show:.4f}_s{sv:.4f}"]["cos_theta_mean"] for sv in s_grid]
        (ln_c,) = ax_e.plot(s_grid, c_vals, "-", color=col_a, lw=1.3, label=rf"$\alpha={a_show}$")
        ax_e.plot(s_grid, g_vals, "o", color=col_a, ms=2.8, alpha=0.85)
        ax_e.axhline(1.0 / (2.0 * a_show), color=col_a, ls=":", lw=0.8, alpha=0.6)
        handles_e.append(ln_c)

    handles_e.extend([
        Line2D([0], [0], color="#444444", lw=1.2, ls="-", label=r"Continuum"),
        Line2D([0], [0], color="#444444", marker="o", ls="none", ms=2.8, label=r"$N=120$"),
        Line2D([0], [0], color="#444444", lw=0.9, ls=":", label=r"$(2\alpha)^{-1}$"),
    ])

    ax_e.axvline(1.0, color="gray", ls="--", lw=0.85)
    ax_e.axvline(2.0, color="k", ls="--", lw=0.95)
    ax_e.set_xscale("symlog", linthresh=2.0)
    ax_e.set_xticks([0, 1, 2, 6, 12])
    ax_e.set_xticklabels(["0", "1", "2", "6", "12"])
    ax_e.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax_e.set_ylim(0.14, 1.13)
    ax_e.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax_e.set_xlabel(r"Riesz exponent $s$")
    ax_e.set_ylabel(r"Polarization $\langle \cos\theta \rangle$")
    ax_e.set_title(r"(e) Crossovers at $s=1, 2$", fontsize=8.5)
    ax_e.grid(True, linestyle=":", alpha=0.45)
    ax_e.legend(
        handles=handles_e, loc="upper right", ncol=2, fontsize=5.6,
        columnspacing=0.55, handlelength=1.1, handletextpad=0.25, borderpad=0.22, framealpha=0.92
    )

    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(fig_dir, f"fig1_regimes_and_density.{ext}"))
    plt.close(fig)


def plot_fig2_master_phase_diagrams(res_dir, fig_dir):
    """
    Fig 2 (full-width figure*, figsize=(7.12, 5.15)):
      (a) Inner shadow half-angle psi_gap(alpha, s) at N=120 and exact BHS continuum contours;
      (b) Nonlocal polarization excess <cos theta>_N - 1/(2*alpha) at N=120;
      (c) Total defect charge sum_i |6 - z_i| at N=120 with exact cell-edge outlines around N_def = 0;
      (d) Linear-s plot showing both zero-defect (alpha, s) windows and onset alpha_c(N, s).
    """
    exp1 = load_json(os.path.join(res_dir, "certified_exp1_phase2d.json"))
    cont = load_json(os.path.join(res_dir, "continuum_predictions.json"))

    alphas = sorted(set(rec["alpha"] for rec in exp1.values() if rec["N"] == 120))
    s_vals = sorted(set(rec["s"] for rec in exp1.values() if rec["N"] == 120))

    nA, nS = len(alphas), len(s_vals)
    psi_mat = np.zeros((nS, nA))
    psi_cont_mat = np.zeros((nS, nA))
    pol_mat = np.zeros((nS, nA))
    def_mat = np.zeros((nS, nA))

    for is_i, sv in enumerate(s_vals):
        for ia, av in enumerate(alphas):
            rec = exp1[f"N120_a{av:.4f}_s{sv:.4f}"]
            psi_mat[is_i, ia] = rec["psi_shadow"]
            psi_cont_mat[is_i, ia] = cont[f"{av:.4f}_{sv:.4f}"]["psi_shadow_cont"]
            pol_mat[is_i, ia] = rec["cos_theta_mean"] - 1.0 / (2.0 * av)
            def_mat[is_i, ia] = rec["total_abs_charge"]

    fig, axes = plt.subplots(2, 2, figsize=(7.12, 5.15), constrained_layout=True)
    y_idx = np.arange(nS)
    y_labels = [f"{sv:g}" for sv in s_vals]

    # Panel (a): Inner shadow half-angle
    ax = axes[0, 0]
    im0 = ax.pcolormesh(alphas, y_idx, psi_mat, shading="nearest", cmap="magma")
    s1_idx = s_vals.index(1.0)
    ax.axhline(s1_idx, color="white", ls=":", lw=0.9, alpha=0.8)
    cs = ax.contour(
        alphas, y_idx, psi_cont_mat, levels=[0.05, 0.5, 1.0],
        colors="cyan", linewidths=[1.3, 1.0, 1.0], linestyles=["--", ":", ":"]
    )
    ax.clabel(
        cs, fmt={0.05: "0.05", 0.5: "0.5", 1.0: "1.0"},
        inline=True, inline_spacing=2, fontsize=6.2,
        manual=[(3.45, 2.95), (2.45, 3.0), (1.65, 2.65)]
    )
    ax.set_yticks(y_idx[::2])
    ax.set_yticklabels(y_labels[::2])
    ax.set_yticks(y_idx[1::2], minor=True)
    ax.set_xlabel(r"Torus aspect ratio $\alpha = R/r$")
    ax.set_ylabel(r"Riesz exponent $s$")
    ax.set_title(r"(a) Inner shadow $\psi_{\mathrm{gap}}$ (rad, $N=120$)")
    plt.colorbar(im0, ax=ax, pad=0.02)

    # Panel (b): Excess nonlocal polarization
    ax = axes[0, 1]
    im1 = ax.pcolormesh(alphas, y_idx, np.maximum(pol_mat, -0.02), shading="nearest", cmap="viridis")
    s2_idx = s_vals.index(2.0)
    ax.axhline(s2_idx, color="white", ls="--", lw=1.2, label=r"$s_{c,2}=2$")
    ax.axhline(s1_idx, color="#ffb703", ls=":", lw=1.2, label=r"$s_{c,1}=1$")
    ax.set_yticks(y_idx[::2])
    ax.set_yticklabels(y_labels[::2])
    ax.set_yticks(y_idx[1::2], minor=True)
    ax.set_xlabel(r"Torus aspect ratio $\alpha = R/r$")
    ax.set_ylabel(r"Riesz exponent $s$")
    ax.set_title(r"(b) Polarization excess $\langle\cos\theta\rangle_N - (2\alpha)^{-1}$")
    ax.legend(loc="upper right", frameon=True, facecolor="#222222", labelcolor="white", fontsize=6.8)
    plt.colorbar(im1, ax=ax, pad=0.02)

    # Panel (c): Total topological defect charge sum |6 - z_i| with exact cell-edge outlines
    ax = axes[1, 0]
    im2 = ax.pcolormesh(alphas, y_idx, def_mat, shading="nearest", cmap="YlOrRd")
    _draw_zero_defect_cell_outlines(ax, alphas, y_idx, def_mat == 0, color="#003049", lw=1.5)
    ax.set_xlim(alphas[0] - 0.05, alphas[-1] + 0.05)
    ax.set_ylim(-0.5, nS - 0.5)
    ax.set_yticks(y_idx[::2])
    ax.set_yticklabels(y_labels[::2])
    ax.set_yticks(y_idx[1::2], minor=True)
    ax.set_xlabel(r"Torus aspect ratio $\alpha = R/r$")
    ax.set_ylabel(r"Riesz exponent $s$")
    ax.set_title(r"(c) Defect charge $\sum_i |6 - z_i|$ ($N=120$)")
    plt.colorbar(im2, ax=ax, pad=0.02)

    # Panel (d): Linear y-axis showing ALL zero-defect (alpha, s) points + first-onset alpha_c(N, s)
    ax = axes[1, 1]
    specs = [
        (60, "#2a9d8f", "s", +0.035),
        (120, "#e63946", "o", 0.000),
        (180, "#1d3557", "^", -0.035),
    ]
    for N_g, col_n, mk, y_off in specs:
        a_list_n = sorted(set(rec["alpha"] for rec in exp1.values() if rec["N"] == N_g))
        s_list_n = sorted(set(rec["s"] for rec in exp1.values() if rec["N"] == N_g))
        ac_vals = []
        s_plot = []
        all_za = []
        all_zs = []
        for sv in s_list_n:
            zero_alphas = [av for av in a_list_n if exp1[f"N{N_g}_a{av:.4f}_s{sv:.4f}"]["total_abs_charge"] == 0]
            if zero_alphas:
                ac_vals.append(min(zero_alphas))
                s_plot.append(sv + y_off)
                for za in zero_alphas:
                    all_za.append(za)
                    all_zs.append(sv + y_off)
        ax.scatter(all_za, all_zs, s=13, marker=mk, facecolors="none", edgecolors=col_n, linewidths=0.85, alpha=0.85, zorder=3)
        ax.plot(
            ac_vals, s_plot, f"-{mk}", color=col_n, lw=1.4, ms=4.5, zorder=4,
            label=rf"$N={N_g}$ ($\alpha_c$ / windows)"
        )

    ax.axhline(1.0, color="gray", ls=":", lw=0.95, label=r"$s_{c,1}=1$")
    ax.axhline(2.0, color="k", ls="--", lw=0.95, label=r"$s_{c,2}=2$")
    ax.set_xlim(1.05, 3.95)
    ax.set_ylim(-0.12, 2.15)
    ax.set_yticks([0.0, 0.25, 0.5, 1.0, 1.5, 2.0])
    ax.set_yticklabels(["0", "0.25", "0.5", "1.0", "1.5", "2.0"])
    ax.set_xlabel(r"Torus aspect ratio $\alpha = R/r$")
    ax.set_ylabel(r"Riesz exponent $s$")
    ax.set_title(r"(d) Zero-defect windows and onset $\alpha_c(N, s)$")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="center right", fontsize=6.6, ncol=1, framealpha=0.92)

    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(fig_dir, f"fig2_master_phase_diagrams.{ext}"))
    plt.close(fig)


def plot_fig3_magic_numbers(res_dir, fig_dir):
    """
    Fig 3 (native single-column width figsize=(3.44, 5.25) so 1.0x scale in \columnwidth):
      Magic numbers, second-difference stability, and commensurability locking (N = 20..125).
    """
    exp2a = load_json(os.path.join(res_dir, "certified_exp2a_magicN.json"))
    fig, axes = plt.subplots(3, 1, figsize=(3.44, 5.25), sharex=True, constrained_layout=True)

    N_vals = list(range(20, 126))
    N_inner = list(range(21, 125))

    # Panel (a): Normalized second energy difference tilde\Delta_2 E(N) at alpha=2.0
    ax = axes[0]
    for s_val, col, lbl in [(1.0, "#0077b6", r"$s=1.0$"), (6.0, "#d62828", r"$s=6.0$")]:
        E_arr = np.array([exp2a[f"N{n}_a2.0000_s{s_val:.4f}"]["energy"] for n in N_vals])
        d2 = E_arr[2:] + E_arr[:-2] - 2.0 * E_arr[1:-1]
        norm_scale = np.abs(E_arr[1:-1]) / (np.array(N_inner, dtype=float) ** 2)
        d2_norm = d2 / norm_scale
        ax.plot(N_inner, d2_norm, "-o", color=col, ms=1.8, lw=0.85, label=lbl)

        if s_val == 6.0:
            top_peaks = np.argsort(d2_norm)[::-1][:7]
            for pk in top_peaks:
                n_pk = N_inner[pk]
                dx = -4 if n_pk == 106 else (4 if n_pk == 111 else (-5 if n_pk == 124 else (-2 if n_pk == 103 else 0)))
                ax.annotate(
                    f"{n_pk}", (n_pk, d2_norm[pk]),
                    textcoords="offset points", xytext=(dx, 3),
                    ha="center", fontsize=6.4, color=col, fontweight="normal"
                )

    ax.axhline(0.0, color="gray", ls=":", lw=0.7)
    ax.set_ylim(-28, 108)
    ax.set_ylabel(r"$\tilde\Delta_2 E(N)$")
    ax.set_title(r"(a) Magic-number stability ($\alpha=2.0$)", fontsize=8.3)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="upper left", ncol=2, fontsize=6.8)

    # Panel (b): Even-ring parity locking at alpha=2.0
    ax = axes[1]
    for s_val, col, mk, offset in [
        (0.0, "#c1121f", "D", 0.0),
        (0.5, "#f4a261", "^", 0.3),
        (6.0, "#1d3557", "o", -0.3),
    ]:
        q_tot = np.array([exp2a[f"N{n}_a2.0000_s{s_val:.4f}"]["total_abs_charge"] for n in N_vals], dtype=float)
        ax.plot(N_vals, q_tot + offset, f"-{mk}", color=col, ms=1.8, lw=0.8, alpha=0.9, label=rf"$s={s_val:g}$")

    ax.set_ylim(-4, 86)
    ax.set_ylabel(r"$\sum_i |6 - z_i|$")
    ax.set_title(r"(b) Even-ring parity locking ($\alpha=2.0$)", fontsize=8.3)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="upper left", ncol=3, fontsize=6.6, columnspacing=0.8)

    # Panel (c): Fat torus (alpha=1.35, s=6.0) vs. moderate torus (alpha=2.0, s=6.0)
    ax = axes[2]
    for a_val, col, lbl in [(1.35, "#e63946", r"$\alpha=1.35$"), (2.0, "#457b9d", r"$\alpha=2.0$")]:
        q_tot = [exp2a[f"N{n}_a{a_val:.4f}_s6.0000"]["total_abs_charge"] for n in N_vals]
        ax.plot(N_vals, q_tot, "-o", color=col, ms=1.8, lw=0.85, label=lbl)

    ax.set_xlabel(r"Particle number $N$")
    ax.set_ylabel(r"$\sum_i |6 - z_i|$")
    ax.set_title("(c) Curvature 5\u20137 scars ($s=6.0$)", fontsize=8.3)
    ax.set_xlim(19, 126)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", ncol=2, fontsize=6.8)

    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(fig_dir, f"fig3_magic_numbers.{ext}"))
    plt.close(fig)


def plot_fig4_continuation_softmodes(res_dir, fig_dir):
    """
    Fig 4 (full-width figure*, figsize=(7.12, 4.60)):
      High-resolution continuation along aspect ratio alpha in [1.10, 4.30] (delta_alpha = 0.05),
      using unified lambda_2^+ notation and sentence-case subplot headers.
    """
    exp2b = load_json(os.path.join(res_dir, "certified_exp2b_alphacurves.json"))
    alphas = sorted(set(rec["alpha"] for rec in exp2b.values()))

    fig, axes = plt.subplots(2, 2, figsize=(7.12, 4.60), sharex=True, constrained_layout=True)

    for N_val, col in [(60, "#2a9d8f"), (96, "#e76f51"), (120, "#1d3557")]:
        q_arr = [exp2b[f"N{N_val}_a{a:.4f}_s6.0000"]["total_abs_charge"] for a in alphas]
        lmin_arr = [exp2b[f"N{N_val}_a{a:.4f}_s6.0000"]["hessian_lambda_min"] / float(N_val) for a in alphas]
        axes[0, 0].plot(alphas, q_arr, "-o", color=col, ms=2.1, lw=1.05, label=f"$N={N_val}$")
        axes[1, 0].plot(alphas, lmin_arr, "-o", color=col, ms=2.1, lw=1.05, label=f"$N={N_val}$")

    axes[0, 0].set_ylim(14.5, 46.5)
    axes[0, 0].set_ylabel(r"Defect charge $\sum_i |6 - z_i|$")
    axes[0, 0].set_title(r"(a) Curvature dipoles and tubular jumps ($s=6.0$)")
    axes[0, 0].grid(True, linestyle=":", alpha=0.45)
    axes[0, 0].legend(loc="upper left", ncol=3, fontsize=6.8)

    axes[1, 0].set_yscale("log")
    axes[1, 0].set_xlabel(r"Torus aspect ratio $\alpha = R/r$")
    axes[1, 0].set_ylabel(r"Scaled stiffness $\lambda_2^+ / N$")
    axes[1, 0].set_title(r"(c) Acoustic shear soft-mode spectrum ($s=6.0$)")
    axes[1, 0].grid(True, linestyle=":", alpha=0.45)

    for s_val, col, lbl in [
        (0.5, "#d62828", r"$s=0.5$"),
        (1.0, "#0077b6", r"$s=1.0$"),
        (6.0, "#1d3557", r"$s=6.0$"),
    ]:
        psi_arr = [exp2b[f"N120_a{a:.4f}_s{s_val:.4f}"]["psi_shadow"] for a in alphas]
        lmin_arr = [
            exp2b[f"N120_a{a:.4f}_s{s_val:.4f}"]["hessian_lambda_min"]
            / max(1e-6, abs(exp2b[f"N120_a{a:.4f}_s{s_val:.4f}"]["energy"]) / 120.0)
            for a in alphas
        ]
        axes[0, 1].plot(alphas, psi_arr, "-o", color=col, ms=2.1, lw=1.05, label=lbl)
        axes[1, 1].plot(alphas, lmin_arr, "-o", color=col, ms=2.1, lw=1.05, label=lbl)

    axes[0, 1].set_ylim(-0.08, 2.25)
    axes[0, 1].set_ylabel(r"Inner shadow $\psi_{\mathrm{gap}}$ (rad)")
    axes[0, 1].set_title(r"(b) Shadow decay vs. aspect ratio ($N=120$)")
    axes[0, 1].grid(True, linestyle=":", alpha=0.45)
    axes[0, 1].legend(loc="upper right", ncol=3, fontsize=6.8)

    axes[1, 1].set_yscale("log")
    axes[1, 1].set_xlabel(r"Torus aspect ratio $\alpha = R/r$")
    axes[1, 1].set_ylabel(r"Dimensionless stiffness $\lambda_2^+ / (|E_s|/N)$")
    axes[1, 1].set_title(r"(d) Normalized Riemannian Hessian gap ($N=120$)")
    axes[1, 1].grid(True, linestyle=":", alpha=0.45)

    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(fig_dir, f"fig4_continuation_softmodes.{ext}"))
    plt.close(fig)


def plot_fig5_scaling(res_dir, fig_dir):
    """
    Fig 5 (full-width figure*, figsize=(7.12, 2.95)):
      Finite-size scaling up to N = 340 vs. Hardin-Saff and Poppy-Seed Bagel continuum limits.
    """
    exp3 = load_json(os.path.join(res_dir, "certified_exp3_scaling.json"))
    cont = load_json(os.path.join(res_dir, "continuum_predictions.json"))

    N_list = sorted(set(rec["N"] for rec in exp3.values()))
    inv_sqrtN = 1.0 / np.sqrt(np.array(N_list, dtype=float))

    fig, axes = plt.subplots(1, 2, figsize=(7.12, 2.95), constrained_layout=True)
    colors_s = {0.0: "#c1121f", 0.5: "#e76f51", 1.0: "#2a9d8f", 2.0: "#457b9d", 6.0: "#1d3557"}

    # Panel (a): <cos theta>_N vs. N^{-1/2} at alpha = 1.4
    ax = axes[0]
    a_val = 1.4
    for s_val in [0.0, 0.5, 1.0, 2.0, 6.0]:
        ys = [exp3[f"N{n}_a{a_val:.4f}_s{s_val:.4f}"]["cos_theta_mean"] for n in N_list]
        c_lim = cont[f"{a_val:.4f}_{s_val:.4f}"]["cos_theta_cont"]
        ax.plot(inv_sqrtN, ys, "-o", color=colors_s[s_val], ms=3.6, lw=1.2, label=rf"$s={s_val:g}$ ({c_lim:.3f})")
        ax.scatter([0.0], [c_lim], marker="*", s=65, color=colors_s[s_val], edgecolors="k", linewidths=0.45, zorder=5)

    ax.axhline(1.0 / (2.0 * a_val), color="k", ls=":", lw=0.9)
    ax.set_xlabel(r"$N^{-1/2}$ ($N = 36 \to 340$; $\star$: $N\to\infty$ continuum)")
    ax.set_ylabel(r"Order parameter $\langle \cos\theta \rangle_N$")
    ax.set_title(rf"(a) Convergence of $\langle\cos\theta\rangle_N$ ($\alpha={a_val}$)")
    ax.set_xlim(-0.010, max(inv_sqrtN) * 1.06)
    ax.set_ylim(0.32, 1.05)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="upper center", ncol=2, fontsize=6.5, columnspacing=0.8)

    # Panel (b): Inner shadow half-angle psi_gap(N) vs. N^{-1/2} at alpha = 1.4
    ax = axes[1]
    for s_val in [0.0, 0.5, 1.0, 2.0, 6.0]:
        psis = [exp3[f"N{n}_a{a_val:.4f}_s{s_val:.4f}"]["psi_shadow"] for n in N_list]
        p_lim = cont[f"{a_val:.4f}_{s_val:.4f}"]["psi_shadow_cont"]
        ax.plot(inv_sqrtN, psis, "-s", color=colors_s[s_val], ms=3.4, lw=1.2, label=rf"$s={s_val:g}$ ($\psi_{{\mathrm{{gap}}}}^\infty={p_lim:.2f}$)")
        ax.scatter([0.0], [p_lim], marker="*", s=65, color=colors_s[s_val], edgecolors="k", linewidths=0.45, zorder=5)

    lat_half = 0.5 * np.sqrt(4.0 * (np.pi ** 2) * a_val) * inv_sqrtN
    ax.plot(inv_sqrtN, lat_half, "--", color="gray", lw=0.9, label=r"$\frac{1}{2}a_{\mathrm{lat}}(N)$")
    ax.set_xlabel(r"$N^{-1/2}$ ($N = 36 \to 340$; $\star$: $N\to\infty$ continuum)")
    ax.set_ylabel(r"Inner shadow $\psi_{\mathrm{gap}}(N)$ (rad)")
    ax.set_title(rf"(b) Finite-size scaling of $\psi_{{\mathrm{{gap}}}}(N)$ ($\alpha={a_val}$)")
    ax.set_xlim(-0.010, max(inv_sqrtN) * 1.06)
    ax.set_ylim(-0.12, 3.28)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="upper center", ncol=2, fontsize=6.5, columnspacing=0.8)

    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(fig_dir, f"fig5_finite_size_scaling.{ext}"))
    plt.close(fig)


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    res_dir = os.path.join(base_dir, "results")
    fig_dir = os.path.join(base_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    plot_fig1_regimes_and_density(res_dir, fig_dir)
    plot_fig2_master_phase_diagrams(res_dir, fig_dir)
    plot_fig3_magic_numbers(res_dir, fig_dir)
    plot_fig4_continuation_softmodes(res_dir, fig_dir)
    plot_fig5_scaling(res_dir, fig_dir)
    pack_remote_artifacts.main()
    print("All 5 publication figures + synchronized archives generated successfully!")


if __name__ == "__main__":
    main()
