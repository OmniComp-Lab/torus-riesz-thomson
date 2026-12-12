// torus_riesz_opt.cu
// High-Precision GPU Global Optimizer for the Generalized Riesz-Thomson Problem
// on Embedded Tori T^2(alpha) in R^3.
//
// Geometry: r(theta, phi) = ((alpha + cos(theta))*cos(phi),
//                            (alpha + cos(theta))*sin(phi),
//                            sin(theta)),   alpha = R / r > 1.
// Pair potential:
//   s > 0 : V_s(r_ij) = 1 / ||r_i - r_j||^s
//   s == 0: V_0(r_ij) = -ln ||r_i - r_j||
//
// Architecture:
//   - Warp-cooperative double-precision L-BFGS (m = 7) per CUDA thread block
//   - Per-thread register/local storage of particle coordinates & L-BFGS history,
//     shared-memory broadcast of Cartesian coordinates (x, y, z, rho)
//   - Hermite Normal Form (HNF) exhaustive Bravais torus lattice seeding
//   - Multi-trajectory Island Cut-and-Splice + Worst-Particle Relocation +
//     Localized Patch/Angular Basin-Hopping
//   - Bidirectional parameter continuation driver in Python/CLI

#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <iomanip>

#define BLOCK_THREADS 128
#define MAX_N 448
#define MAX_K 4          // ceil(MAX_N / BLOCK_THREADS) = 4 (supports up to N = 512)
#define M_HIST 7         // L-BFGS history depth
#define TWO_PI 6.283185307179586476925286766559

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = call;                                                \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,   \
                    cudaGetErrorString(err));                                  \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

__device__ __forceinline__ double wrap_angle(double a) {
    a = fmod(a + M_PI, TWO_PI);
    if (a < 0.0) a += TWO_PI;
    return a - M_PI;
}

// Block-wide sum reduction in double precision
__device__ __forceinline__ double block_reduce_sum(double val, double* sh_red) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    if (lane == 0) sh_red[wid] = val;
    __syncthreads();

    double sum = (tid < (BLOCK_THREADS >> 5)) ? sh_red[lane] : 0.0;
    if (wid == 0) {
        #pragma unroll
        for (int offset = (BLOCK_THREADS >> 6); offset > 0; offset >>= 1) {
            sum += __shfl_down_sync(0xffffffff, sum, offset);
        }
        if (lane == 0) sh_red[0] = sum;
    }
    __syncthreads();
    return sh_red[0];
}

// Block-wide max reduction in double precision
__device__ __forceinline__ double block_reduce_max(double val, double* sh_red) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        double other = __shfl_down_sync(0xffffffff, val, offset);
        if (other > val) val = other;
    }
    if (lane == 0) sh_red[wid] = val;
    __syncthreads();

    double mx = (tid < (BLOCK_THREADS >> 5)) ? sh_red[lane] : 0.0;
    if (wid == 0) {
        #pragma unroll
        for (int offset = (BLOCK_THREADS >> 6); offset > 0; offset >>= 1) {
            double other = __shfl_down_sync(0xffffffff, mx, offset);
            if (other > mx) mx = other;
        }
        if (lane == 0) sh_red[0] = mx;
    }
    __syncthreads();
    return sh_red[0];
}

__device__ __forceinline__ void pair_kernel_eval(
    double r2, double s, int s_code, double& e_pair, double& c1
) {
    // Guard against coincident particles during wild trial steps
    if (r2 < 1e-24) r2 = 1e-24;
    switch (s_code) {
        case 0: { // s = 0: -0.5 * ln(r2)
            e_pair = -0.5 * log(r2);
            c1 = -1.0 / r2;
            break;
        }
        case 1: { // s = 1: r^{-1}
            double inv_r = rsqrt(r2);
            double inv_r2 = inv_r * inv_r;
            e_pair = inv_r;
            c1 = -inv_r * inv_r2;
            break;
        }
        case 2: { // s = 2: r^{-2}
            double inv_r2 = 1.0 / r2;
            e_pair = inv_r2;
            c1 = -2.0 * inv_r2 * inv_r2;
            break;
        }
        case 3: { // s = 3: r^{-3}
            double inv_r = rsqrt(r2);
            double inv_r2 = inv_r * inv_r;
            double inv_r3 = inv_r * inv_r2;
            e_pair = inv_r3;
            c1 = -3.0 * inv_r3 * inv_r2;
            break;
        }
        case 4: { // s = 4: r^{-4}
            double inv_r2 = 1.0 / r2;
            double inv_r4 = inv_r2 * inv_r2;
            e_pair = inv_r4;
            c1 = -4.0 * inv_r4 * inv_r2;
            break;
        }
        case 6: { // s = 6: r^{-6}
            double inv_r2 = 1.0 / r2;
            double inv_r4 = inv_r2 * inv_r2;
            double inv_r6 = inv_r4 * inv_r2;
            e_pair = inv_r6;
            c1 = -6.0 * inv_r6 * inv_r2;
            break;
        }
        case 8: { // s = 8: r^{-8}
            double inv_r2 = 1.0 / r2;
            double inv_r4 = inv_r2 * inv_r2;
            double inv_r8 = inv_r4 * inv_r4;
            e_pair = inv_r8;
            c1 = -8.0 * inv_r8 * inv_r2;
            break;
        }
        case 12: { // s = 12: r^{-12}
            double inv_r2 = 1.0 / r2;
            double inv_r4 = inv_r2 * inv_r2;
            double inv_r6 = inv_r4 * inv_r2;
            double inv_r12 = inv_r6 * inv_r6;
            e_pair = inv_r12;
            c1 = -12.0 * inv_r12 * inv_r2;
            break;
        }
        case 101: { // s = 0.25: r^{-1/4}
            double inv_r = rsqrt(r2);
            double inv_rhalf = sqrt(inv_r);
            double inv_rq = sqrt(inv_rhalf);
            e_pair = inv_rq;
            c1 = -0.25 * inv_rq * inv_r * inv_r;
            break;
        }
        case 102: { // s = 0.50: r^{-1/2}
            double inv_r = rsqrt(r2);
            double inv_rhalf = sqrt(inv_r);
            e_pair = inv_rhalf;
            c1 = -0.5 * inv_rhalf * inv_r * inv_r;
            break;
        }
        case 103: { // s = 0.75: r^{-3/4}
            double inv_r = rsqrt(r2);
            double inv_rhalf = sqrt(inv_r);
            double inv_rq = sqrt(inv_rhalf);
            double p = inv_rhalf * inv_rq;
            e_pair = p;
            c1 = -0.75 * p * inv_r * inv_r;
            break;
        }
        case 105: { // s = 1.25: r^{-5/4}
            double inv_r = rsqrt(r2);
            double inv_rq = sqrt(sqrt(inv_r));
            double p = inv_r * inv_rq;
            e_pair = p;
            c1 = -1.25 * p * inv_r * inv_r;
            break;
        }
        case 106: { // s = 1.50: r^{-3/2}
            double inv_r = rsqrt(r2);
            double p = inv_r * sqrt(inv_r);
            e_pair = p;
            c1 = -1.5 * p * inv_r * inv_r;
            break;
        }
        case 107: { // s = 1.75: r^{-7/4}
            double inv_r = rsqrt(r2);
            double inv_rhalf = sqrt(inv_r);
            double p = inv_r * inv_rhalf * sqrt(inv_rhalf);
            e_pair = p;
            c1 = -1.75 * p * inv_r * inv_r;
            break;
        }
        case 110: { // s = 2.50: r^{-5/2}
            double inv_r = rsqrt(r2);
            double inv_r2 = inv_r * inv_r;
            double p = inv_r2 * sqrt(inv_r);
            e_pair = p;
            c1 = -2.5 * p * inv_r2;
            break;
        }
        default: { // General real s > 0
            double p = exp(-0.5 * s * log(r2));
            e_pair = p;
            c1 = -s * p / r2;
            break;
        }
    }
}

// Evaluate total energy, coordinate gradient (g_th, g_ph), and max Riemannian force norm
__device__ double eval_energy_grad(
    int N, double alpha, double s, int s_code,
    const double q_th[MAX_K], const double q_ph[MAX_K],
    double g_th[MAX_K], double g_ph[MAX_K],
    double& max_riem_grad,
    double* sh_x, double* sh_y, double* sh_z, double* sh_red
) {
    int tid = threadIdx.x;
    double st[MAX_K], ct[MAX_K], sp[MAX_K], cp[MAX_K], rho[MAX_K];

    #pragma unroll
    for (int k = 0; k < MAX_K; ++k) {
        int i = tid + k * BLOCK_THREADS;
        if (i < N) {
            sincos(q_th[k], &st[k], &ct[k]);
            sincos(q_ph[k], &sp[k], &cp[k]);
            rho[k] = alpha + ct[k];
            sh_x[i] = rho[k] * cp[k];
            sh_y[i] = rho[k] * sp[k];
            sh_z[i] = st[k];
        }
    }
    __syncthreads();

    double e_loc = 0.0;
    double gmax_loc = 0.0;

    for (int k = 0; k < MAX_K; ++k) {
        int i = tid + k * BLOCK_THREADS;
        if (i < N) {
            double xi = sh_x[i];
            double yi = sh_y[i];
            double zi = sh_z[i];
            double fx = 0.0, fy = 0.0, fz = 0.0;
            double ei = 0.0;

            for (int j = 0; j < N; ++j) {
                if (j == i) continue;
                double dx = xi - sh_x[j];
                double dy = yi - sh_y[j];
                double dz = zi - sh_z[j];
                double r2 = dx * dx + dy * dy + dz * dz;
                double ep, c1;
                pair_kernel_eval(r2, s, s_code, ep, c1);
                ei += ep;
                fx += c1 * dx;
                fy += c1 * dy;
                fz += c1 * dz;
            }
            e_loc += 0.5 * ei;

            // Chain rule to (theta_i, phi_i)
            double g_t = fx * (-st[k] * cp[k]) + fy * (-st[k] * sp[k]) + fz * ct[k];
            double f_ephi = fx * (-sp[k]) + fy * cp[k];
            double g_p = rho[k] * f_ephi;

            g_th[k] = g_t;
            g_ph[k] = g_p;

            // Exact Riemannian tangent gradient norm on T^2
            double rg = sqrt(g_t * g_t + f_ephi * f_ephi);
            if (rg > gmax_loc) gmax_loc = rg;
        } else {
            g_th[k] = 0.0;
            g_ph[k] = 0.0;
        }
    }
    __syncthreads();

    double E_tot = block_reduce_sum(e_loc, sh_red);
    max_riem_grad = block_reduce_max(gmax_loc, sh_red);
    return E_tot;
}

// Block-cooperative L-BFGS local relaxation in double precision
__device__ double lbfgs_relax(
    int N, double alpha, double s, int s_code,
    int max_iters, double grad_tol,
    double q_th[MAX_K], double q_ph[MAX_K],
    double& out_riem_grad,
    double* sh_x, double* sh_y, double* sh_z, double* sh_red
) {
    double g_th[MAX_K], g_ph[MAX_K];
    double d_th[MAX_K], d_ph[MAX_K];
    double q_try_th[MAX_K], q_try_ph[MAX_K];
    double g_try_th[MAX_K], g_try_ph[MAX_K];

    // Circular L-BFGS history buffers per thread
    double s_th[M_HIST][MAX_K], s_ph[M_HIST][MAX_K];
    double y_th[M_HIST][MAX_K], y_ph[M_HIST][MAX_K];
    __shared__ double sh_rho_hist[M_HIST];
    __shared__ double sh_alpha_hist[M_HIST];

    int tid = threadIdx.x;
    double max_rg = 0.0;
    double E = eval_energy_grad(N, alpha, s, s_code, q_th, q_ph, g_th, g_ph,
                                max_rg, sh_x, sh_y, sh_z, sh_red);

    int hist_count = 0;
    int hist_head = 0; // index of oldest or next slot

    for (int iter = 0; iter < max_iters; ++iter) {
        if (max_rg < grad_tol) break;

        // Two-loop L-BFGS recursion: q_vec <- g
        #pragma unroll
        for (int k = 0; k < MAX_K; ++k) {
            d_th[k] = g_th[k];
            d_ph[k] = g_ph[k];
        }

        // Backward loop from newest to oldest
        for (int h = hist_count - 1; h >= 0; --h) {
            int slot = (hist_head + h) % M_HIST;
            double dot_loc = 0.0;
            #pragma unroll
            for (int k = 0; k < MAX_K; ++k) {
                dot_loc += s_th[slot][k] * d_th[k] + s_ph[slot][k] * d_ph[k];
            }
            double a_h = sh_rho_hist[slot] * block_reduce_sum(dot_loc, sh_red);
            if (tid == 0) sh_alpha_hist[slot] = a_h;
            __syncthreads();
            #pragma unroll
            for (int k = 0; k < MAX_K; ++k) {
                d_th[k] -= a_h * y_th[slot][k];
                d_ph[k] -= a_h * y_ph[slot][k];
            }
        }

        // Initial Hessian scaling gamma = (s^T y) / (y^T y) from most recent pair
        double gamma = 1.0;
        if (hist_count > 0) {
            int newest = (hist_head + hist_count - 1) % M_HIST;
            double yy_loc = 0.0;
            #pragma unroll
            for (int k = 0; k < MAX_K; ++k) {
                yy_loc += y_th[newest][k] * y_th[newest][k] + y_ph[newest][k] * y_ph[newest][k];
            }
            double yy = block_reduce_sum(yy_loc, sh_red);
            double sy = 1.0 / sh_rho_hist[newest];
            if (yy > 1e-30) gamma = sy / yy;
        } else {
            // Steepest descent initial step scaled safely
            double gn_loc = 0.0;
            #pragma unroll
            for (int k = 0; k < MAX_K; ++k) {
                gn_loc = fmax(gn_loc, fabs(g_th[k]));
                gn_loc = fmax(gn_loc, fabs(g_ph[k]));
            }
            double gn = block_reduce_max(gn_loc, sh_red);
            gamma = (gn > 1e-12) ? (0.05 / gn) : 1.0;
        }

        #pragma unroll
        for (int k = 0; k < MAX_K; ++k) {
            d_th[k] *= gamma;
            d_ph[k] *= gamma;
        }

        // Forward loop from oldest to newest
        for (int h = 0; h < hist_count; ++h) {
            int slot = (hist_head + h) % M_HIST;
            double dot_loc = 0.0;
            #pragma unroll
            for (int k = 0; k < MAX_K; ++k) {
                dot_loc += y_th[slot][k] * d_th[k] + y_ph[slot][k] * d_ph[k];
            }
            double beta = sh_rho_hist[slot] * block_reduce_sum(dot_loc, sh_red);
            double diff = sh_alpha_hist[slot] - beta;
            #pragma unroll
            for (int k = 0; k < MAX_K; ++k) {
                d_th[k] += diff * s_th[slot][k];
                d_ph[k] += diff * s_ph[slot][k];
            }
        }

        // Descent direction is -d
        double dg_loc = 0.0;
        double dmax_loc = 0.0;
        #pragma unroll
        for (int k = 0; k < MAX_K; ++k) {
            d_th[k] = -d_th[k];
            d_ph[k] = -d_ph[k];
            dg_loc += d_th[k] * g_th[k] + d_ph[k] * g_ph[k];
            dmax_loc = fmax(dmax_loc, fabs(d_th[k]));
            dmax_loc = fmax(dmax_loc, fabs(d_ph[k]));
        }
        double dg = block_reduce_sum(dg_loc, sh_red);
        double dmax = block_reduce_max(dmax_loc, sh_red);

        // Reset history if not a descent direction
        if (dg >= 0.0 || !isfinite(dg)) {
            hist_count = 0;
            hist_head = 0;
            double gn_loc = 0.0;
            #pragma unroll
            for (int k = 0; k < MAX_K; ++k) {
                gn_loc = fmax(gn_loc, fabs(g_th[k]));
                gn_loc = fmax(gn_loc, fabs(g_ph[k]));
            }
            double gn = block_reduce_max(gn_loc, sh_red);
            double scale = (gn > 1e-12) ? (0.02 / gn) : 1.0;
            dg_loc = 0.0;
            dmax_loc = 0.0;
            #pragma unroll
            for (int k = 0; k < MAX_K; ++k) {
                d_th[k] = -scale * g_th[k];
                d_ph[k] = -scale * g_ph[k];
                dg_loc += d_th[k] * g_th[k] + d_ph[k] * g_ph[k];
                dmax_loc = fmax(dmax_loc, fabs(d_th[k]));
                dmax_loc = fmax(dmax_loc, fabs(d_ph[k]));
            }
            dg = block_reduce_sum(dg_loc, sh_red);
            dmax = block_reduce_max(dmax_loc, sh_red);
        }

        // Trust-region cap on max angular displacement (0.35 rad)
        double step = 1.0;
        if (dmax > 0.35) {
            step = 0.35 / dmax;
        }

        // Backtracking Armijo + curvature-aware line search
        bool accepted = false;
        double E_try = E;
        double rg_try = max_rg;

        for (int ls = 0; ls < 22; ++ls) {
            #pragma unroll
            for (int k = 0; k < MAX_K; ++k) {
                int i = tid + k * BLOCK_THREADS;
                if (i < N) {
                    q_try_th[k] = q_th[k] + step * d_th[k];
                    q_try_ph[k] = q_ph[k] + step * d_ph[k];
                } else {
                    q_try_th[k] = 0.0;
                    q_try_ph[k] = 0.0;
                }
            }
            E_try = eval_energy_grad(N, alpha, s, s_code, q_try_th, q_try_ph,
                                     g_try_th, g_try_ph, rg_try, sh_x, sh_y, sh_z, sh_red);

            // Standard Armijo + near-machine-precision tolerance
            if (isfinite(E_try) && (E_try <= E + 1e-4 * step * dg || (fabs(E_try - E) <= 1e-14 * (1.0 + fabs(E)) && rg_try < max_rg))) {
                accepted = true;
                break;
            }
            step *= 0.5;
        }

        if (!accepted) {
            // If line search failed and we had history, flush L-BFGS history and retry steepest descent once
            if (hist_count > 0) {
                hist_count = 0;
                hist_head = 0;
                continue;
            } else {
                break; // Converged to floating-point floor
            }
        }

        // Compute s_vec and y_vec
        double sy_loc = 0.0;
        double s_norm_loc = 0.0;
        int slot;
        if (hist_count < M_HIST) {
            slot = (hist_head + hist_count) % M_HIST;
        } else {
            slot = hist_head;
        }

        double tmp_sth[MAX_K], tmp_sph[MAX_K], tmp_yth[MAX_K], tmp_yph[MAX_K];
        #pragma unroll
        for (int k = 0; k < MAX_K; ++k) {
            int i = tid + k * BLOCK_THREADS;
            if (i < N) {
                tmp_sth[k] = step * d_th[k];
                tmp_sph[k] = step * d_ph[k];
                tmp_yth[k] = g_try_th[k] - g_th[k];
                tmp_yph[k] = g_try_ph[k] - g_ph[k];
                sy_loc += tmp_sth[k] * tmp_yth[k] + tmp_sph[k] * tmp_yph[k];
                s_norm_loc = fmax(s_norm_loc, fabs(tmp_sth[k]));
                s_norm_loc = fmax(s_norm_loc, fabs(tmp_sph[k]));

                q_th[k] = wrap_angle(q_try_th[k]);
                q_ph[k] = wrap_angle(q_try_ph[k]);
                g_th[k] = g_try_th[k];
                g_ph[k] = g_try_ph[k];
            } else {
                tmp_sth[k] = 0.0; tmp_sph[k] = 0.0;
                tmp_yth[k] = 0.0; tmp_yph[k] = 0.0;
            }
        }

        double sy = block_reduce_sum(sy_loc, sh_red);
        double snorm = block_reduce_max(s_norm_loc, sh_red);
        E = E_try;
        max_rg = rg_try;

        if (sy > 1e-28) {
            if (hist_count == M_HIST) {
                hist_head = (hist_head + 1) % M_HIST;
            } else {
                hist_count++;
            }
            if (tid == 0) sh_rho_hist[slot] = 1.0 / sy;
            #pragma unroll
            for (int k = 0; k < MAX_K; ++k) {
                s_th[slot][k] = tmp_sth[k];
                s_ph[slot][k] = tmp_sph[k];
                y_th[slot][k] = tmp_yth[k];
                y_ph[slot][k] = tmp_yph[k];
            }
            __syncthreads();
        }

        if (snorm < 1e-15 && max_rg < 1e-11) break;
    }

    out_riem_grad = max_rg;
    return E;
}

// Batch relaxation kernel: relaxes M_configs initial configurations in parallel (1 block per config)
__global__ void kernel_batch_relax(
    int N, int M_configs, double alpha, double s, int s_code,
    int max_iters, double grad_tol,
    double* d_coords,     // [M_configs * 2 * N]: theta_0..N-1, phi_0..N-1
    double* d_energies,   // [M_configs]
    double* d_grad_norms  // [M_configs]
) {
    int cid = blockIdx.x;
    if (cid >= M_configs) return;

    __shared__ double sh_x[MAX_N];
    __shared__ double sh_y[MAX_N];
    __shared__ double sh_z[MAX_N];
    __shared__ double sh_red[32];

    int tid = threadIdx.x;
    double q_th[MAX_K], q_ph[MAX_K];
    double* base = d_coords + (size_t)cid * 2 * N;

    #pragma unroll
    for (int k = 0; k < MAX_K; ++k) {
        int i = tid + k * BLOCK_THREADS;
        if (i < N) {
            q_th[k] = base[i];
            q_ph[k] = base[N + i];
        } else {
            q_th[k] = 0.0;
            q_ph[k] = 0.0;
        }
    }
    __syncthreads();

    double rg = 0.0;
    double E = lbfgs_relax(N, alpha, s, s_code, max_iters, grad_tol,
                           q_th, q_ph, rg, sh_x, sh_y, sh_z, sh_red);

    #pragma unroll
    for (int k = 0; k < MAX_K; ++k) {
        int i = tid + k * BLOCK_THREADS;
        if (i < N) {
            base[i] = q_th[k];
            base[N + i] = q_ph[k];
        }
    }
    if (tid == 0) {
        d_energies[cid] = E;
        d_grad_norms[cid] = rg;
    }
}

// Basin-Hopping kernel: each block runs `n_hops` steps of Basin-Hopping starting from its seed,
// combining localized patch kicks, worst-particle relocation, and angular moves!
__global__ void kernel_basin_hopping(
    int N, int M_walkers, double alpha, double s, int s_code,
    int n_hops, int relax_iters, int polish_iters,
    double step_amp, double kT, unsigned long long rng_seed,
    double* d_coords,      // in: initial seed, out: best configuration per walker
    double* d_best_energy, // out: best energy per walker
    double* d_best_grad    // out: Riemannian grad norm of polished best
) {
    int wid = blockIdx.x;
    if (wid >= M_walkers) return;

    __shared__ double sh_x[MAX_N];
    __shared__ double sh_y[MAX_N];
    __shared__ double sh_z[MAX_N];
    __shared__ double sh_red[32];
    __shared__ double sh_site_e[MAX_N];
    __shared__ int sh_worst_idx;
    __shared__ double sh_patch_th, sh_patch_ph, sh_move_rand, sh_u_acc;
    __shared__ double sh_new_th, sh_new_ph;

    int tid = threadIdx.x;
    curandStatePhilox4_32_10_t rng;
    curand_init(rng_seed, (unsigned long long)wid * BLOCK_THREADS + tid, 0, &rng);

    double cur_th[MAX_K], cur_ph[MAX_K];
    double best_th[MAX_K], best_ph[MAX_K];
    double try_th[MAX_K], try_ph[MAX_K];
    double* base = d_coords + (size_t)wid * 2 * N;

    #pragma unroll
    for (int k = 0; k < MAX_K; ++k) {
        int i = tid + k * BLOCK_THREADS;
        if (i < N) {
            cur_th[k] = base[i];
            cur_ph[k] = base[N + i];
        } else {
            cur_th[k] = 0.0;
            cur_ph[k] = 0.0;
        }
    }
    __syncthreads();

    double cur_rg = 0.0;
    double cur_E = lbfgs_relax(N, alpha, s, s_code, relax_iters, 1e-10,
                               cur_th, cur_ph, cur_rg, sh_x, sh_y, sh_z, sh_red);
    double best_E = cur_E;
    #pragma unroll
    for (int k = 0; k < MAX_K; ++k) {
        best_th[k] = cur_th[k];
        best_ph[k] = cur_ph[k];
    }

    for (int hop = 0; hop < n_hops; ++hop) {
        if (tid == 0) {
            sh_move_rand = curand_uniform_double(&rng);
            sh_patch_th = (curand_uniform_double(&rng) * 2.0 - 1.0) * M_PI;
            sh_patch_ph = (curand_uniform_double(&rng) * 2.0 - 1.0) * M_PI;
            sh_u_acc = curand_uniform_double(&rng);
        }
        __syncthreads();

        if (sh_move_rand < 0.35) {
            // Move Type A: Worst-particle relocation + gentle global thermal rattle
            // Compute site energies from current coordinates
            #pragma unroll
            for (int k = 0; k < MAX_K; ++k) {
                int i = tid + k * BLOCK_THREADS;
                if (i < N) {
                    double st, ct, sp, cp;
                    sincos(cur_th[k], &st, &ct);
                    sincos(cur_ph[k], &sp, &cp);
                    double r = alpha + ct;
                    sh_x[i] = r * cp;
                    sh_y[i] = r * sp;
                    sh_z[i] = st;
                }
            }
            __syncthreads();

            #pragma unroll
            for (int k = 0; k < MAX_K; ++k) {
                int i = tid + k * BLOCK_THREADS;
                if (i < N) {
                    double xi = sh_x[i], yi = sh_y[i], zi = sh_z[i];
                    double ei = 0.0;
                    for (int j = 0; j < N; ++j) {
                        if (j == i) continue;
                        double dx = xi - sh_x[j], dy = yi - sh_y[j], dz = zi - sh_z[j];
                        double ep, c1;
                        pair_kernel_eval(dx*dx + dy*dy + dz*dz, s, s_code, ep, c1);
                        ei += ep;
                    }
                    sh_site_e[i] = ei;
                }
            }
            __syncthreads();

            if (tid == 0) {
                int w_idx = 0;
                double w_val = sh_site_e[0];
                for (int i = 1; i < N; ++i) {
                    if (sh_site_e[i] > w_val) {
                        w_val = sh_site_e[i];
                        w_idx = i;
                    }
                }
                sh_worst_idx = w_idx;
            }
            __syncthreads();

            // Each of the first 32 threads proposes a random candidate spot on T^2 and picks lowest insertion energy
            double cand_th = (curand_uniform_double(&rng) * 2.0 - 1.0) * M_PI;
            double cand_ph = (curand_uniform_double(&rng) * 2.0 - 1.0) * M_PI;
            if (s < 1.9) {
                // Bias half of proposals toward outer positive-curvature side for small s
                if ((tid & 1) == 0) cand_th *= 0.65;
            }
            double cst, cct, csp, ccp;
            sincos(cand_th, &cst, &cct);
            sincos(cand_ph, &csp, &ccp);
            double cr = alpha + cct;
            double cx = cr * ccp, cy = cr * csp, cz = cst;
            double ce = 0.0;
            if (tid < 32) {
                for (int j = 0; j < N; ++j) {
                    if (j == sh_worst_idx) continue;
                    double dx = cx - sh_x[j], dy = cy - sh_y[j], dz = cz - sh_z[j];
                    double ep, c1;
                    pair_kernel_eval(dx*dx + dy*dy + dz*dz, s, s_code, ep, c1);
                    ce += ep;
                }
                sh_site_e[tid] = ce;
            }
            __syncthreads();

            int best_cand_tid = 0;
            if (tid == 0) {
                double best_ce = sh_site_e[0];
                for (int t = 1; t < 32; ++t) {
                    if (sh_site_e[t] < best_ce) {
                        best_ce = sh_site_e[t];
                        best_cand_tid = t;
                    }
                }
                sh_worst_idx = sh_worst_idx | (best_cand_tid << 16);
            }
            __syncthreads();

            int win_tid = sh_worst_idx >> 16;
            int target_i = sh_worst_idx & 0xffff;
            if (tid == win_tid) {
                sh_new_th = cand_th;
                sh_new_ph = cand_ph;
            }
            __syncthreads();

            #pragma unroll
            for (int k = 0; k < MAX_K; ++k) {
                int i = tid + k * BLOCK_THREADS;
                if (i < N) {
                    if (i == target_i) {
                        try_th[k] = sh_new_th;
                        try_ph[k] = sh_new_ph;
                    } else {
                        double r_th = (curand_uniform_double(&rng) * 2.0 - 1.0) * (0.18 * step_amp);
                        double r_ph = (curand_uniform_double(&rng) * 2.0 - 1.0) * (0.18 * step_amp) / (alpha + cos(cur_th[k]));
                        try_th[k] = wrap_angle(cur_th[k] + r_th);
                        try_ph[k] = wrap_angle(cur_ph[k] + r_ph);
                    }
                }
            }
        } else if (sh_move_rand < 0.72) {
            // Move Type B: Localized geodesic patch rearrangement (heals local 5-7 scars)
            double p_st, p_ct, p_sp, p_cp;
            sincos(sh_patch_th, &p_st, &p_ct);
            sincos(sh_patch_ph, &p_sp, &p_cp);
            double px = (alpha + p_ct) * p_cp;
            double py = (alpha + p_ct) * p_sp;
            double pz = p_st;
            // Characteristic interparticle spacing squared ~ Area / N = 4*pi^2*alpha / N
            double patch_r2 = 2.5 * (4.0 * M_PI * M_PI * alpha) / (double)N;

            #pragma unroll
            for (int k = 0; k < MAX_K; ++k) {
                int i = tid + k * BLOCK_THREADS;
                if (i < N) {
                    double st, ct, sp, cp;
                    sincos(cur_th[k], &st, &ct);
                    sincos(cur_ph[k], &sp, &cp);
                    double r = alpha + ct;
                    double dx = r * cp - px, dy = r * sp - py, dz = st - pz;
                    if (dx*dx + dy*dy + dz*dz < patch_r2) {
                        double amp = 1.25 * step_amp;
                        try_th[k] = wrap_angle(cur_th[k] + (curand_uniform_double(&rng)*2.0 - 1.0) * amp);
                        try_ph[k] = wrap_angle(cur_ph[k] + (curand_uniform_double(&rng)*2.0 - 1.0) * amp / r);
                    } else {
                        try_th[k] = cur_th[k];
                        try_ph[k] = cur_ph[k];
                    }
                }
            }
        } else {
            // Move Type C: Global random angular kick
            #pragma unroll
            for (int k = 0; k < MAX_K; ++k) {
                int i = tid + k * BLOCK_THREADS;
                if (i < N) {
                    double r = alpha + cos(cur_th[k]);
                    try_th[k] = wrap_angle(cur_th[k] + (curand_uniform_double(&rng)*2.0 - 1.0) * step_amp);
                    try_ph[k] = wrap_angle(cur_ph[k] + (curand_uniform_double(&rng)*2.0 - 1.0) * step_amp / r);
                }
            }
        }
        __syncthreads();

        double try_rg = 0.0;
        double try_E = lbfgs_relax(N, alpha, s, s_code, relax_iters, 1e-10,
                                   try_th, try_ph, try_rg, sh_x, sh_y, sh_z, sh_red);

        if (try_E < best_E - 1e-12) {
            best_E = try_E;
            #pragma unroll
            for (int k = 0; k < MAX_K; ++k) {
                best_th[k] = try_th[k];
                best_ph[k] = try_ph[k];
            }
        }

        // Metropolis acceptance for basin exploration (occasionally re-seed from best if drifted too far)
        bool accept = false;
        if (try_E <= cur_E) {
            accept = true;
        } else if (kT > 0.0) {
            double prob = exp(-(try_E - cur_E) / kT);
            if (sh_u_acc < prob) accept = true;
        }
        if (accept) {
            cur_E = try_E;
            #pragma unroll
            for (int k = 0; k < MAX_K; ++k) {
                cur_th[k] = try_th[k];
                cur_ph[k] = try_ph[k];
            }
        } else if ((hop % 12) == 11) {
            // Periodically snap walker back to its best-found funnel
            cur_E = best_E;
            #pragma unroll
            for (int k = 0; k < MAX_K; ++k) {
                cur_th[k] = best_th[k];
                cur_ph[k] = best_ph[k];
            }
        }
        __syncthreads();
    }

    // Final ultra-deep machine-precision FP64 polish on best configuration
    double final_rg = 0.0;
    best_E = lbfgs_relax(N, alpha, s, s_code, polish_iters, 1e-13,
                         best_th, best_ph, final_rg, sh_x, sh_y, sh_z, sh_red);

    #pragma unroll
    for (int k = 0; k < MAX_K; ++k) {
        int i = tid + k * BLOCK_THREADS;
        if (i < N) {
            base[i] = best_th[k];
            base[N + i] = best_ph[k];
        }
    }
    if (tid == 0) {
        d_best_energy[wid] = best_E;
        d_best_grad[wid] = final_rg;
    }
}

// ---------------- Host C API (callable from Python via ctypes!) ----------------
static int classify_s_code(double s) {
    const int specials[] = {0, 1, 2, 3, 4, 6, 8, 12};
    for (int code : specials) {
        if (fabs(s - (double)code) < 1e-12) return code;
    }
    if (fabs(s - 0.25) < 1e-12) return 101;
    if (fabs(s - 0.50) < 1e-12) return 102;
    if (fabs(s - 0.75) < 1e-12) return 103;
    if (fabs(s - 1.25) < 1e-12) return 105;
    if (fabs(s - 1.50) < 1e-12) return 106;
    if (fabs(s - 1.75) < 1e-12) return 107;
    if (fabs(s - 2.50) < 1e-12) return 110;
    return -1;
}

extern "C" {

void gpu_batch_relax(
    int N, int M_configs, double alpha, double s,
    int max_iters, double grad_tol,
    double* h_coords,
    double* h_energies,
    double* h_grad_norms
) {
    if (N > MAX_N) {
        fprintf(stderr, "Error: N=%d exceeds MAX_N=%d\n", N, MAX_N);
        exit(1);
    }
    size_t coord_bytes = (size_t)M_configs * 2 * N * sizeof(double);
    size_t vec_bytes = (size_t)M_configs * sizeof(double);

    double *d_coords = nullptr, *d_energies = nullptr, *d_grads = nullptr;
    CUDA_CHECK(cudaMalloc(&d_coords, coord_bytes));
    CUDA_CHECK(cudaMalloc(&d_energies, vec_bytes));
    CUDA_CHECK(cudaMalloc(&d_grads, vec_bytes));

    CUDA_CHECK(cudaMemcpy(d_coords, h_coords, coord_bytes, cudaMemcpyHostToDevice));

    int s_code = classify_s_code(s);
    kernel_batch_relax<<<M_configs, BLOCK_THREADS>>>(
        N, M_configs, alpha, s, s_code, max_iters, grad_tol,
        d_coords, d_energies, d_grads
    );
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_coords, d_coords, coord_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_energies, d_energies, vec_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_grad_norms, d_grads, vec_bytes, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(d_coords));
    CUDA_CHECK(cudaFree(d_energies));
    CUDA_CHECK(cudaFree(d_grads));
}

void gpu_basin_hopping(
    int N, int M_walkers, double alpha, double s,
    int n_hops, int relax_iters, int polish_iters,
    double step_amp, double kT, unsigned long long rng_seed,
    double* h_coords,
    double* h_best_energy,
    double* h_best_grad
) {
    if (N > MAX_N) {
        fprintf(stderr, "Error: N=%d exceeds MAX_N=%d\n", N, MAX_N);
        exit(1);
    }
    size_t coord_bytes = (size_t)M_walkers * 2 * N * sizeof(double);
    size_t vec_bytes = (size_t)M_walkers * sizeof(double);

    double *d_coords = nullptr, *d_energies = nullptr, *d_grads = nullptr;
    CUDA_CHECK(cudaMalloc(&d_coords, coord_bytes));
    CUDA_CHECK(cudaMalloc(&d_energies, vec_bytes));
    CUDA_CHECK(cudaMalloc(&d_grads, vec_bytes));

    CUDA_CHECK(cudaMemcpy(d_coords, h_coords, coord_bytes, cudaMemcpyHostToDevice));

    int s_code = classify_s_code(s);
    kernel_basin_hopping<<<M_walkers, BLOCK_THREADS>>>(
        N, M_walkers, alpha, s, s_code,
        n_hops, relax_iters, polish_iters,
        step_amp, kT, rng_seed,
        d_coords, d_energies, d_grads
    );
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_coords, d_coords, coord_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_best_energy, d_energies, vec_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_best_grad, d_grads, vec_bytes, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(d_coords));
    CUDA_CHECK(cudaFree(d_energies));
    CUDA_CHECK(cudaFree(d_grads));
}

} // extern "C"
