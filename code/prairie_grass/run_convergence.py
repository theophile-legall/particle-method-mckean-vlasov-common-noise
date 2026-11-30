"""Empirical convergence of the particle method on the Prairie Grass model.

(a) in N: eps_N^2 = 1/J sum_j 1/N sum_i max_m |X^{i,N,j}_{t_m} - X^{i,ref,j}_{t_m}|^2,
    reference system with N_ref particles, the first N particles sharing initial
    conditions and Brownian paths (W^i, W^0) with the reference.
(b) in h: same quantity between the scheme with step h = k h_ref and the scheme with
    step h_ref (same Brownian paths), maximum over the coarse grid, N fixed.
Usage: python run_convergence.py [--quick]
"""
import json
import math
import os
import sys
import time

import numpy as np

import pg_common as pc
import pg_data

QUICK = "--quick" in sys.argv
RUN = 37
T = 60.0
J = 8 if QUICK else 30
SEED = 7


def step(p, s, h, z1, z2, z0, av, am, aw):
    """One Euler step of the particle system; s = (x, y, z, v, w), arrays (N,)."""
    x, y, z, v, w = s
    mv = v.mean()
    gz = p.g(z)
    Rs = p.R
    sh = math.sqrt(h)
    return (x + h * p.U(z), y + h * v, z + h * w,
            v + h * (-(v - mv) / p.T_v - mv / p.T_M) + sh * (av * z1 + am * z0),
            w - h * Rs * np.tanh(w / Rs) * gz + sh * aw * np.sqrt(gz) * z2)


def consts(p):
    return (math.sqrt(2 / p.T_v) * p.sigma_v, math.sqrt(2 / p.T_M) * p.sigma_m,
            p.sigma_w * math.sqrt(2.0))


def init(p, rng, n):
    return (np.zeros(n), np.zeros(n), np.full(n, p.z_src),
            p.sigma_v * rng.standard_normal(n), p.sigma_w * rng.standard_normal(n))


def conv_N(p, Ns, N_ref, M, rng):
    h = T / M
    av, am, aw = consts(p)
    err2 = {N: [] for N in Ns}
    for j in range(J):
        ref = init(p, rng, N_ref)
        sys_ = {N: tuple(a[:N].copy() for a in ref) for N in Ns}
        emax = {N: np.zeros(N) for N in Ns}
        for m in range(M):
            z1 = rng.standard_normal(N_ref); z2 = rng.standard_normal(N_ref)
            z0 = rng.standard_normal()
            ref = step(p, ref, h, z1, z2, z0, av, am, aw)
            for N in Ns:
                sys_[N] = step(p, sys_[N], h, z1[:N], z2[:N], z0, av, am, aw)
                d = np.sqrt(sum((a - b[:N]) ** 2 for a, b in zip(sys_[N], ref)))
                np.maximum(emax[N], d, out=emax[N])
        for N in Ns:
            err2[N].append(np.mean(emax[N] ** 2))
        print(f"  N-study rep {j + 1}/{J}", flush=True)
    return {N: math.sqrt(np.mean(err2[N])) for N in Ns}


def conv_h(p, ks, N, M_ref, rng):
    h_ref = T / M_ref
    av, am, aw = consts(p)
    err2 = {k: [] for k in ks}
    for j in range(J):
        s0 = init(p, rng, N)
        Z1 = rng.standard_normal((M_ref, N)); Z2 = rng.standard_normal((M_ref, N))
        Z0 = rng.standard_normal(M_ref)
        # reference path, stored at every grid point
        s = s0
        path = np.empty((M_ref + 1, 5, N)); path[0] = np.stack(s)
        for m in range(M_ref):
            s = step(p, s, h_ref, Z1[m], Z2[m], Z0[m], av, am, aw)
            path[m + 1] = np.stack(s)
        for k in ks:
            Mk = M_ref // k
            c = lambda Z: Z[: Mk * k].reshape(Mk, k, *Z.shape[1:]).sum(1) / math.sqrt(k)
            z1, z2, z0 = c(Z1), c(Z2), c(Z0)
            s = s0
            emax = np.zeros(N)
            for m in range(Mk):
                s = step(p, s, k * h_ref, z1[m], z2[m], z0[m], av, am, aw)
                d = np.sqrt(np.sum((np.stack(s) - path[(m + 1) * k]) ** 2, axis=0))
                np.maximum(emax, d, out=emax)
            err2[k].append(np.mean(emax ** 2))
        print(f"  h-study rep {j + 1}/{J}", flush=True)
    return {k: math.sqrt(np.mean(err2[k])) for k in ks}


def slope(x, y):
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def main():
    p = pc.params(RUN)
    print("run", RUN, "sigma_w", p.sigma_w, "T_w(0)", 1 / float(p.g(0.0)), "T_v", p.T_v)
    rng = np.random.default_rng(SEED)
    t0 = time.time()
    if QUICK:
        Ns, N_ref, M = [2**k for k in range(4, 10)], 2**12, 300
        ks, Nh, M_ref = [2, 4, 8, 16, 32], 256, 2**11
    else:
        Ns, N_ref, M = [2**k for k in range(4, 13)], 2**16, 600
        ks, Nh, M_ref = [2, 4, 8, 16, 32, 64], 2**10, 2**13
    eN = conv_N(p, Ns, N_ref, M, rng)
    print("N:", eN, f"({time.time() - t0:.0f}s)")
    eh = conv_h(p, ks, Nh, M_ref, rng)
    hs = {k: k * T / M_ref for k in ks}
    print("h:", {hs[k]: v for k, v in eh.items()}, f"({time.time() - t0:.0f}s)")
    sN = slope(Ns, [eN[N] for N in Ns])
    sh = slope([hs[k] for k in ks], [eh[k] for k in ks])
    print(f"slope N: {sN:.3f}   slope h: {sh:.3f}")
    res = {"run": RUN, "T": T, "J": J, "N_ref": N_ref, "M_N": M, "N_h": Nh, "M_ref": M_ref,
           "eps_N": {str(k): v for k, v in eN.items()},
           "eps_h": {str(hs[k]): v for k, v in eh.items()},
           "slope_N": sN, "slope_h": sh}
    with open(os.path.join(pg_data.PROC, "convergence.json"), "w") as f:
        json.dump(res, f, indent=1)
    plot(res)


def plot(res):
    import matplotlib.pyplot as plt
    pc.style()
    for key, xl, name, sl in (("eps_N", r"$\log_2 N$", "PG_convergence_N.pdf", "slope_N"),
                              ("eps_h", r"$\log_2 h$", "PG_convergence_h.pdf", "slope_h")):
        x = np.array([float(k) for k in res[key]]); y = np.array(list(res[key].values()))
        fig, ax = plt.subplots(figsize=(3.2, 2.6))
        ax.plot(np.log2(x), np.log2(y), "o-", color=pc.COLORS[0], ms=4, label="empirical error")
        a, b = np.polyfit(np.log2(x), np.log2(y), 1)
        ax.plot(np.log2(x), a * np.log2(x) + b, "--", color=pc.COLORS[1], lw=1,
                label=f"least-squares fit (slope = {res[sl]:.2f})")
        ax.set_xlabel(xl)
        ax.set_ylabel(r"$\log_2 \varepsilon$")
        ax.grid(True)
        ax.legend(frameon=False, loc="best")
        pc.save(fig, name)


if __name__ == "__main__":
    if "--plot" in sys.argv:
        with open(os.path.join(pg_data.PROC, "convergence.json")) as f:
            plot(json.load(f))
    else:
        main()
