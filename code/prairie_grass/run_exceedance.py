"""Probability that the conditional (given the common noise W^0) SO2 concentration
exceeds a toxic threshold, estimated over R independent paths of W^0, each carried
by an N-particle system:

    p(x, y, c) = P^0( C^{W^0}(x, y, z_r) > c ).

Compared for several shares beta of the crosswind variance carried by W^0
(beta = 0: no common noise, the conditional law is deterministic).
Usage: python run_exceedance.py [--quick] [--plot]
"""
import math
import os
import sys
import time

import numpy as np

import pg_common as pc
import pg_data
import pg_model as pm

QUICK = "--quick" in sys.argv
RUN = 37
BETAS = (0.0, 0.25, 0.5)
XS = (100.0, 200.0, 400.0)
N, R = (1024, 64) if QUICK else (4096, 512)
SEED = 11
OUT = os.path.join(pg_data.PROC, "exceedance.npz")


def compute():
    met = pg_data.read_met()
    q = met[RUN].q
    ygrid = np.linspace(-60, 60, 121)
    res = {"ygrid": ygrid, "q": q}
    for beta in BETAS:
        p = pc.params(RUN, beta=beta, met=met)
        T, M = pc.time_grid(p, xmax=max(XS))
        t0 = time.time()
        out = pm.simulate(p, N, R, T, M, rng=np.random.default_rng(SEED), arcs=XS)
        for x in XS:
            c = pm.concentration(out["cross"][x], ygrid)            # C/Q (s/m^3)
            res[f"ppm_{beta}_{x:.0f}"] = c * q * 1e3 * pc.MG_PER_M3_TO_PPM
        print(f"beta={beta}: {time.time() - t0:.0f}s, T_v={p.T_v:.1f}", flush=True)
    np.savez(OUT, **res)
    return dict(np.load(OUT))


def plot(res):
    import matplotlib.pyplot as plt
    pc.style()
    yg = res["ygrid"]
    j0 = int(np.argmin(np.abs(yg)))
    styles = {0.0: ":", 0.25: "--", 0.5: "-"}
    # (a) exceedance curve at the receptor on the initial wind axis
    fig, ax = plt.subplots(figsize=(3.3, 2.7))
    cgrid = np.logspace(-0.4, 2.6, 300)
    for i, x in enumerate(XS):
        for beta in BETAS:
            c = res[f"ppm_{beta}_{x:.0f}"][:, j0]
            pr = (c[:, None] > cgrid[None, :]).mean(0)
            ax.plot(cgrid, pr, styles[beta], color=pc.COLORS[i], lw=1.2,
                    label=f"{x:.0f} m" if beta == 0.5 else None)
    for thr, name in ((pc.AEGL2_PPM, "AEGL-2"), (pc.AEGL3_10MIN_PPM, "AEGL-3")):
        ax.axvline(thr, color="#52514e", lw=0.6)
        ax.text(thr * 1.08, 0.97, name, fontsize=6.5, va="top", color="#52514e")
    ax.set_xscale("log")
    ax.set_xlabel("threshold $c$ (ppm)")
    ax.set_ylabel(r"$\mathbb{P}^0(C^{W^0}(x,0,z_r) > c)$")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True)
    h1 = ax.legend(loc="upper right", frameon=False, title="distance $x$", title_fontsize=7,
                   bbox_to_anchor=(1.03, 0.9))
    ax.add_artist(h1)
    from matplotlib.lines import Line2D
    ax.legend([Line2D([], [], ls=styles[b], color="#52514e") for b in BETAS],
              [rf"$\beta={b}$" for b in BETAS], loc="upper right", frameon=False,
              bbox_to_anchor=(1.03, 0.47))
    pc.save(fig, "PG_exceedance_threshold.pdf")

    # (b) exceedance of a fixed threshold as a function of the crosswind offset
    fig, ax = plt.subplots(figsize=(3.3, 2.7))
    x = 200.0
    thr = THR_B
    for k, beta in enumerate(BETAS):
        c = res[f"ppm_{beta}_{x:.0f}"]
        ax.plot(yg, (c > thr).mean(0), styles[beta], color=pc.COLORS[1], lw=1.3,
                label=rf"$\beta={beta}$")
    ax.set_xlabel("crosswind offset $y$ of the receptor (m)")
    ax.set_ylabel(rf"$\mathbb{{P}}^0(C^{{W^0}}({x:.0f}\,\mathrm{{m}},y,z_r) > {thr:g}$ ppm$)$")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True)
    ax.legend(frameon=False, loc="upper right")
    pc.save(fig, "PG_exceedance_offset.pdf")


THR_B = 5.0

if __name__ == "__main__":
    if "--plot" in sys.argv and os.path.exists(OUT):
        res = dict(np.load(OUT))
    else:
        res = compute()
    for x in XS:
        for beta in BETAS:
            c = res[f"ppm_{beta}_{x:.0f}"]
            j0 = int(np.argmin(np.abs(res["ygrid"])))
            print(f"x={x:.0f} beta={beta}: axis ppm quantiles 5/50/95%:",
                  np.round(np.percentile(c[:, j0], [5, 50, 95]), 2),
                  " mean", round(float(c[:, j0].mean()), 2))
    yg = res["ygrid"]
    for beta in BETAS:
        c = res[f"ppm_{beta}_200"]; pr = (c > THR_B).mean(0)
        print(f"beta={beta}: P(>{THR_B} ppm at 200 m) on axis {pr[np.argmin(abs(yg))]:.3f}, "
              f"at y=+-25 m {pr[np.argmin(abs(yg-25))]:.3f}/{pr[np.argmin(abs(yg+25))]:.3f}, "
              f"width(P>0.01) {np.ptp(yg[pr > 0.01]):.0f} m")
        c4 = res[f"ppm_{beta}_400"][:, np.argmin(abs(yg))]
        print(f"   P(>AEGL-2 at 400 m, y=0) = {(c4 > pc.AEGL2_PPM).mean():.3f};"
              f" P(>AEGL-3 at 100 m, y=0) = {(res[f'ppm_{beta}_100'][:, np.argmin(abs(yg))] > pc.AEGL3_10MIN_PPM).mean():.3f}")
    plot(res)
