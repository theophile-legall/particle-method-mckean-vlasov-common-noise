"""Comparison simulation / Prairie Grass measurements.

For every run with meteorology, simulates R common-noise paths of N particles and
compares the ensemble mean (over W^0) of the conditional concentration with the
10-min averaged measurements (fluctuating-plume interpretation).
Writes data/prairie_grass/processed/validation.json and two PDF figures.
Usage: python run_validation.py [--quick]
"""
import json
import math
import os
import sys
import time

import numpy as np

import pg_common as pc
import pg_data
import pg_model as pm

QUICK = "--quick" in sys.argv
N, R = (1024, 8) if QUICK else (4096, 32)
PROFILE_RUNS = (61, 37)          # one convective, one stable run
PROFILE_ARCS = (100.0, 400.0)
SEED = 20261119


def simulate_run(run, met, rng):
    p = pc.params(run, met=met)
    T, M = pc.time_grid(p)
    out = pm.simulate(p, N, R, T, M, rng=rng, arcs=pg_data.ARCS)
    res = {}
    for a in pg_data.ARCS:
        cr = out["cross"][a]
        spread = np.nanstd(cr[0])
        yg = np.linspace(-4 * spread, 4 * spread, 161)
        c = pm.concentration(cr, yg)                  # (R, ny) conditional C/Q
        res[a] = {"y": yg.tolist(), "c_cond": c.tolist(),
                  "cmax_mean": float(c.mean(0).max()),
                  "cy_mean": float(pm.cy_over_q(cr).mean()),
                  "miss": float(np.isnan(cr[0]).mean())}
    return p, res


def main():
    arcs, met = pg_data.read_arcs(), pg_data.read_met()
    rng = np.random.default_rng(SEED)
    runs = [r for r in sorted(met) if r in arcs]
    allres = {}
    t0 = time.time()
    for run in runs:
        p, res = simulate_run(run, met, rng)
        allres[run] = res
        print(f"run {run:2d}  L={met[run].L:7.1f}  "
              + " ".join(f"{a:.0f}:{res[a]['cy_mean'] / (arcs[run][a].cy() * 1e-3 / arcs[run][a].q):.2f}"
                         for a in pg_data.ARCS if a in arcs[run])
              + f"   ({time.time() - t0:.0f}s)", flush=True)
    # summary statistics
    rows = []
    for run in runs:
        for a in pg_data.ARCS:
            if a not in arcs[run]:
                continue
            ar = arcs[run][a]
            rows.append({"run": run, "arc": a, "stable": met[run].L > 0,
                         "obs_cmax": float(ar.conc_corr.max() * 1e-3 / ar.q),
                         "obs_cy": float(ar.cy() * 1e-3 / ar.q),
                         "sim_cmax": allres[run][a]["cmax_mean"],
                         "sim_cy": allres[run][a]["cy_mean"]})
    stats = {}
    for key in ("cmax", "cy"):
        o = np.array([r["obs_" + key] for r in rows])
        s = np.array([r["sim_" + key] for r in rows])
        ok = o > 0
        ratio = s[ok] / o[ok]
        stats[key] = {"FAC2": float(np.mean((ratio >= 0.5) & (ratio <= 2))),
                      "FB": float(2 * (o[ok].mean() - s[ok].mean()) / (o[ok].mean() + s[ok].mean())),
                      "MG": float(np.exp(np.mean(np.log(o[ok] / s[ok])))),
                      "n": int(ok.sum())}
    print(json.dumps(stats, indent=1))
    keep = {run: allres[run] for run in PROFILE_RUNS if run in allres}
    with open(os.path.join(pg_data.PROC, "validation.json"), "w") as f:
        json.dump({"N": N, "R": R, "rows": rows, "stats": stats,
                   "profiles": {str(k): {str(a): v[a] for a in PROFILE_ARCS} for k, v in keep.items()}},
                  f)
    plot(rows, stats, keep, arcs)


def plot(rows, stats, keep, arcs):
    import matplotlib.pyplot as plt
    pc.style()
    # (a) scatter of observed vs simulated, all runs and arcs
    fig, ax = plt.subplots(figsize=(3.3, 3.1))
    lim = (1e-7, 3e-2)
    xx = np.array(lim)
    ax.plot(xx, xx, color="#52514e", lw=0.8)
    ax.plot(xx, 2 * xx, color="#52514e", lw=0.6, ls="--")
    ax.plot(xx, xx / 2, color="#52514e", lw=0.6, ls="--")
    for j, a in enumerate(pg_data.ARCS):
        sel = [r for r in rows if r["arc"] == a]
        ax.scatter([r["obs_cmax"] for r in sel], [r["sim_cmax"] for r in sel], s=12,
                   marker=pc.MARKERS[j], facecolor="none", edgecolor=pc.COLORS[j],
                   linewidths=0.8, label=f"{a:.0f} m")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel(r"observed $C_{\max}/Q$ (s m$^{-3}$)")
    ax.set_ylabel(r"simulated $C_{\max}/Q$ (s m$^{-3}$)")
    ax.legend(title="arc", loc="upper left", frameon=False, title_fontsize=7.5)
    ax.text(0.97, 0.04, f"FAC2 = {stats['cmax']['FAC2']:.2f}", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8)
    ax.grid(True, which="major")
    pc.save(fig, "PG_validation_scatter.pdf")

    # (b) crosswind profiles for two runs
    fig, axes = plt.subplots(len(keep), len(PROFILE_ARCS), figsize=(3.4, 3.1),
                             squeeze=False)
    for i, (run, res) in enumerate(keep.items()):
        for j, a in enumerate(PROFILE_ARCS):
            ax = axes[i, j]
            yg = np.array(res[a]["y"]); c = np.array(res[a]["c_cond"])
            for k in range(3):
                ax.plot(yg, 1e3 * c[k], color=pc.COLORS[1], lw=0.6, alpha=0.8,
                        label="conditional (3 paths of $W^0$)" if (i, j, k) == (0, 0, 0) else None)
            mean = c.mean(0)
            ycen = np.sum(yg * mean) / np.sum(mean)
            ax.plot(yg - ycen, 1e3 * mean, color=pc.COLORS[0], lw=1.4,
                    label=r"mean over $W^0$" if (i, j) == (0, 0) else None)
            ar = arcs[run][a]
            ax.plot(ar.y(), 1e3 * ar.conc_corr * 1e-3 / ar.q, "o", ms=2.5,
                    color="#0b0b0b", label="measured" if (i, j) == (0, 0) else None)
            ax.set_xlim(-3.5 * ar.sigma_y(), 3.5 * ar.sigma_y())
            ax.set_title(f"run {run}, {a:.0f} m", fontsize=8, pad=2)
            if j == 0:
                ax.set_ylabel(r"$10^3\,C/Q$ (s m$^{-3}$)")
            if i == len(keep) - 1:
                ax.set_xlabel("crosswind $y$ (m)")
    fig.legend(loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0),
               fontsize=7)
    fig.tight_layout(pad=0.3)
    pc.save(fig, "PG_validation_profiles.pdf")


if __name__ == "__main__":
    main()
