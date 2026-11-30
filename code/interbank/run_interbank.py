"""Interbank example (Section 3.2 of the paper).
python run_interbank.py [--quick]  ->  IB_convergence.pdf, IB_paths.pdf, IB_systemic.pdf, results.json"""
import sys, os, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ib_model import simulate, T, M, SIGMA

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.path.join(HERE, "..", "..", "figures"); os.makedirs(FIGDIR, exist_ok=True)
OUT = os.path.join(HERE, "..", "..", "data", "interbank"); os.makedirs(OUT, exist_ok=True)
QUICK = "--quick" in sys.argv

RHO = 0.5
N_EXP = 5 if QUICK else 30                     # experiments in (2.8)
POWERS = range(6, 11 if QUICK else 17)         # N = 2^6..2^16
R_RISK, N_RISK = (64, 2**10) if QUICK else (512, 2**12)
RHOS = [0.0, 0.5, 0.8]
D = 0.0                                        # distress threshold c on the log-reserve


def style():
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 7.5,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.linewidth": 0.6,
        "lines.linewidth": 1.4, "axes.spines.top": False, "axes.spines.right": False,
        "grid.color": "#d9d9d6", "grid.linewidth": 0.5, "pdf.fonttype": 42,
        "font.family": "serif", "mathtext.fontset": "cm"})


def save(fig, name):
    p = os.path.join(FIGDIR, name); fig.savefig(p, bbox_inches="tight"); plt.close(fig); print("wrote", p)


def main():
    style(); rng = np.random.default_rng(2026); res = {"rho": RHO, "D": D}
    # 1. convergence in N, error (2.8)
    Ns, errs = [], []
    for p in POWERS:
        N = 2**p; e = []
        for j in range(N_EXP):                        # one experiment at a time (memory)
            e.append(simulate(RHO, N, 1, rng)[1][0])
        Ns.append(N); errs.append(float(np.sqrt(np.mean(e)))); print("N", N, errs[-1])
    slope = float(np.polyfit(np.log2(Ns), np.log2(errs), 1)[0])
    res.update(N=Ns, err=errs, slope=slope)
    fig, ax = plt.subplots(figsize=(3.2, 2.6))
    ax.plot(np.log2(Ns), np.log2(errs), "o-", ms=3, color="#2b6cb0")
    ax.set_xlabel(r"$\log_2 N$"); ax.set_ylabel(r"$\log_2 e^{\mathrm{IB}}_N$"); ax.grid(True)
    ax.text(0.95, 0.92, f"slope = {slope:.2f}", transform=ax.transAxes, ha="right", fontsize=8)
    save(fig, "IB_convergence.pdf")
    # 2. ten particle paths
    _, _, paths = simulate(RHO, 2**12, 1, rng, keep_paths=True)
    t = np.linspace(0, T, M + 1)
    fig, ax = plt.subplots(figsize=(3.2, 2.6))
    for i in range(10):
        ax.plot(t, paths[0, i], lw=0.8)
    ax.plot(t, paths[0].mean(axis=0), "k--", lw=1.2, label="empirical mean")
    ax.set_xlabel(r"$t$"); ax.set_ylabel(r"$X^{i,N}_t$"); ax.legend(frameon=False, loc="upper left")
    save(fig, "IB_paths.pdf")
    # 3. systemic risk: fraction of banks with X_T < D, over R paths of W^0
    alphas = np.linspace(0, 1, 201); res["risk"] = {}
    fig, ax = plt.subplots(figsize=(3.3, 2.7))
    for rho, c in zip(RHOS, ["#7a7a78", "#2b6cb0", "#c05621"]):
        xT = simulate(rho, N_RISK, R_RISK, rng)[0]
        frac = (xT < D).mean(axis=1)                  # fraction in distress, one value per path of W^0
        prob = [(frac > a).mean() for a in alphas]
        res["risk"][str(rho)] = {"frac_mean": float(frac.mean()), "frac_q05": float(np.quantile(frac, .05)),
                                 "frac_q95": float(np.quantile(frac, .95)),
                                 **{f"P(frac>{a})": float((frac > a).mean()) for a in (0.1, 0.2, 0.5)}}
        print(rho, res["risk"][str(rho)])
        ax.plot(alphas, prob, color=c, label=rf"$r={rho}$")
    ax.set_xlabel(r"proportion $\alpha$ of banks in distress"); ax.set_ylabel(r"$\mathbb{P}^0(F_T>\alpha)$")
    ax.set_ylim(-0.02, 1.02); ax.grid(True); ax.legend(frameon=False)
    save(fig, "IB_systemic.pdf")
    if not QUICK:
        json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
