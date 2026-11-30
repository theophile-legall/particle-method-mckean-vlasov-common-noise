"""Conditional Ornstein-Uhlenbeck example (Section 3.1 of the paper):
    dX_t = -(X_t - E^1 X_t) dt + sigma dW_t + sigma0 dW^0_t,  X_0 = 0,
with explicit solution X_t = sigma int_0^t e^{-(t-s)} dW_s + sigma0 W^0_t.
python run_ou.py [--quick] -> OU_convergence_N.pdf, OU_convergence_h.pdf, OU_density.pdf, data/ou/results.json

The exact solution is simulated jointly with the Brownian increments: on [t, t+h], the pair
(W_{t+h}-W_t, int_t^{t+h} e^{-(t+h-s)} dW_s) is Gaussian with variances h, (1-e^{-2h})/2 and covariance 1-e^{-h}."""
import sys, os, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.path.join(HERE, "..", "..", "figures"); os.makedirs(FIGDIR, exist_ok=True)
OUT = os.path.join(HERE, "..", "..", "data", "ou"); os.makedirs(OUT, exist_ok=True)
QUICK = "--quick" in sys.argv
T, SIG, SIG0, X0 = 1.0, np.sqrt(0.2), np.sqrt(0.2), 0.0
M = 100
N_EXP = 5 if QUICK else 30
POWERS = range(6, 11 if QUICK else 17)


def style():
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 7.5,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.linewidth": 0.6,
        "lines.linewidth": 1.4, "axes.spines.top": False, "axes.spines.right": False,
        "grid.color": "#d9d9d6", "grid.linewidth": 0.5, "pdf.fonttype": 42,
        "font.family": "serif", "mathtext.fontset": "cm"})


def save(fig, name):
    p = os.path.join(FIGDIR, name); fig.savefig(p, bbox_inches="tight"); plt.close(fig); print("wrote", p)


def joint_increments(rng, shape, h):
    """Brownian increment dW and OU increment I = int e^{-(h-s)} dW_s over a step h (exact)."""
    v_w, v_i, c = h, (1 - np.exp(-2*h)) / 2, 1 - np.exp(-h)
    g1, g2 = rng.standard_normal(shape), rng.standard_normal(shape)
    dW = np.sqrt(v_w) * g1
    I = c / np.sqrt(v_w) * g1 + np.sqrt(v_i - c**2 / v_w) * g2
    return dW, I


def particle_error(N, d, rng):
    """One experiment of (2.3): (1/N) sum_i max_m |Xbar^{i,N}_{t_m} - X^i_{t_m}|^2, plus the particles at T."""
    h = T / M
    xb = np.full((N, d), X0); y = np.zeros((N, d)); w0 = np.zeros(d)   # y = OU part of the exact solution
    err = np.zeros(N)
    for m in range(M):
        dW, I = joint_increments(rng, (N, d), h)
        dW0 = np.sqrt(h) * rng.standard_normal(d)
        xb = xb - h * (xb - xb.mean(axis=0)) + SIG * dW + SIG0 * dW0     # particle method (1.6)
        y = np.exp(-h) * y + SIG * I; w0 = w0 + dW0
        x = X0 + y + SIG0 * w0                                           # explicit solution (2.2)
        err = np.maximum(err, ((xb - x) ** 2).sum(axis=1))
    return err.mean(), xb, w0


def euler_error_h(Ms, n_paths, d, rng, M_fine):
    """Error of the theoretical Euler scheme (E^1 Xbar_{t_m} = x0 + sigma0 W^0_{t_m} is explicit),
    against the exact solution, max over the coarse grid, for every M in Ms; all driven by the same Brownian paths."""
    hf = T / M_fine
    xb = {Mc: np.full((n_paths, d), X0) for Mc in Ms}
    dWacc = {Mc: np.zeros((n_paths, d)) for Mc in Ms}
    err = {Mc: np.zeros(n_paths) for Mc in Ms}
    y = np.zeros((n_paths, d)); w0 = np.zeros((n_paths, d))
    for k in range(M_fine):
        dW, I = joint_increments(rng, (n_paths, d), hf)
        dW0 = np.sqrt(hf) * rng.standard_normal((n_paths, d))
        w0_old = w0.copy()
        y = np.exp(-hf) * y + SIG * I; w0 = w0 + dW0
        for Mc in Ms:
            r = M_fine // Mc
            dWacc[Mc] += dW
            if (k + 1) % r == 0:
                h = T / Mc
                w0_start = w0_prev[Mc]
                mean = X0 + SIG0 * w0_start                       # E^1(Xbar_{t_m})
                xb[Mc] = xb[Mc] - h * (xb[Mc] - mean) + SIG * dWacc[Mc] + SIG0 * (w0 - w0_start)
                dWacc[Mc][:] = 0; w0_prev[Mc] = w0.copy()
                err[Mc] = np.maximum(err[Mc], ((xb[Mc] - (X0 + y + SIG0 * w0)) ** 2).sum(axis=1))
        if k == 0:
            pass
    return {Mc: float(np.sqrt(err[Mc].mean())) for Mc in Ms}


def kernel(u):
    return (15 - 10*u**2 + u**4) / 8 * np.exp(-u**2 / 2) / np.sqrt(2*np.pi)


def main():
    global w0_prev
    style(); rng = np.random.default_rng(2026); res = {}
    # 1. error in N, d = 2, M = 100
    errs = []
    for p in POWERS:
        N = 2**p
        errs.append(float(np.sqrt(np.mean([particle_error(N, 2, rng)[0] for _ in range(N_EXP)]))))
        print("N", N, errs[-1])
    Ns = [2**p for p in POWERS]
    sN = float(np.polyfit(np.log2(Ns[:-3]), np.log2(errs[:-3]), 1)[0])   # slope before the plateau
    res["N"] = {"N": Ns, "err": errs, "slope_N_le_2^13": sN}
    fig, ax = plt.subplots(figsize=(2.6, 2.3))
    ax.plot(np.log2(Ns), np.log2(errs), "o-", ms=3, color="#2b6cb0")
    ax.set_xlabel(r"$\log_2 N$"); ax.set_ylabel(r"$\log_2 e_N$"); ax.grid(True)
    save(fig, "OU_convergence_N.pdf")
    # 2. error in h of the theoretical Euler scheme, d = 2
    Ms = [2**k for k in range(1, 8)]
    M_fine = 2**10
    w0_prev = {Mc: np.zeros(((2**10 if QUICK else 2**14), 2)) for Mc in Ms}
    eh = euler_error_h(Ms, 2**10 if QUICK else 2**14, 2, rng, M_fine)
    hs = [T / Mc for Mc in Ms]; vals = [eh[Mc] for Mc in Ms]
    sh = float(np.polyfit(np.log2(hs), np.log2(vals), 1)[0])
    res["h"] = {"h": hs, "err": vals, "slope": sh}; print("h", vals, sh)
    fig, ax = plt.subplots(figsize=(2.6, 2.3))
    ax.plot(np.log2(hs), np.log2(vals), "o-", ms=3, color="#2b6cb0")
    ax.set_xlabel(r"$\log_2 h$"); ax.set_ylabel(r"$\log_2 e_h$"); ax.grid(True)
    save(fig, "OU_convergence_h.pdf")
    # 3. density of mu_T, d = 1, kernel of order l = 5, eta = std * N^{-1/13}
    grid = np.linspace(-3, 3, 601)
    var = SIG**2 * (1 - np.exp(-2*T)) / 2
    errs_d = []
    for p in POWERS:
        N = 2**p; e = []
        for _ in range(N_EXP):
            _, xb, w0 = particle_error(N, 1, rng)
            xs = xb[:, 0]
            eta = xs.std() * N ** (-1/13)          # bandwidth N^{-1/(2(l+1)+1)}, scaled by the empirical std
            est = np.zeros_like(grid)
            for c in range(0, N, 4096):
                est += kernel((grid[:, None] - xs[None, c:c+4096]) / eta).sum(axis=1)
            est /= N * eta
            exact = np.exp(-(grid - X0 - SIG0 * w0[0])**2 / (2*var)) / np.sqrt(2*np.pi*var)
            e.append(np.max((est - exact)**2))
        errs_d.append(float(np.sqrt(np.mean(e)))); print("dens N", N, errs_d[-1])
    sd = float(np.polyfit(np.log2(Ns), np.log2(errs_d), 1)[0])
    res["dens"] = {"N": Ns, "err": errs_d, "slope": sd}
    fig, ax = plt.subplots(figsize=(2.6, 2.3))
    ax.plot(np.log2(Ns), np.log2(errs_d), "o-", ms=3, color="#2b6cb0")
    ax.set_xlabel(r"$\log_2 N$"); ax.set_ylabel(r"$\log_2 e^{\mathrm{dens}}_N$"); ax.grid(True)
    save(fig, "OU_density.pdf")
    print(json.dumps({k: {kk: v for kk, v in d.items() if "slope" in kk} for k, d in res.items()}))
    if not QUICK:
        json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
