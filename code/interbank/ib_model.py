"""Interbank market model of Ren and Firoozi (2024), Section 5: particle method with common noise.

Parameters: Section 3.2 of the paper.
Note: the Riccati system is solved backward from T,
so its solution is reordered forward in time before being used at t_m.
"""
import numpy as np
from scipy.integrate import solve_ivp

A, SIGMA, GAMMA, Q, XI, B = 10.0, 3.0, 1.0, 1.0, 1.0, 1.0
T, M, X0 = 1.0, 100, 0.0


def riccati(rho, M=M, T=T, a=A, sigma=SIGMA, gamma=GAMMA, q=Q, xi=XI, b=B):
    """(Pi, Lambda, Upsilon) of Ren et al. eq. (139)-(144), on the grid t_m = m T/M, m=0..M."""
    s2r = (sigma * rho) ** 2

    def system(t, y):
        Pi, Lam, Y, Del, Gam, Psi = y
        dPi = ((1 - sigma**2 / gamma) * Pi**2 + (2*a + 2*xi - 2/gamma * s2r * Lam) * Pi
               - 1/gamma * s2r * Lam**2 + xi**2 - q)
        dLam = ((1 - 1/gamma * s2r) * Lam**2 + (a + 2*Pi + xi - sigma**2/gamma * Pi - 1/gamma * s2r * Del) * Lam
                - (xi + a + 1/gamma * s2r) * Pi + q - xi**2)
        dY = ((Pi + Lam + a + xi - sigma**2/gamma * Pi + 1/gamma * s2r * Lam) * Y
              - (1/gamma * s2r * Gam + b) * Lam)
        dDel = (-(1/gamma) * s2r * Del**2 + 2*(Pi + Lam + 1/gamma * s2r * Del) * Del
                + (1 - sigma**2/gamma) * Lam**2 - 2*(xi + a)*Lam + q - xi**2)
        dGam = ((Pi + Lam - 1/gamma * s2r * (Lam + Del)) * Gam
                + (Y - b - sigma**2/gamma * Y) * Lam
                + (-xi - a + Del - 1/gamma * s2r * Del) * Y - b * Del)
        dPsi = ((1 - sigma**2/gamma) * Y**2 - 1/gamma * s2r * Gam**2 - sigma**2 * Pi - 2*s2r*Lam
                + 2*(Gam - 1/gamma * s2r * Gam - b) * Y - s2r * Del - 2*b*Gam)
        return [dPi, dLam, dY, dDel, dGam, dPsi]

    tgrid = np.linspace(0.0, T, M + 1)
    sol = solve_ivp(system, [T, 0.0], [q, -q, 0.0, q, 0.0, 0.0], t_eval=tgrid[::-1],
                    method="RK45", rtol=1e-10, atol=1e-12)
    assert sol.success
    Pi, Lam, Y = (sol.y[k][::-1] for k in range(3))   # forward in time: index m <-> t_m
    return Pi, Lam, Y


def simulate(rho, N, R, rng, M=M, T=T, keep_paths=False):
    """R independent particle systems of N banks (one path of W^0 each), Euler step h=T/M.
    The market state Xbar of Ren et al. eq. (145) is computed with the Euler scheme, driven by the same W^0.
    Returns X_T (R, N), the error max_m |mean_i X^i_{t_m} - Xbar_{t_m}|^2 (R,),
    and, if keep_paths, the particle paths (R, N, M+1)."""
    h = T / M
    Pi, Lam, Y = riccati(rho, M, T)
    x = np.full((R, N), X0)
    xbar = np.full(R, X0)
    err = np.zeros(R)
    paths = np.empty((R, N, M + 1)) if keep_paths else None
    if keep_paths:
        paths[:, :, 0] = x
    si, sc = SIGMA * np.sqrt(1 - rho**2) * np.sqrt(h), SIGMA * rho * np.sqrt(h)
    for m in range(M):
        z0 = rng.standard_normal(R)
        mu = x.mean(axis=1, keepdims=True)                     # mean of the empirical measure
        u = -((Pi[m] + XI) * x + (Lam[m] - XI) * mu + Y[m])    # optimal control u^{i,*}
        x = x + h * (A * (mu - x) + u + B) + si * rng.standard_normal((R, N)) + sc * z0[:, None]
        ubar = -((Pi[m] + Lam[m]) * xbar + Y[m])
        xbar = xbar + h * (ubar + B) + sc * z0
        err = np.maximum(err, (x.mean(axis=1) - xbar) ** 2)
        if keep_paths:
            paths[:, :, m + 1] = x
    return x, err, paths
