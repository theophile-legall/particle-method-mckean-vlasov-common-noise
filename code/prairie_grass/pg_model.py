"""Lagrangian stochastic dispersion model of McKean-Vlasov type with common noise,
simulated with the Euler scheme + particle method of the paper.

State of a particle: X = (x, y, z, v, w) in R^5
    x : downwind position,  y : crosswind position,  z : height (unreflected),
    v : crosswind velocity, w : vertical velocity.

    dx = U(z) dt
    dy = v dt
    dz = w dt
    dv = [ -(v - m(mu))/T_v - m(mu)/T_M ] dt + sqrt(2/T_v) s_v dW^1 + sqrt(2/T_M) s_m dW^0
    dw = -phi_R(w) g(z) dt + s_w sqrt(2 g(z)) dW^2

with m(mu) = int v' mu(dx'), mu = L^1(X_t) the conditional law given W^0,
U(z) = (u*/kappa) [ln(1 + zeta/z0) - psi_m(zeta/L)],  zeta = sqrt(z^2 + delta^2),
g = 1/T_w,  T_w(z) = T_max tau(zeta) / (T_max + tau(zeta)),
tau(zeta) = 2 kappa u* zeta / (s_w^2 phi_h(zeta/L)),  phi_R(w) = R tanh(w/R).

Every coefficient is even in z and the (z, w) dynamics are invariant under
(z, w) -> (-z, -w), so the ground (perfect reflection) is handled by the image
method in the concentration estimator; the coefficients are globally Lipschitz.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

KAPPA = 0.4


def psi_m(s):
    """Integrated stability function for momentum (Businger-Dyer)."""
    s = np.asarray(s, dtype=float)
    out = np.empty_like(s)
    st = s >= 0
    out[st] = -5.0 * s[st]
    xs = (1.0 - 16.0 * s[~st]) ** 0.25
    out[~st] = (2 * np.log((1 + xs) / 2) + np.log((1 + xs**2) / 2)
                - 2 * np.arctan(xs) + np.pi / 2)
    return out


def phi_h(s):
    s = np.asarray(s, dtype=float)
    return np.where(s >= 0, 1.0 + 5.0 * s, (1.0 - 16.0 * np.minimum(s, 0.0)) ** -0.5)


@dataclass
class Params:
    ustar: float          # friction velocity (m/s)
    L: float              # Obukhov length (m)
    sigma_tot: float      # total crosswind velocity std (m/s), = U sigma_theta
    beta: float = 0.5     # share of crosswind variance carried by the common noise
    T_v: float = 60.0     # Lagrangian time scale of crosswind turbulence (s)
    T_M: float = 120.0    # time scale of the large-scale (common) fluctuation (s)
    z0: float = 0.006     # roughness length (m)
    delta: float = 0.25   # regularisation length near the ground (m)
    T_max: float = 100.0  # upper bound on the vertical Lagrangian time scale (s)
    R_factor: float = 5.0  # saturation level of phi_R, in units of sigma_w
    z_src: float = 0.46

    @property
    def sigma_w(self):
        if self.L > 0:
            return 1.25 * self.ustar
        return 1.25 * self.ustar * (1.0 - 3.0 * 2.0 / self.L) ** (1.0 / 3.0)

    @property
    def sigma_v(self):
        return math.sqrt(1.0 - self.beta) * self.sigma_tot

    @property
    def sigma_m(self):
        return math.sqrt(self.beta) * self.sigma_tot

    @property
    def R(self):
        return self.R_factor * self.sigma_w

    # ---- coefficients -------------------------------------------------
    def U(self, z):
        zeta = np.sqrt(z * z + self.delta**2)
        return self.ustar / KAPPA * (np.log1p(zeta / self.z0) - psi_m(zeta / self.L))

    def g(self, z):
        zeta = np.sqrt(z * z + self.delta**2)
        tau = 2 * KAPPA * self.ustar * zeta / (self.sigma_w**2 * phi_h(zeta / self.L))
        Tw = self.T_max * tau / (self.T_max + tau)
        return 1.0 / Tw


def lipschitz_constants(p: Params, zmax=2000.0, n=400001):
    """Numerical sup-norms entering the Lipschitz constant (sanity check)."""
    z = np.linspace(0.0, zmax, n)
    dz = z[1] - z[0]
    U, g = p.U(z), p.g(z)
    sg = np.sqrt(g)
    return {"sup|U'|": np.max(np.abs(np.diff(U))) / dz,
            "sup g": g.max(), "inf g": g.min(),
            "sup|g'|": np.max(np.abs(np.diff(g))) / dz,
            "sup|(sqrt g)'|": np.max(np.abs(np.diff(sg))) / dz,
            "1/T_v": 1 / p.T_v, "1/T_M": 1 / p.T_M}


class Increments:
    """Gaussian increments on a fine grid, re-used on coarser grids (same paths)."""

    def __init__(self, rng, R, N, M):
        self.Z1 = rng.standard_normal((M, R, N))
        self.Z2 = rng.standard_normal((M, R, N))
        self.Z0 = rng.standard_normal((M, R, 1))
        self.M = M

    def coarse(self, k):
        """Increments for the grid with step k*h, normalised to N(0,1)."""
        M = self.M // k
        f = lambda Z: Z[: M * k].reshape(M, k, *Z.shape[1:]).sum(1) / math.sqrt(k)
        return f(self.Z1), f(self.Z2), f(self.Z0)


def simulate(p: Params, N, R, T, M, rng=None, arcs=(), incr=None, keep_path=None,
             init=None):
    """Euler scheme + particle method, R independent common-noise paths of N particles.

    Returns a dict with plane-crossing records for each arc (y, z, 1/U per particle,
    NaN if the particle did not reach the arc) and optionally the full path of the
    first `keep_path` particles at the grid times.
    """
    h = T / M
    if incr is None and rng is None:
        rng = np.random.default_rng()
    if init is None:
        rng0 = np.random.default_rng(0) if rng is None else rng
        v = p.sigma_v * rng0.standard_normal((R, N))
        w = p.sigma_w * rng0.standard_normal((R, N))
    else:
        v, w = (a.copy() for a in init)
    x = np.zeros((R, N))
    y = np.zeros((R, N))
    z = np.full((R, N), p.z_src)

    arcs = tuple(arcs)
    cross = {a: [np.full((R, N), np.nan) for _ in range(3)] for a in arcs}
    path = None
    if keep_path:
        path = np.empty((M + 1, 5, R, keep_path))
        path[0] = np.stack([x, y, z, v, w])[:, :, :keep_path]

    av, aw = math.sqrt(2 / p.T_v) * p.sigma_v, p.sigma_w * math.sqrt(2.0)
    am = math.sqrt(2 / p.T_M) * p.sigma_m
    sh = math.sqrt(h)
    Rsat = p.R
    for m in range(M):
        if incr is not None:
            z1, z2, z0 = incr[0][m], incr[1][m], incr[2][m]
        else:
            z1 = rng.standard_normal((R, N))
            z2 = rng.standard_normal((R, N))
            z0 = rng.standard_normal((R, 1))
        mean_v = v.mean(axis=1, keepdims=True)          # m(mu^N_{t_m})
        Uz = p.U(z)
        gz = p.g(z)
        xn = x + h * Uz
        yn = y + h * v
        zn = z + h * w
        vn = (v + h * (-(v - mean_v) / p.T_v - mean_v / p.T_M)
              + sh * av * z1 + sh * am * z0)
        wn = w - h * Rsat * np.tanh(w / Rsat) * gz + sh * aw * np.sqrt(gz) * z2
        for a in arcs:
            hit = (x < a) & (xn >= a)
            if hit.any():
                lam = (a - x[hit]) / (xn[hit] - x[hit])
                cross[a][0][hit] = y[hit] + lam * (yn[hit] - y[hit])
                cross[a][1][hit] = z[hit] + lam * (zn[hit] - z[hit])
                cross[a][2][hit] = 1.0 / Uz[hit]
        x, y, z, v, w = xn, yn, zn, vn, wn
        if keep_path:
            path[m + 1] = np.stack([x, y, z, v, w])[:, :, :keep_path]
    return {"cross": cross, "path": path, "final": (x, y, z, v, w)}


def gauss(u, eta):
    return np.exp(-0.5 * (u / eta) ** 2) / (math.sqrt(2 * math.pi) * eta)


def concentration(cr, yr, zr=1.5, eta_y=None, eta_z=None):
    """Conditional (given W^0) normalised concentration C/Q (s/m^3) at (yr, zr) on
    the plane x = arc, for each common-noise path. yr: array of receptor offsets.

    c(y, zr) = (1/N) sum_i (1/U_i) K(y - Y_i) [K(zr - Z_i) + K(zr + Z_i)]
    (image term = perfect reflection at the ground).
    """
    Y, Zc, iU = cr
    N = Y.shape[1]
    ok = ~np.isnan(Y)
    Y = np.where(ok, Y, 0.0)
    Zc = np.where(ok, Zc, 1e9)
    iU = np.where(ok, iU, 0.0)
    if eta_y is None:
        sy = np.nanstd(np.where(ok, Y, np.nan), axis=1, keepdims=True)
        eta_y = 1.06 * sy * N ** -0.2
    if eta_z is None:
        sz = np.sqrt(np.nanmean(np.where(ok, Zc, np.nan) ** 2, axis=1, keepdims=True))
        eta_z = np.minimum(1.06 * sz * N ** -0.2, 0.5)
    wz = iU * (gauss(zr - Zc, eta_z) + gauss(zr + Zc, eta_z))      # (R, N)
    yr = np.atleast_1d(yr)
    out = np.empty((Y.shape[0], yr.size))
    for j, yy in enumerate(yr):
        out[:, j] = np.mean(wz * gauss(yy - Y, eta_y), axis=1)
    return out


def cy_over_q(cr, zr=1.5, eta_z=None):
    Y, Zc, iU = cr
    N = Y.shape[1]
    ok = ~np.isnan(Y)
    Zc = np.where(ok, Zc, 1e9)
    iU = np.where(ok, iU, 0.0)
    if eta_z is None:
        sz = np.sqrt(np.nanmean(np.where(ok, cr[1], np.nan) ** 2, axis=1, keepdims=True))
        eta_z = np.minimum(1.06 * sz * N ** -0.2, 0.5)
    return np.mean(iU * (gauss(zr - Zc, eta_z) + gauss(zr + Zc, eta_z)), axis=1)
