"""Calibration of the single global constant T_v (crosswind Lagrangian time scale)
against the plume widths sigma_y measured on the arcs of the 44 runs that have
meteorology, using the closed-form variance of y(t) under the model:

  y(t) = int_0^t v'_s ds + int_0^t m_s ds,
  v' stationary OU(sigma_v, T_v),  m OU(sigma_m, T_M) with m_0 = 0 (common noise),
  Var y(t) = 2 s_v^2 T_v^2 (t/T_v - 1 + e^{-t/T_v})
           + 2 s_m^2 T_M [t - 2 T_M (1 - e^{-t/T_M}) + T_M/2 (1 - e^{-2t/T_M})],

with travel time t = x / U.  Usage: python calibrate_Tv.py
"""
import json
import math
import os

import numpy as np
from scipy.optimize import minimize_scalar

import pg_common as pc
import pg_data


def var_y(t, s_v, T_v, s_m, T_M):
    a = 2 * s_v**2 * T_v**2 * (t / T_v - 1 + np.exp(-t / T_v))
    b = 2 * s_m**2 * T_M * (t - 2 * T_M * (1 - np.exp(-t / T_M))
                             + T_M / 2 * (1 - np.exp(-2 * t / T_M)))
    return a + b


def observations():
    arcs, met = pg_data.read_arcs(), pg_data.read_met()
    obs = []
    for run, mt in sorted(met.items()):
        if run not in arcs or math.isnan(mt.ustar) or math.isnan(mt.L):
            continue
        for r, a in arcs[run].items():
            c = a.conc_corr
            # keep arcs where the plume is captured (edges < 10% of the peak)
            if len(c) < 5 or max(c[0], c[-1]) > 0.1 * c.max():
                continue
            obs.append((run, r, mt.u, mt.u * math.radians(mt.sigt), a.sigma_y()))
    return obs


def fit(beta=0.5, T_M=pc.T_M):
    obs = observations()

    def loss(logT):
        T_v = math.exp(logT)
        e = []
        for run, r, U, s_tot, sy in obs:
            s_v, s_m = math.sqrt(1 - beta) * s_tot, math.sqrt(beta) * s_tot
            e.append(0.5 * math.log(var_y(r / U, s_v, T_v, s_m, T_M)) - math.log(sy))
        return float(np.mean(np.square(e)))

    res = minimize_scalar(loss, bounds=(math.log(1.0), math.log(2000.0)), method="bounded")
    return math.exp(res.x), math.sqrt(res.fun), len(obs)


if __name__ == "__main__":
    out = {}
    for beta in (0.0, 0.25, 0.5, 0.75):
        T_v, rmse, n = fit(beta)
        out[str(beta)] = T_v
        print(f"beta={beta:4.2f}: T_v = {T_v:7.1f} s, rms log error = {rmse:.3f} ({n} arcs)")
    with open(os.path.join(pg_data.PROC, "Tv_calibration.json"), "w") as f:
        json.dump(out, f, indent=1)
