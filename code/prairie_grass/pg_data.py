"""Parsing of the Project Prairie Grass (1956) data files.

The raw files are treated as untrusted *data*: they are read as plain text and
parsed field by field with ``float``/``int``; nothing in them is ever executed.

Sources (see data/prairie_grass/README.md):
  * PGARCS.txt, PGrassTABLE_5_4.TXT : digitisation of Barad (1958), Vol. I/II,
    by J. S. Irwin, https://harmo.org/jsirwin/PrairieGrassDiscussion.html
  * janicke_prairie.txt : run-by-run meteorology (u*, L, sigma_theta, ...),
    https://janicke.de/en/download-data.html (after Barad 1958 and
    Hanna, Chang & Strimaitis 1990).
"""
from __future__ import annotations

import csv
import math
import os
from dataclasses import dataclass, field

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RAW = os.path.join(ROOT, "data", "prairie_grass", "raw")
PROC = os.path.join(ROOT, "data", "prairie_grass", "processed")

ARCS = (50.0, 100.0, 200.0, 400.0, 800.0)
Z0 = 0.006          # roughness length of the site (m), PGrassTTUU.txt header
Z_SOURCE = 0.46     # release height (m)
Z_RECEPTOR = 1.5    # sampling height on the arcs (m)


def _lines(name):
    with open(os.path.join(RAW, name), "r", encoding="latin-1") as f:
        return [ln.rstrip("\r\n") for ln in f]


@dataclass
class Arc:
    run: int
    radius: float
    q: float                      # emission rate (g/s)
    theta: np.ndarray             # azimuth of samplers (deg)
    conc: np.ndarray              # concentration (mg/m^3), uncorrected
    corr: float = 1.0             # evaporative-loss factor (Table 5.4)

    @property
    def conc_corr(self):
        return self.corr * self.conc

    def y(self):
        """Crosswind coordinate (m) along the arc, centred at the centroid."""
        s = self.radius * np.deg2rad(self.theta)
        c = self.conc_corr
        yc = np.sum(s * c) / np.sum(c)
        return s - yc

    def cy(self):
        """Crosswind-integrated concentration (mg/m^2), trapezoidal rule."""
        s = self.radius * np.deg2rad(self.theta)
        return float(np.trapezoid(self.conc_corr, s))

    def sigma_y(self):
        y, c = self.y(), self.conc_corr
        return float(np.sqrt(np.sum(y**2 * c) / np.sum(c)))


def read_arcs():
    """Return dict run -> dict radius -> Arc, from PGARCS.txt."""
    lines = _lines("PGARCS.txt")
    out: dict[int, dict[float, Arc]] = {}
    i = 1  # first line is a title
    while i < len(lines):
        head = lines[i].split(",")
        if len(head) != 5 or "/" not in head[2]:
            i += 1
            continue
        run, radius = int(head[0]), float(head[4])
        info = [t.strip() for t in lines[i + 1].split(",")]
        n = int(info[0])
        q = float(info[7])
        theta, conc = [], []
        for k in range(n):
            f = lines[i + 2 + k].split()
            if len(f) != 4:
                raise ValueError(f"bad sampler line {i + 2 + k}: {lines[i + 2 + k]!r}")
            theta.append(float(f[0]))
            conc.append(float(f[3]))
            if abs(float(f[2]) - radius) > 1e-6:
                raise ValueError("radius mismatch")
        # samplers are listed in azimuthal order; remove the 360-degree wrap
        th = np.rad2deg(np.unwrap(np.deg2rad(np.array(theta))))
        out.setdefault(run, {})[radius] = Arc(run, radius, q, th, np.array(conc))
        i += 2 + n
    # evaporative-loss correction factors (blank = missing -> keep 1.0)
    for ln in _lines("PGrassTABLE_5_4.TXT"):
        f = ln.split()
        if not f or not f[0].isdigit():
            continue
        run = int(f[0])
        # fixed-width columns: 9 chars per arc after the run number
        for j, r in enumerate(ARCS):
            tok = ln[8 + 9 * j: 17 + 9 * j].strip()
            if tok and run in out and r in out[run]:
                out[run][r].corr = float(tok)
    return out


@dataclass
class Met:
    run: int
    u: float          # mean wind speed (m/s) as tabulated
    sigt: float       # std of wind direction over the run (deg)
    q: float          # emission rate (g/s)
    ustar: float      # friction velocity (m/s)
    L: float          # Monin-Obukhov length (m)
    zi: float         # mixing height (m), nan if missing
    cq: dict = field(default_factory=dict)    # tabulated C/Q (s/m^3) by arc
    cyq: dict = field(default_factory=dict)   # tabulated Cy/Q (s/m^2) by arc


# fixed-width layout of janicke_prairie.txt (0-based slices)
_COLS = {"exp": (0, 5), "u": (20, 26), "sigt": (26, 32), "h": (38, 45),
         "q": (45, 51), "ustar": (51, 57), "L": (63, 70)}


def _num(s):
    s = s.strip()
    return float(s) if s else math.nan


def read_met():
    out = {}
    for ln in _lines("janicke_prairie.txt"):
        f = ln.split()
        if len(f) < 10 or not f[0].isdigit() or "-1956" not in ln:
            continue
        rec = {k: _num(ln[a:b]) for k, (a, b) in _COLS.items()}
        m = Met(int(rec["exp"]), rec["u"], rec["sigt"], rec["q"], rec["ustar"],
                rec["L"], rec["h"])
        tail = ln[99:]
        for j, r in enumerate(ARCS):
            blk = tail[29 * j: 29 * (j + 1)]
            m.cq[r] = _num(blk[0:12])
            m.cyq[r] = _num(blk[12:22])
        out[m.run] = m
    return out


def write_processed():
    os.makedirs(PROC, exist_ok=True)
    arcs, met = read_arcs(), read_met()
    with open(os.path.join(PROC, "arc_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "radius_m", "Q_gs", "corr", "Cmax_over_Q_sm3",
                    "Cy_over_Q_sm2", "sigma_y_m", "Cmax_over_Q_tab", "Cy_over_Q_tab"])
        for run in sorted(arcs):
            for r, a in sorted(arcs[run].items()):
                cq = a.conc_corr.max() * 1e-3 / a.q
                cyq = a.cy() * 1e-3 / a.q
                mt = met.get(run)
                w.writerow([run, r, a.q, a.corr, f"{cq:.4e}", f"{cyq:.4e}",
                            f"{a.sigma_y():.2f}",
                            "" if mt is None else mt.cq[r],
                            "" if mt is None else mt.cyq[r]])
    with open(os.path.join(PROC, "met.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "U_ms", "sigma_theta_deg", "Q_gs", "ustar_ms", "L_m", "zi_m"])
        for run in sorted(met):
            m = met[run]
            w.writerow([run, m.u, m.sigt, m.q, m.ustar, m.L, m.zi])


if __name__ == "__main__":
    write_processed()
    arcs, met = read_arcs(), read_met()
    print(f"{len(arcs)} runs with arc data, {len(met)} runs with meteorology")
    # consistency check against the independently tabulated C/Q, Cy/Q
    rat_c, rat_cy = [], []
    for run, m in met.items():
        for r in ARCS:
            if run in arcs and r in arcs[run]:
                a = arcs[run][r]
                if not math.isnan(m.cq[r]):
                    rat_c.append(a.conc.max() * 1e-3 / a.q / m.cq[r])
                if not math.isnan(m.cyq[r]):
                    rat_cy.append(a.cy() * 1e-3 / a.q / m.cyq[r])
    print("C/Q  ratio (ours, uncorrected / tabulated): median %.3f, IQR [%.3f, %.3f]"
          % tuple(np.percentile(rat_c, [50, 25, 75])))
    print("Cy/Q ratio (ours, uncorrected / tabulated): median %.3f, IQR [%.3f, %.3f]"
          % tuple(np.percentile(rat_cy, [50, 25, 75])))
