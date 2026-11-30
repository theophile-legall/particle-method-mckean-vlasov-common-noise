"""Shared settings: model parameters for a given run, plotting style."""
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import pg_data  # noqa: E402
import pg_model as pm  # noqa: E402

FIGDIR = os.path.join(pg_data.ROOT, "figures"); os.makedirs(FIGDIR, exist_ok=True)
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6"]
MARKERS = ["o", "s", "^", "D", "v"]
BETA = 0.5
T_M = 120.0
MG_PER_M3_TO_PPM = 24.45 / 64.07   # SO2 at 25 C, 1 atm
AEGL2_PPM, AEGL3_10MIN_PPM = 0.75, 30.0   # EPA AEGL program, final values


def T_v(beta=BETA):
    f = os.path.join(pg_data.PROC, "Tv_calibration.json")
    with open(f) as fh:
        return json.load(fh)[str(beta)]


def params(run, beta=BETA, met=None):
    met = pg_data.read_met() if met is None else met
    m = met[run]
    return pm.Params(ustar=m.ustar, L=m.L, sigma_tot=m.u * math.radians(m.sigt),
                     beta=beta, T_v=T_v(beta), T_M=T_M)


def time_grid(p, xmax=800.0, h_max=0.1):
    """Horizon long enough for all particles to cross x = xmax and a step that
    resolves the smallest vertical time scale 1/sup g."""
    T = 2.5 * xmax / float(p.U(2.0))
    h = min(h_max, 0.5 / float(p.g(0.0)))
    M = int(math.ceil(T / h))
    return T, M


def style():
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 7.5,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.linewidth": 0.6,
        "lines.linewidth": 1.4, "axes.spines.top": False, "axes.spines.right": False,
        "grid.color": "#d9d9d6", "grid.linewidth": 0.5, "pdf.fonttype": 42,
        "font.family": "serif", "mathtext.fontset": "cm",
    })


def save(fig, name):
    path = os.path.join(FIGDIR, name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)
