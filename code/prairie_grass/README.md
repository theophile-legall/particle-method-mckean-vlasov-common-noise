# Prairie Grass application (Section 3.3 of the paper)

Run from this folder, in this order:

    python download_data.py    # fetch the run meteorology (janicke_prairie.txt) into data/prairie_grass/raw/
    python pg_data.py          # parse raw data -> data/prairie_grass/processed/*.csv, consistency check
    python calibrate_Tv.py     # fit T_v on measured sigma_y -> processed/Tv_calibration.json
    python run_validation.py   # 44 runs, N=2^12, R=32 (~20 min) -> figures/PG_validation_{scatter,profiles}.pdf
    python run_convergence.py  # run 37, errors in N and h (~2 min) -> figures/PG_convergence_{N,h}.pdf
    python run_exceedance.py   # run 37, R=512, N=2^12, beta in {0,.25,.5} (~10 min) -> figures/PG_exceedance_{threshold,offset}.pdf

Each script accepts `--quick` (small N, R) and the last two accept `--plot` (replot from the
saved results in `data/prairie_grass/processed/`, no simulation). Model: `pg_model.py`; shared
settings (beta = 0.5, T_M = 120 s, AEGL thresholds, plotting style): `pg_common.py`.
Data sources and consistency checks: `data/prairie_grass/README.md`.
