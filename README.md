# A particle method for the McKean-Vlasov equation with common noise

Code to reproduce the numerical experiments and figures of the paper

> *A particle method for the McKean-Vlasov equation with common noise, with applications to systemic risk and gas dispersion* (submitted).

The paper studies the Euler scheme and an interacting particle approximation of McKean-Vlasov SDEs with common noise,
in which the drift and diffusion depend on the conditional law of the solution given the common noise.
Three examples are implemented:

| Folder | Example | Paper | Figures |
|---|---|---|---|
| [`code/ou`](code/ou) | Conditional Ornstein-Uhlenbeck process (exact solution): errors in N and h, density estimation | Section 3.1 | `OU_*.pdf` |
| [`code/interbank`](code/interbank) | Risk-sensitive mean-field game interbank model (Ren and Firoozi, 2024): convergence in N, systemic-risk measure | Section 3.2 | `IB_*.pdf` |
| [`code/prairie_grass`](code/prairie_grass) | Lagrangian gas dispersion, validated on the Project Prairie Grass field data (Barad, 1958): validation, convergence, exceedance probabilities | Section 3.3 | `PG_*.pdf` |

## Installation

Python ≥ 3.9 with NumPy, SciPy and Matplotlib:

```bash
pip install -r requirements.txt
```

Tested with Python 3.9.6, NumPy 2.0.2, SciPy 1.13.1, Matplotlib 3.9.2.

## Reproducing the figures

Each script writes its figures to `figures/` and its numerical results to `data/`.
Each accepts `--quick` for a fast smoke test with small sample sizes.

```bash
cd code/ou && python run_ou.py                    # ~3.5 min
cd code/interbank && python run_interbank.py      # ~25 s
cd code/prairie_grass && python download_data.py && python pg_data.py && python calibrate_Tv.py \
  && python run_validation.py && python run_convergence.py && python run_exceedance.py   # ~35 min
```

Run times are for a laptop (Apple M3). All random number generators are seeded,
so the results are reproducible. The figures of the paper are included in `figures/`.
See the README of each folder for the details and parameters.

## Repository layout

```
code/            simulation scripts, one folder per example
data/            raw data (Prairie Grass) and saved numerical results
figures/         figures of the paper (PDF)
```

## Data

The Prairie Grass concentration data are digitisations of Barad (1958) by J. S. Irwin (harmo.org) and are included in
`data/prairie_grass/raw/`. The run meteorology compiled by L. Janicke is not redistributed and is downloaded by
`code/prairie_grass/download_data.py`. Sources and consistency checks are documented in
[`data/prairie_grass/README.md`](data/prairie_grass/README.md).

## Citation

If you use this code, please cite the paper (reference to be added upon publication).

## License

Code: MIT License (see [`LICENSE`](LICENSE)). The Prairie Grass data remain subject to the conditions of their original sources.
