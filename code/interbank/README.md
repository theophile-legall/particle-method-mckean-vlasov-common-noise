# Interbank example (Section 3.2 of the paper)

    python run_interbank.py           # ~25 s -> figures/IB_convergence.pdf, IB_paths.pdf, IB_systemic.pdf, data/interbank/results.json
    python run_interbank.py --quick   # smoke test (small N)

Risk-sensitive mean-field game of Ren and Firoozi (2024). Model and parameters
(a=10, sigma=3, rho=0.5, gamma=q=xi=b=1, T=1, M=100, X_0=0): `ib_model.py`.
The Riccati system is solved backward from T with `scipy.integrate.solve_ivp`, then reordered forward in time.
The convergence error is the error e^IB_N of Section 3.2, averaged over 30 experiments.
