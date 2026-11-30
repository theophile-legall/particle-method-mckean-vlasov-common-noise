# Conditional Ornstein-Uhlenbeck example (Section 3.1 of the paper)

    python run_ou.py          # ~3.5 min -> figures/OU_convergence_N.pdf, OU_convergence_h.pdf, OU_density.pdf, data/ou/results.json
    python run_ou.py --quick  # smoke test (small N)

d=2 for the errors in N and h, d=1 for the density; x0=0, T=1, sigma=sigma0=sqrt(0.2), M=100, 30 experiments.
The exact solution is simulated jointly with the Brownian increments (exact Gaussian pair), and the
error in h uses the theoretical Euler scheme, whose conditional mean x0 + sigma0 W^0 is explicit.
