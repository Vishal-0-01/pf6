# Monte Carlo methodology

Purpose: distribution of forward portfolio outcomes for the framework's allocation. A SIMULATION, not historical performance.

* Assets: equity sleeve (optimised fund weights), debt, gold, cash. Allocation from the valuation rule and optimiser
  (default valuation inputs: latest imported P/E and P/B, else neutral z = 0, stated in the output). Constraints asserted:
  equity 50-90%, weights sum to 1 (4-dp rounding residue normalised), fund weights 3-25%.
* Steps: monthly, 12 x horizon steps; simple returns drawn jointly from N(mu/12, Sigma/12), i.i.d. months. Cholesky of Sigma
  (repaired to positive definite while preserving variances). Rebalanced to target weights every 12 months. Start value 100.
* Equity sleeve: variance w'Sigma_funds w from the fund NAV covariance; mean = expected sleeve CAGR (shrunk) + sigma^2/2 as
  arithmetic mean. Sensitivity run "unshrunk" uses raw historical CAGRs.
* Debt, gold, cash and correlations: if the benchmark datasets are imported, annualised arithmetic mean and volatility
  and the 4x4 correlation matrix come from their common daily returns (Nifty 50 TRI stands in for the sleeve in the
  correlations); otherwise the model's assumed constants are used and the output says `assumed_constants`.
* Outputs per horizon (1, 3, 5, 10 years): percentiles 5/25/50/75/95 and mean of terminal wealth and of CAGR, probability
  of loss and of finishing below the risk-free compounding, maximum-drawdown distribution (monthly path) with
  P(MDD >= 10/20/30%), 40-bin histogram/density, standard error of the mean.
* Reproducibility: numpy `default_rng`; default seed 20260825 (horizon h uses seed + h); default 10,000 paths (cap 50,000).
  `/api/montecarlo?paths=&seed=&pe=&pb=` re-runs.
* Limitations: normal i.i.d. returns (no fat tails, volatility clustering or regime change); parameters are estimates;
  monthly drawdowns understate intra-month drawdowns; no costs or taxes; mean returns are uncertain and shrunk, not forecasts.
