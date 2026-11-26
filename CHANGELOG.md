# Change log

## Revision 3 (dissertation-ready framework)
Removed
* The walk-forward backtest and its endpoints (`run_walk_forward_backtest`, `/api/backtest-walkforward`).
* The proxy-return "simulated scenario" (`run_performance_backtest`) and the hard-coded, unverified annual tables
  (`NIFTY_HISTORY`, `NIFTY_ANNUAL_RETURNS`, `GOLD_ANNUAL_RETURNS`, `DEBT_ANNUAL_RETURNS`, `CASH_ANNUAL_RETURNS`).
Added
* `datasets.py`, `tools/build_dataset.py`, `data/README.md`: imported benchmark datasets with source, retrieval date, range,
  observation count and SHA-256; checksum verified at load; included in the cache fingerprint. No market data shipped.
* `perf.py`: one metric convention; wealth from 100; drawdown at every observation; calendar-year returns.
* `scenario.py`: 2014-2024 historical scenario on actual daily data; decision-date valuation (no look-ahead); trailing 3-year
  volatility check with target vs final equity reported; dynamic, target-only, static 70/18/10/2 and Nifty 50 TRI.
* `montecarlo.py`: 10,000-path monthly multivariate-normal simulation, horizons 1/3/5/10 y, percentiles, loss and drawdown
  probabilities, histograms, seeds, parameter-source labelling, allocation-constraint assertions.
* `hypotheses.py`: H1, H2, H3 with pre-declared verdict rules, bootstrap CIs, hold-out.
* `verify.py`: independent re-computation of weights constraints and volatility, attached to `/api/optimize`.
* Endpoints `/api/scenario`, `/api/hypotheses`, `/api/montecarlo`, `/api/allocation-history`, `/api/datasets`.
* Frontend: Historical Scenario (growth and drawdown), Hypotheses and Monte Carlo tabs; fund table now shows raw CAGR,
  volatility, Sharpe, Sortino, max drawdown (uncapped) with observation counts in tooltips.
Fixed
* `/api/optimize` would have returned HTTP 500 because the new verification block produced numpy booleans (found by tests).
* Monte Carlo rejected the optimiser's 4-decimal rounded asset weights (sum 1.0001); now accepted within 2e-4 and normalised.
Unchanged: universe validation, NAV preprocessing, covariance repair, optimiser, caching and synthetic-data policy
(see earlier revisions below).

## Revision 2: covariance robustness
Non-finite covariance rejected with a clear error; `cov_health`, `repair_covariance` (variance-preserving PD repair),
multi-driver eigenvalue fallback; the earlier per-window walk-forward handling is superseded by Revision 3.

## Revision 1
Per-fund returns without forward-fill, scheme identity validation, raw fund metrics, feasibility-checked optimiser,
fingerprinted cache, explicit synthetic opt-in.
