# Methodology (describes exactly what the code does)

## Universe and data (Stage 1)
14 Direct-Plan, Growth-option Flexi Cap schemes (`universe.py`). Each AMFI code is checked at run time against the
provider's scheme name and category (AMC name, Flexi Cap, Direct, Growth; IDCW, Regular, FoF, debt, international rejected;
missing names rejected). In strict mode any rejection or fetch failure makes the data unavailable (HTTP 503).
Per fund, returns are computed from the fund's own observed NAVs (`pct_change(fill_method=None)`); returns across gaps
over 7 calendar days or beyond 15% in a day are excluded and counted, never replaced by zero. Estimation window: last
1,260 trading days. Funds with under 252 valid returns are excluded and flagged.

Fund statistics (`fund_metrics.py`, raw: no capping, flooring or shrinkage): CAGR (log-daily and calendar), volatility
std(r) sqrt(252), Sharpe (CAGR - 6.5%) / vol, Sortino with downside deviation, maximum drawdown on observed NAV, beta and
Jensen alpha against a Nifty 50 index-fund proxy (identity validated; beta/alpha reported unavailable if it fails).
Each fund's observation count, window and missing-day statistics are in `/api/data-quality`.

## Optimisation inputs (Stage 2)
Expected returns: log-daily CAGR per fund, capped at 30% **for estimation only** (flagged; raw values are displayed
uncapped), shrunk 25% toward 12%. Covariance: pairwise-complete sample covariance (at least 60 overlapping returns per pair),
symmetrised, variance-preserving positive-definite repair (eigenvalue clipping of the correlation matrix), Ledoit-Wolf-type
shrinkage. Objective: maximise R_p - 0.08 HHI - 0.30 x 0.002 x turnover (turnover against equal weights).
Constraints: sum w = 1; 3% <= w_i <= 25%; equity share in [50%, 90%]; portfolio volatility <= 10% where
portfolio variance uses the sleeve variance E^2 w'Sw plus assumed defensive volatilities (debt 4%, gold 15%, cash 0.5%) and
assumed correlations (-0.10, +0.05, 0.00). Multi-start SLSQP (randomised starts to avoid local optima; this is not the
Monte Carlo component). Fallbacks: minimum-volatility weights, then lower equity in 0.5 pp steps; every candidate is projected
to the bounds, rounded and re-checked. If nothing satisfies all constraints the API returns HTTP 422. `verify.py`
recomputes the weights' constraints and the volatility from a 4x4 covariance matrix and is attached to each response.

## Dynamic allocation (Stage 3)
z = mean of (P/E - 22)/5 and (P/B - 3.2)/0.6 (fixed approved constants: a full-sample assumption, not estimated per date).
E_target = clip(0.70 - 0.10 clip(z, -2, 2), 0.50, 0.90); the remainder is split between debt, gold and cash by z.
"Target" equity and "final" equity (after the 10% volatility check) are reported separately.

## Historical scenario 2014-2024 (`scenario.py`, `perf.py`)
Equity leg: Nifty 50 Total Returns Index (imported). Defensive legs: imported gold, debt and cash daily series.
All four are put on their common observation dates (no filling); a return spans the actual interval between consecutive
common dates. Decision on 31 December of Y-1 using the last P/E and P/B on or before that date (at most 10 days old) and the
trailing 3 years of daily data for the volatility check (full 4x4 covariance of the four series). Weights are held from the
first observation of year Y, drift, and reset at the next decision. Comparators: Nifty 50 TRI (buy and hold) and static
70/18/10/2 rebalanced on the same dates. Wealth starts at 100; drawdown is computed at every daily observation; CAGR over
calendar years/365.25, volatility with the empirical observations per year, Sharpe (CAGR - 6.5%)/vol, Sortino with downside deviation.
Limits: equity leg is the index, not the fund sleeve (the funds lack ten-year daily histories); no costs or taxes;
one historical path.

## Monte Carlo, hypotheses
See `docs/MONTE_CARLO.md` and `docs/HYPOTHESES.md`.
