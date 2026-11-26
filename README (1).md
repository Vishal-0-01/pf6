# Flexi-Cap Portfolio Optimizer: multi-stage framework

Dissertation title: "Design and Development of a Multi-Stage Quantitative Portfolio Optimization Framework for
Mutual Fund Selection and Dynamic Multi-Asset Allocation Using Monte Carlo Simulation".
Research prototype by Vishal Singh. Not investment advice.

## Stages and where they live
| Stage | Content | Code |
|---|---|---|
| 1 Fund evaluation | 14 Direct-Growth Flexi Cap schemes; CAGR, volatility, Sharpe, Sortino, max drawdown, beta, alpha from actual NAVs; identity checks against provider scheme names | `universe.py`, `data_fetcher.py`, `fund_metrics.py` |
| 2 Constrained optimisation | Markowitz-type SLSQP, weights 3-25%, sum 1, 10% ceiling on the complete portfolio (incl. debt, gold, cash); feasibility re-checked after every step; independent verification in the API | `optimizer.py`, `verify.py` |
| 3 Dynamic allocation | Nifty 50 P/E and P/B z-score, 70% neutral equity, 50-90% range, debt/gold/cash split | `optimizer.py` (`valuation_z`, `equity_from_z`, `get_non_equity`) |
| Historical scenario 2014-2024 | Daily data, wealth index from 100, drawdown at every observation | `scenario.py`, `perf.py`, `datasets.py` |
| Monte Carlo | 10,000 monthly multivariate-normal paths, horizons 1/3/5/10 years | `montecarlo.py` |
| Hypotheses H1-H3 | Fixed verdict rules, bootstrap CI, hold-out | `hypotheses.py` |

## What is actual and what is not
| Output | Nature |
|---|---|
| Fund metrics, covariance | Actual historical NAVs (live provider; no synthetic fallback unless `ALLOW_SYNTHETIC=1`) |
| `/api/scenario`, H1, H3 | Actual daily benchmark data **that you import** (`data/`, see `data/README.md`). Without them: "not run / NOT EVALUATED" |
| `/api/montecarlo` | **Simulation**, never historical performance. Parameters labelled `historical_daily_data` or `assumed_constants` |
| Synthetic data | Labelled in every response and in the UI |

The delivered `data/` folder holds no market data (none could be retrieved or may be invented). Import the datasets
with `tools/build_dataset.py`; each import records source, retrieval date, range, observation count and SHA-256.

## Endpoints
`/health` `/api/funds` `/api/fund-metrics` `/api/data-quality` `/api/datasets` `/api/diagnostics`
`/api/optimize?pe=&pb=` (adds `independent_verification`) `/api/frontier` `/api/allocation-history` `/api/scenario`
`/api/hypotheses` `/api/montecarlo[?paths=&seed=&pe=&pb=]` `/api/meta`

## Run
```bash
pip install -r requirements.txt
python tools/build_dataset.py status            # which benchmark datasets are present / valid
python app.py                                   # http://localhost:5000
```
Environment: `STRICT_UNIVERSE` (1), `ALLOW_SYNTHETIC` (0), `CACHE_TTL_HOURS` (24), `DISABLE_CACHE` (0).
The cache fingerprint covers all source files, scheme codes, parameters and the imported datasets.
Frontend `API_BASE` (top of the script in `frontend/index.html`) points to the deployed backend.

## Tests
```bash
pip install -r requirements-dev.txt
pytest tests -q
CHARTJS_PATH=/path/to/chart.umd.js python tests/e2e_frontend.py     # headless-browser check
```
Tests use synthetic fixtures (`tests/fakes.py`, `tests/fixture_data.py`) to test logic, never to produce results.
Documents: `docs/METHODOLOGY.md`, `docs/MONTE_CARLO.md`, `docs/DATA_PROVENANCE.md`, `docs/HYPOTHESES.md`,
`docs/CHANGELOG.md`, `docs/TEST_RESULTS.txt`.
