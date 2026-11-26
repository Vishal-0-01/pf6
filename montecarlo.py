"""
montecarlo.py - Monte Carlo simulation of forward portfolio wealth (a SIMULATION, not historical performance).

Model (every assumption is also returned by the API):
  assets            equity sleeve (optimised fund weights), debt, gold, cash
  step              one month; returns are simple returns drawn jointly from a multivariate normal
                    N(mu_a / 12, Sigma_a / 12)  (i.i.d. across months; no fat tails, no volatility clustering)
  equity sleeve     variance w' Sigma_funds w from the fund covariance (Ledoit-Wolf shrunk, from actual NAVs);
                    mean = the optimiser's expected sleeve return (shrunk historical CAGR) converted to an arithmetic
                    mean by + sigma^2 / 2.  Mode "historical_unshrunk" uses the raw historical CAGR instead.
  defensive assets  If the historical datasets (data/) are available: annualised arithmetic mean and volatility from the
                    daily series, and the 4x4 correlation matrix from the same daily returns (Nifty 50 TRI stands in for
                    the equity sleeve in the correlations). Otherwise the model's ASSUMED constants are used and the result
                    is labelled parameter_source = "assumed_constants" (not historical).
  allocation        weights [E, D, G, C] from the valuation rule / optimiser; E in [0.5, 0.9], sum 1 (asserted); each
                    sleeve fund weight in [3%, 25%] (asserted); rebalanced to target weights every 12 months.
  outputs           per horizon: terminal-wealth distribution (start 100), percentiles, probabilities of loss and of
                    falling short of the risk-free rate, maximum-drawdown distribution (monthly path), histogram.
  reproducibility   numpy default_rng(seed); n_paths; all returned.
"""
import numpy as np
import pandas as pd

import optimizer as OPT
import perf

DEFAULT_SEED = 20260825
DEFAULT_PATHS = 10000
DEFAULT_HORIZONS = (1, 3, 5, 10)
MAX_PATHS = 50000
PCTS = (5, 25, 50, 75, 95)
ALLOC_SUM_TOL = 2e-4      # the optimiser reports asset weights rounded to 4 decimals


def defensive_parameters(datasets):
    """Return (mu(4), sigma(4) for [TRI, debt, gold, cash], corr 4x4, info) from daily historical data, or None."""
    if not datasets or any(v["status"] != "ok" for v in datasets.values()):
        return None
    import scenario as SC
    lv, rets = SC.common_returns({"equity": datasets["nifty_tri"]["df"]["value"], "debt": datasets["debt"]["df"]["value"],
                                  "gold": datasets["gold"]["df"]["value"], "cash": datasets["cash"]["df"]["value"]})
    rets = rets[SC.ASSETS]
    years = perf.years_between(rets.index[0], rets.index[-1])
    ppy = len(rets) / years
    mu = rets.mean().values * ppy
    sd = rets.std(ddof=1).values * np.sqrt(ppy)
    corr = rets.corr().values
    return mu, sd, corr, {"window": [str(rets.index[0].date()), str(rets.index[-1].date())], "n_obs": int(len(rets)),
                          "annualised_arithmetic_mean": dict(zip(SC.ASSETS, map(float, mu))),
                          "annualised_vol": dict(zip(SC.ASSETS, map(float, sd))),
                          "correlation": [[round(float(x), 4) for x in r] for r in corr]}


def build_parameters(fund_w, cov_funds, ann_returns, raw_cagrs, datasets=None, mode="base"):
    w = np.asarray(fund_w, float)
    s_sleeve = float(np.sqrt(w @ cov_funds @ w))
    cagr_sleeve = float(w @ (raw_cagrs if mode == "historical_unshrunk" else ann_returns))
    mu_s = cagr_sleeve + 0.5 * s_sleeve ** 2
    dp = defensive_parameters(datasets)
    if dp is not None:
        mu_h, sd_h, corr, info = dp
        mu = np.array([mu_s, mu_h[1], mu_h[2], mu_h[3]]); sd = np.array([s_sleeve, sd_h[1], sd_h[2], sd_h[3]])
        src = "historical_daily_data"
    else:
        mu = np.array([mu_s, OPT.DEBT_RET, OPT.GOLD_RET, OPT.CASH_RET])
        sd = np.array([s_sleeve, OPT.DEBT_VOL, OPT.GOLD_VOL, OPT.CASH_VOL])
        corr = np.eye(4); corr[0, 1] = corr[1, 0] = OPT.RHO_EQ_DEBT; corr[0, 2] = corr[2, 0] = OPT.RHO_EQ_GOLD
        corr[1, 2] = corr[2, 1] = OPT.RHO_DEBT_GOLD
        info, src = {}, "assumed_constants"
    S = corr * np.outer(sd, sd)
    S, rep = OPT.repair_covariance(S)
    return mu, S, {"parameter_source": src, "mean_mode": mode, "sleeve_vol": s_sleeve, "sleeve_cagr_input": cagr_sleeve,
                   "mu_annual_arithmetic": dict(zip(["equity", "debt", "gold", "cash"], map(float, mu))),
                   "vol_annual": dict(zip(["equity", "debt", "gold", "cash"], map(float, np.sqrt(np.diag(S))))),
                   "correlation": [[round(float(x), 4) for x in r] for r in S / np.outer(np.sqrt(np.diag(S)), np.sqrt(np.diag(S)))],
                   "psd_repair": rep, "historical_window": info}


def validate_allocation(weights4, fund_w=None):
    p = np.asarray(weights4, float)
    ok = abs(p.sum() - 1) < ALLOC_SUM_TOL and (p >= -1e-12).all() and 0.5 - 1e-6 <= p[0] <= 0.9 + 1e-6
    if fund_w is not None:
        f = np.asarray(fund_w, float)
        ok = ok and abs(f.sum() - 1) < 1e-5 and f.min() >= OPT.MIN_FUND_W - 1e-6 and f.max() <= OPT.MAX_FUND_W + 1e-6
    if not ok:
        raise ValueError(f"allocation violates framework constraints: {p.tolist()}")


def simulate_paths(weights4, mu, S, n_paths, years, seed, rebalance_months=12):
    """Return monthly wealth array (n_paths, 12*years + 1), start 100, and count of floored returns."""
    rng = np.random.default_rng(seed)
    m = 12 * years
    L = np.linalg.cholesky(S / 12.0)
    z = rng.standard_normal((n_paths, m, 4))
    r = mu / 12.0 + z @ L.T                      # (n, m, 4) simple monthly returns
    floored = int((r <= -1.0).sum())
    r = np.maximum(r, -0.999999)
    p = np.asarray(weights4, float)
    vals = np.tile(100.0 * p, (n_paths, 1))
    W = np.empty((n_paths, m + 1)); W[:, 0] = 100.0
    for t in range(m):
        vals = vals * (1.0 + r[:, t, :])
        tot = vals.sum(axis=1)
        W[:, t + 1] = tot
        if (t + 1) % rebalance_months == 0:
            vals = tot[:, None] * p[None, :]
    return W, floored


def summarize_paths(W, years, rf=perf.RF_DEFAULT, bins=40):
    term = W[:, -1]
    peak = np.maximum.accumulate(W, axis=1)
    mdd = (W / peak - 1.0).min(axis=1)
    cagr = (term / 100.0) ** (1.0 / years) - 1.0
    pct = lambda x: {f"p{q}": float(np.percentile(x, q)) for q in PCTS}
    hist, edges = np.histogram(term, bins=bins)
    n = len(term)
    return {"years": years, "n_paths": int(n),
            "terminal_wealth": {**pct(term), "mean": float(term.mean()), "std": float(term.std(ddof=1)),
                                "std_error_of_mean": float(term.std(ddof=1) / np.sqrt(n))},
            "cagr": pct(cagr),
            "prob_loss": float((term < 100.0).mean()),
            "prob_below_risk_free": float((term < 100.0 * (1 + rf) ** years).mean()),
            "max_drawdown": {**pct(mdd), "mean": float(mdd.mean()),
                             "prob_exceeds_10pct": float((mdd <= -0.10).mean()),
                             "prob_exceeds_20pct": float((mdd <= -0.20).mean()),
                             "prob_exceeds_30pct": float((mdd <= -0.30).mean())},
            "histogram": {"counts": hist.tolist(), "edges": [round(float(e), 3) for e in edges],
                          "density": (hist / (n * np.diff(edges))).tolist()}}


def run_monte_carlo(fund_w, weights4, cov_funds, ann_returns, raw_cagrs, datasets=None, n_paths=DEFAULT_PATHS,
                    horizons=DEFAULT_HORIZONS, seed=DEFAULT_SEED, mode="base", label="proposed"):
    n_paths = int(min(max(n_paths, 1000), MAX_PATHS))
    validate_allocation(weights4, fund_w)
    weights4 = np.asarray(weights4, float) / np.sum(weights4)      # remove rounding residue; sums to exactly 1
    mu, S, info = build_parameters(fund_w, cov_funds, ann_returns, raw_cagrs, datasets, mode)
    res, floored_total = {}, 0
    for h in horizons:
        W, fl = simulate_paths(weights4, mu, S, n_paths, h, seed + h)
        floored_total += fl
        res[str(h)] = summarize_paths(W, h)
    return {"type": "monte_carlo_simulation", "NOT_HISTORICAL_PERFORMANCE": True, "label": label,
            "n_paths": n_paths, "seed": seed, "seed_note": "horizon h uses seed + h", "horizons_years": list(horizons),
            "monthly_steps": True, "rebalance": "to target weights every 12 months", "start_value": 100.0,
            "allocation": dict(zip(["equity", "debt", "gold", "cash"], map(float, weights4))),
            "parameters": info, "returns_floored_at_minus_100pct": floored_total, "results": res,
            "assumptions": __doc__.strip()}
