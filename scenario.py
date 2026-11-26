"""
scenario.py - historical scenario analysis 2014-2024 on ACTUAL daily data.

What this is: the framework's Stage 3 allocation rule applied to actual daily historical series, with the
equity leg represented by the Nifty 50 Total Returns Index (the 14 funds do not all have ten years of daily NAVs,
so the fund sleeve itself is NOT part of this historical comparison; Stage 1-2 are evaluated on fund NAVs
elsewhere). It is not the walk-forward backtest (removed) and is not a forecast.

Rules (all information used was available on the decision date):
  * Decision date for calendar year Y: 31 December of Y-1 (last observation on or before it, at most 10 days old).
  * Valuation: Nifty 50 trailing P/E and P/B on that date -> z -> target equity E_target = clip(0.70 - 0.10 z, .5, .9)
    and a debt/gold/cash split (same functions as the live optimiser).
  * Volatility ceiling: portfolio volatility is estimated from the TRAILING 3 years of daily returns of the four
    asset series up to the decision date (full 4x4 covariance, no assumed correlations). If it exceeds 10%, equity is
    reduced in 0.5 pp steps (defensive split recomputed) down to the 50% floor. If the ceiling is still breached at the
    floor the breach is recorded, not hidden. With fewer than 252 trailing observations the check is skipped and
    recorded.  E_target and E_final are reported separately.
  * Weights are held from the first observation of year Y, drift with returns, and are reset at the next decision.
  * All series are put on the COMMON set of observation dates (no filling); a return spans the actual interval
    between consecutive common dates.
Comparators: Nifty 50 TRI (100% equity, buy and hold) and a static 70/18/10/2 equity/debt/gold/cash mix rebalanced
on the same dates.  No transaction costs, taxes or expense-ratio adjustments for the index/benchmarks are modelled.
"""
import numpy as np
import pandas as pd

import optimizer as OPT
import perf
from datasets import SCENARIO_START, SCENARIO_END

ASSETS = ["equity", "debt", "gold", "cash"]
STATIC_WEIGHTS = np.array([0.70, 0.18, 0.10, 0.02])
TRAIL_YEARS = 3
MIN_TRAIL_OBS = 252
STEP = 0.005
MAX_VAL_STALENESS_DAYS = 10


class ScenarioError(Exception):
    pass


def common_returns(levels):
    """levels: dict name -> Series of levels (index=dates). Returns (levels_df on common dates, returns_df)."""
    df = pd.concat({k: pd.Series(v).dropna() for k, v in levels.items()}, axis=1, join="inner").sort_index()
    return df, df.pct_change(fill_method=None).iloc[1:]


def _cov_ann(r):
    n_years = perf.years_between(r.index[0], r.index[-1])
    ppy = len(r) / n_years
    return r.cov().values * ppy


def decide_allocation(Y, valuation, rets, vol_cap=OPT.VOL_CAP):
    d = pd.Timestamp(f"{Y-1}-12-31")
    v = valuation.loc[:d]
    if v.empty or (d - v.index[-1]).days > MAX_VAL_STALENESS_DAYS:
        raise ScenarioError(f"no valuation reading within {MAX_VAL_STALENESS_DAYS} days before {d.date()}")
    vdate, pe, pb = v.index[-1], float(v["pe"].iloc[-1]), float(v["pb"].iloc[-1])
    z_pe, z_pb, z = OPT.valuation_z(pe, pb)
    E_t = OPT.equity_from_z(z)
    D, G, C = OPT.get_non_equity(E_t, z)
    rec = {"year": Y, "decision_date": str(d.date()), "valuation_date": str(vdate.date()), "pe": pe, "pb": pb,
           "z": float(z), "equity_target": E_t, "debt_target": D, "gold_target": G, "cash_target": C}
    tr = rets.loc[d - pd.DateOffset(years=TRAIL_YEARS) + pd.Timedelta(days=1):d]
    def vol_of(E):
        d_, g_, c_ = OPT.get_non_equity(E, z)
        w = np.array([E, d_, g_, c_])
        return float(np.sqrt(w @ cov @ w)), w
    if len(tr) < MIN_TRAIL_OBS:
        rec.update(constraint_status="not_checked_insufficient_trailing_data", trailing_obs=int(len(tr)),
                   equity_final=E_t, weights_final=[E_t, D, G, C], exante_vol_target=None, exante_vol_final=None)
        return rec
    cov = _cov_ann(tr[ASSETS])
    v_t, w_t = vol_of(E_t)
    E, status = E_t, "met"
    if v_t > vol_cap:
        status = "reduced"
        while vol_of(E)[0] > vol_cap and E - STEP >= 0.50 - 1e-12:
            E = round(E - STEP, 6)
        if vol_of(E)[0] > vol_cap:
            status = "breached_at_floor"
    v_f, w_f = vol_of(E)
    rec.update(constraint_status=status, trailing_obs=int(len(tr)), equity_final=float(E),
               weights_final=[float(x) for x in w_f], exante_vol_target=v_t, exante_vol_final=v_f)
    assert abs(sum(w_f) - 1) < 1e-9 and 0.5 - 1e-9 <= w_f[0] <= 0.9 + 1e-9
    return rec


def simulate(rets_period, weights_by_year, base_date):
    """Daily portfolio simulation with drifting weights, reset at the first observation of each year."""
    R = rets_period[ASSETS].values
    years = rets_period.index.year.values
    out = np.empty(len(R)); vals = None; cur_year = None
    for i in range(len(R)):
        if years[i] != cur_year:
            cur_year = years[i]
            tot = 1.0 if vals is None else vals.sum()
            vals = tot * np.asarray(weights_by_year[cur_year], dtype=float)
        before = vals.sum()
        vals = vals * (1.0 + R[i])
        out[i] = vals.sum() / before - 1.0
    return pd.Series(out, index=rets_period.index)


def run_scenario(datasets, rf=perf.RF_DEFAULT, start=SCENARIO_START, end=SCENARIO_END):
    missing = [k for k, v in datasets.items() if v["status"] != "ok"]
    if missing:
        return {"status": "datasets_unavailable", "evaluated": False,
                "message": "Historical scenario NOT run: required datasets are missing or invalid.",
                "datasets": {k: {"status": v["status"], "problems": v["problems"]} for k, v in datasets.items()}}
    levels = {"equity": datasets["nifty_tri"]["df"]["value"], "debt": datasets["debt"]["df"]["value"],
              "gold": datasets["gold"]["df"]["value"], "cash": datasets["cash"]["df"]["value"]}
    lv, rets = common_returns(levels)
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    base = lv.index[lv.index <= s - pd.Timedelta(days=1)]
    if len(base) == 0:
        raise ScenarioError("no common observation before the scenario start")
    base_date = base[-1]
    rp = rets.loc[base_date + pd.Timedelta(days=1):e]
    if len(rp) < 500:
        raise ScenarioError(f"only {len(rp)} common daily returns in the scenario window")
    gaps = lv.index.to_series().diff().dt.days.loc[rp.index]
    valuation = datasets["nifty_valuation"]["df"]
    decisions, wy_c, wy_t = [], {}, {}
    for Y in sorted(set(rp.index.year)):
        rec = decide_allocation(Y, valuation, rets)
        decisions.append(rec)
        wy_c[Y] = rec["weights_final"]
        wy_t[Y] = [rec["equity_target"], rec["debt_target"], rec["gold_target"], rec["cash_target"]]
    series = {
        "dynamic_constrained": simulate(rp, wy_c, base_date),
        "dynamic_target_only": simulate(rp, wy_t, base_date),
        "static_70_18_10_2": simulate(rp, {y: STATIC_WEIGHTS for y in wy_c}, base_date),
        "nifty_50_tri": rp["equity"].copy(),
    }
    metrics, wealth = {}, {}
    for k, r in series.items():
        metrics[k], wealth[k] = perf.summarize(r, base_date, rf)
    dd = {k: perf.drawdown_series(w) for k, w in wealth.items()}
    asset_stats = {a: perf.summarize(rp[a], base_date, rf)[0] for a in ASSETS}
    return {
        "status": "ok", "evaluated": True, "backtest_type": "historical_scenario_actual_daily_data",
        "period": {"start": str(rp.index[0].date()), "end": str(rp.index[-1].date()), "base_date": str(base_date.date()),
                   "n_daily_returns": int(len(rp)), "max_gap_days": int(gaps.max()),
                   "gaps_over_7_days": int((gaps > 7).sum())},
        "convention": perf.__doc__.strip(),
        "method": __doc__.strip(),
        "decisions": decisions, "metrics": metrics, "asset_class_stats": asset_stats,
        "series": {"dates": [str(d.date()) for d in wealth["nifty_50_tri"].index],
                   "wealth": {k: [round(float(x), 4) for x in w.values] for k, w in wealth.items()},
                   "drawdown": {k: [round(float(x), 6) for x in d.values] for k, d in dd.items()}},
        "limitations": [
            "Equity leg = Nifty 50 TRI, not the optimised fund sleeve (funds lack ten-year daily histories).",
            "Defensive legs are the imported proxy series; their identity and frequency are in the provenance file.",
            "Valuation z-score uses the approved fixed mean/std constants (a full-sample assumption).",
            "No transaction costs or taxes. One 10-year path; no statistical inference without bootstrap."],
        "_returns": {k: r for k, r in series.items()}, "_base_date": base_date,
    }
