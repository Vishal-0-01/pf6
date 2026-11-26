"""
verify.py - independent re-computation of a portfolio's constraints and volatility.

Uses a different formulation from optimizer.portfolio_vol_from_weights: it builds the 4 x 4 covariance matrix of
(equity sleeve, debt, gold, cash) from the sleeve variance and the model's assumed defensive volatilities and
correlations, then evaluates p' S p with p = [E, D, G, C]. It also re-checks every weight constraint from the
returned (rounded) numbers.
"""
import numpy as np

import optimizer as OPT


def independent_check(result, cov_funds, vol_cap=OPT.VOL_CAP, tol=1e-9):
    w = np.asarray(result["fund_weights"], float)
    E, D, G, C = (float(result[k]) for k in ("equity", "debt", "gold", "cash"))
    n = len(w)
    # sleeve variance, then the 4-asset covariance (sleeve, debt, gold, cash)
    s_sleeve = float(np.sqrt(w @ cov_funds @ w))
    sig = np.array([s_sleeve, OPT.DEBT_VOL, OPT.GOLD_VOL, OPT.CASH_VOL])
    corr = np.eye(4)
    corr[0, 1] = corr[1, 0] = OPT.RHO_EQ_DEBT
    corr[0, 2] = corr[2, 0] = OPT.RHO_EQ_GOLD
    corr[1, 2] = corr[2, 1] = OPT.RHO_DEBT_GOLD
    S4 = corr * np.outer(sig, sig)
    pw = np.array([E, D, G, C])
    vol = float(np.sqrt(pw @ S4 @ pw))
    checks = {k: (v if k == "n_funds" else bool(v)) for k, v in {
        "fund_weights_sum_to_one": abs(w.sum() - 1) <= 1e-6,
        "fund_weights_within_3_25": bool(w.min() >= OPT.MIN_FUND_W - 1e-6 and w.max() <= OPT.MAX_FUND_W + 1e-6),
        "asset_weights_sum_to_one": abs(E + D + G + C - 1) <= 2e-4,
        "equity_within_50_90": 0.5 - 1e-6 <= E <= 0.9 + 1e-6,
        "volatility_within_cap": vol <= vol_cap + tol,
        "n_funds": n,
    }.items()}
    return {"independent_vol": vol, "reported_vol": float(result.get("port_vol", float("nan"))),
            "vol_difference": abs(vol - float(result.get("port_vol", float("nan")))), "checks": checks,
            "all_ok": all(v for k, v in checks.items() if k != "n_funds")}
