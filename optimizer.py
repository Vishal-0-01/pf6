"""
optimizer.py — Robust Portfolio Optimization Engine
=====================================================
Production-grade Markowitz optimizer for Indian flexi-cap AMC portfolios.

Upgrades over naive implementation:
  1. Return shrinkage (James-Stein toward Nifty long-run ~12%)
  2. Ledoit-Wolf analytical covariance shrinkage
  3. Diversification penalty (L2/HHI) in objective function
  4. Turnover penalty (transaction cost model, 20bps one-way)
  5. Semi-variance / Sortino as secondary risk metric
  6. Data quality flags (CAGR cap 30%; low volatility flagged, never altered)
  7. (historical scenario, hypotheses and Monte Carlo live in scenario.py, hypotheses.py, montecarlo.py)
  8. Benchmarking vs Nifty TRI and equal-weight portfolio
  9. 3-layer vol constraint fallback chain (maintained)
 10. Geometric CAGR via log-return method (maintained)

Flask/frontend API contract: unchanged. All existing response keys preserved.
New keys added to API responses (additive, non-breaking).
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
import logging

from universe import FUNDS_DEFAULT

logger = logging.getLogger(__name__)


# ── GLOBAL PARAMETERS ────────────────────────────────────────────────────────

RF          = 0.065   # India 91-day T-bill risk-free rate
VOL_CAP     = 0.10    # Hard portfolio volatility cap
MIN_FUND_W  = 0.03    # Minimum fund weight in equity sleeve
MAX_FUND_W  = 0.25    # Maximum fund weight in equity sleeve

# Valuation overlay baselines (Nifty 50, long-run averages)
NIFTY_MEAN_PE, NIFTY_STD_PE = 22.0, 5.0
NIFTY_MEAN_PB, NIFTY_STD_PB = 3.2,  0.6

# Non-equity asset class parameters (annualized)
DEBT_RET, DEBT_VOL = 0.075, 0.040
GOLD_RET, GOLD_VOL = 0.100, 0.150
CASH_RET, CASH_VOL = 0.068, 0.005

# Cross-asset correlations
RHO_EQ_DEBT   = -0.10
RHO_EQ_GOLD   =  0.05
RHO_DEBT_GOLD =  0.00

# ── RETURN SHRINKAGE PARAMETERS ───────────────────────────────────────────────
# Shrink raw historical CAGR toward the long-run Nifty market return.
# Rationale: individual fund CAGRs are estimated on limited samples;
# shrinkage reduces the impact of estimation error on optimized weights.
NIFTY_LONGRUN_RETURN = 0.12   # ~12% long-run geometric CAGR for Indian large/flexi-cap
SHRINKAGE_ALPHA      = 0.25   # 25% weight on market prior, 75% on historical
                               # Higher = more conservative, less sensitive to recent returns
                               # Range: 0.15 (less shrinkage) to 0.40 (more conservative)

# ── REGULARISATION PARAMETERS ─────────────────────────────────────────────────
LAMBDA_DIVERSIFICATION = 0.08   # L2 penalty coefficient on fund weight concentration
                                  # Penalises HHI: adds lambda*sum(w^2) to cost
                                  # 0 = pure Markowitz; 0.20 = strong equal-weight pull
LAMBDA_TURNOVER       = 0.30    # Turnover penalty coefficient
                                  # Multiplied by sum(|w_new - w_prev|) * TC_BPS/10000
TC_BPS                = 20      # One-way transaction cost (bps) — approx for MF STP

# ── DATA QUALITY THRESHOLDS ───────────────────────────────────────────────────
MAX_CAGR_THRESHOLD    = 0.30    # Exclude funds with CAGR > 30% (likely window bias)
MIN_VOL_THRESHOLD     = 0.05    # Exclude funds with vol < 5% (data issue / money market)

def _build_synthetic_params():
    """
    ILLUSTRATIVE assumed parameters for the 14-fund universe (same order and
    labels as universe.FUNDS_DEFAULT). These are NOT estimates from real data.
    Used only for explicitly enabled, clearly flagged synthetic demonstrations.
    """
    n = len(FUNDS_DEFAULT)
    #                      PP     Quant  ICICI  Kotak  MO     HDFC   AB     ITI    Tata   Invesco BoI   HSBC   Edel   WhiteOak
    ann_returns = np.array([0.135, 0.145, 0.120, 0.125, 0.135, 0.125, 0.115, 0.130, 0.120, 0.120, 0.130, 0.120, 0.110, 0.135])
    vols        = np.array([0.17,  0.21,  0.18,  0.18,  0.20,  0.17,  0.18,  0.19,  0.18,  0.17,  0.20,  0.18,  0.17,  0.19])
    assert len(ann_returns) == n and len(vols) == n
    rng = np.random.default_rng(10)
    corr = np.full((n, n), 0.82)
    for i in range(n):
        for j in range(i + 1, n):
            corr[i, j] = corr[j, i] = 0.75 + 0.12 * rng.random()
    np.fill_diagonal(corr, 1.0)
    # random off-diagonals need not form a valid correlation matrix: clip eigenvalues, rescale to unit diagonal
    w_, V_ = np.linalg.eigh((corr + corr.T) / 2)
    corr = (V_ * np.clip(w_, 0.02, None)) @ V_.T
    d_ = np.sqrt(np.diag(corr)); corr = corr / np.outer(d_, d_)
    cov = np.outer(vols, vols) * corr
    cov = (cov + cov.T) / 2
    return ann_returns, cov, vols


_SYNTHETIC_RETURNS, _SYNTHETIC_COV, _SYNTHETIC_VOLS = _build_synthetic_params()


# ── RETURN ESTIMATION ─────────────────────────────────────────────────────────

def _geometric_cagr(daily_returns_series):
    """
    Geometric CAGR from daily returns series via log-return method.
    ann = exp(mean(log(1+r)) * 252) - 1
    Removes the +vol^2/2 upward bias of arithmetic annualization.
    """
    r = daily_returns_series.dropna().values
    if len(r) < 2:
        return RF
    return float(np.expm1(np.log1p(r).mean() * 252))


def shrink_returns(raw_returns, n_obs_per_fund, market_return=NIFTY_LONGRUN_RETURN,
                   alpha=SHRINKAGE_ALPHA):
    """
    James-Stein / Bayes-Stein shrinkage toward market return.

    Formula: mu_shrunk = (1 - alpha) * mu_hist + alpha * mu_market

    Rationale:
      - Raw historical CAGR is a noisy estimator on 3-5 year windows.
      - Shrinking toward a market prior reduces estimation error.
      - alpha = 0.25 means 75% historical, 25% prior. Adjustable.
      - Funds with shorter history get stronger shrinkage (larger alpha).

    Returns shrunk returns array.
    """
    n = len(raw_returns)
    shrunk = np.zeros(n)
    for i in range(n):
        # Scale shrinkage by effective sample: fewer obs → more shrinkage
        n_i = n_obs_per_fund[i]
        # Effective alpha: higher for shorter history
        alpha_eff = min(0.60, alpha * (756 / max(n_i, 1)))
        alpha_eff = max(alpha, alpha_eff)   # at least base alpha
        shrunk[i] = (1 - alpha_eff) * raw_returns[i] + alpha_eff * market_return
    return shrunk


# ── COVARIANCE HEALTH, EIGENVALUES AND PSD REPAIR ─────────────────────────────

COV_EIG_FLOOR = 1e-6      # smallest allowed eigenvalue of the CORRELATION matrix after repair


class InsufficientDataError(ValueError):
    """Raised when the returns table cannot support a covariance estimate."""


def cov_health(A):
    """Diagnostics of a square matrix: finiteness, symmetry, diagonal range, extreme eigenvalues."""
    A = np.asarray(A, dtype=float)
    h = {"shape": list(A.shape), "n_nan": int(np.isnan(A).sum()), "n_inf": int(np.isinf(A).sum())}
    fin = np.isfinite(A).all()
    h["finite"] = bool(fin)
    if fin and A.ndim == 2 and A.shape[0] == A.shape[1]:
        h["max_asymmetry"] = float(np.abs(A - A.T).max())
        d = np.diag(A)
        h["diag_min"], h["diag_max"] = float(d.min()), float(d.max())
        try:
            ev = _eigvalsh_safe(A)[0]
            h["min_eigenvalue"], h["max_eigenvalue"] = float(ev.min()), float(ev.max())
        except Exception as exc:
            h["eigen_error"] = f"{type(exc).__name__}: {exc}"
    return h


def _eigvalsh_safe(A):
    """
    Eigenvalues of a symmetric matrix. Tries numpy, then scipy LAPACK drivers
    (evr, evx, ev). Returns (eigenvalues, driver_used). Raises LinAlgError only if
    every driver fails. Non-finite input is rejected up front (LAPACK reports
    that as the unhelpful 'Eigenvalues did not converge').
    """
    A = np.asarray(A, dtype=float)
    if not np.isfinite(A).all():
        raise InsufficientDataError(f"matrix contains non-finite values: {cov_health(A)}")
    A = (A + A.T) / 2.0
    errs = []
    try:
        return np.linalg.eigvalsh(A), "numpy.eigvalsh"
    except np.linalg.LinAlgError as exc:
        errs.append(f"numpy: {exc}")
    import scipy.linalg as sla
    for drv in ("evr", "evx", "ev"):
        try:
            return sla.eigh(A, eigvals_only=True, driver=drv, check_finite=False), f"scipy.{drv}"
        except Exception as exc:
            errs.append(f"scipy.{drv}: {exc}")
    raise np.linalg.LinAlgError("all eigenvalue drivers failed: " + " | ".join(errs))


def repair_covariance(S, floor=COV_EIG_FLOOR):
    """
    Symmetrise S and make it positive definite WITHOUT changing any variance.

    Pairwise-complete covariance estimation is not guaranteed PSD. If the smallest
    eigenvalue of the correlation matrix is below `floor`, the eigenvalues are
    clipped at `floor` and the matrix is rescaled to unit diagonal (nearest-PD
    style correction); the repaired covariance keeps the ORIGINAL diagonal, so
    volatilities are identical before and after repair.
    Returns (matrix, info dict). Raises InsufficientDataError on non-finite input
    or non-positive variances.
    """
    S = np.asarray(S, dtype=float)
    if not np.isfinite(S).all():
        raise InsufficientDataError(f"covariance is not finite: {cov_health(S)}")
    asym = float(np.abs(S - S.T).max())
    S = (S + S.T) / 2.0
    var = np.diag(S).copy()
    if (var < 0).any():
        raise InsufficientDataError(f"negative variance on the diagonal: {cov_health(S)}")
    d = np.sqrt(np.maximum(var, 1e-16))
    C = S / np.outer(d, d)
    np.fill_diagonal(C, 1.0)
    info = {"asymmetry_removed": asym, "repaired": False, "method": "none"}
    try:
        ev, drv = _eigvalsh_safe(C)
        info["eig_driver"] = drv
        info["min_corr_eigenvalue_before"] = float(ev.min())
        if ev.min() >= floor:
            return S, info
        w, V = np.linalg.eigh(C) if drv == "numpy.eigvalsh" else _eigh_fallback(C)
        w = np.clip(w, floor, None)
        C2 = (V * w) @ V.T
        dd = np.sqrt(np.diag(C2)); C2 = C2 / np.outer(dd, dd)
        info.update(repaired=True, method="eigenvalue_clipping_unit_diagonal")
    except np.linalg.LinAlgError as exc:                    # every eigen driver failed: eigen-free repair
        info["eig_error"] = str(exc)
        jit, C2 = 1e-8, None
        while jit <= 10.0:
            try:
                np.linalg.cholesky(C + jit * np.eye(len(C)))
                C2 = (C + jit * np.eye(len(C))) / (1.0 + jit)
                break
            except np.linalg.LinAlgError:
                jit *= 10
        if C2 is None:
            raise InsufficientDataError(f"covariance could not be made positive definite: {cov_health(S)}") from exc
        info.update(repaired=True, method=f"cholesky_diagonal_loading({jit:g})")
    S2 = C2 * np.outer(d, d)
    S2 = (S2 + S2.T) / 2.0
    return S2, info


def _eigh_fallback(C):
    import scipy.linalg as sla
    for drv in ("evr", "ev", "evd"):
        try:
            return sla.eigh(C, driver=drv, check_finite=False)
        except Exception:
            continue
    raise np.linalg.LinAlgError("eigenvector computation failed for all drivers")


def ledoit_wolf_shrinkage(sample_cov, n_obs, return_delta=False):
    """
    Analytical Ledoit-Wolf covariance shrinkage (Oracle Approximating Shrinkage).
    Shrinks toward scaled identity matrix (constant-correlation target).

    Target: mu_target * I where mu_target = trace(S)/n (average variance)

    Formula: Sigma_lw = (1 - delta) * S + delta * mu_target * I

    delta estimated analytically:
        delta* = min(1, (n+2) / ((n+2) + T * rho))
    where rho = ||S - mu*I||_F^2 / ||S||_F^2 (relative misfit)

    This is the simplified Oracle LW (Ledoit-Wolf 2004, simplified form).
    Full OAS or sklearn's LedoitWolf would be more accurate but this is
    sufficient and keeps the dependency footprint minimal.

    Returns shrunk covariance matrix (guaranteed PD).
    """
    n = sample_cov.shape[0]
    T = n_obs

    # Shrinkage target: scaled identity
    mu_target = np.trace(sample_cov) / n

    # Relative misfit of sample cov from target
    if not np.isfinite(sample_cov).all():
        raise InsufficientDataError(f"covariance is not finite: {cov_health(sample_cov)}")
    diff = sample_cov - mu_target * np.eye(n)
    rho  = np.linalg.norm(diff, 'fro') ** 2 / (np.linalg.norm(sample_cov, 'fro') ** 2 + 1e-12)

    # Oracle LW delta
    delta = min(1.0, max(0.0, (n + 2) / ((n + 2) + T * rho)))

    shrunk = (1 - delta) * sample_cov + delta * mu_target * np.eye(n)

    # Guarantee strict PD; variances are preserved by repair_covariance
    shrunk, _ = repair_covariance(shrunk)

    logger.info("LW shrinkage delta=%.4f  (n=%d, T=%d, rho=%.4f)", delta, n, T, rho)
    return (shrunk, delta) if return_delta else shrunk


# ── COVARIANCE & STATS BUILDER ────────────────────────────────────────────────

MIN_OVERLAP_OBS = 60     # fewest overlapping valid returns allowed for any pair of funds


def build_cov_from_returns(returns_df, min_overlap=MIN_OVERLAP_OBS):
    """
    Build return estimates, covariance, vols and Sharpe ratios from a table of
    daily returns (NaN = no valid observation for that fund on that day).

    Covariance uses PAIRWISE-COMPLETE observations only: for funds i, j the
    covariance is computed from the days on which both have a valid return.
    No value is filled or imputed.  If any pair has fewer than `min_overlap`
    overlapping observations (or a fund has fewer than 2) the function raises
    InsufficientDataError instead of returning a NaN-contaminated matrix.

    Pipeline:
      1. Geometric CAGR per fund (log-return method, each fund's own valid days)
      2. Data-quality FLAGS (CAGR above threshold is capped; low volatility is
         flagged only - volatility is never altered)
      3. Simplified Ledoit-Wolf covariance shrinkage toward a scaled identity
      4. Return shrinkage toward the long-run market prior
      5. Downside deviation and Sortino ratio per fund

    Returns (ann_returns, cov_mat, vols, fund_sharpes, extra_stats).
    """
    fund_cols = list(returns_df.columns)
    n_funds = len(fund_cols)
    if n_funds < 2:
        raise InsufficientDataError("need at least two funds")

    valid = returns_df.notna().values.astype(int)
    n_obs = valid.sum(axis=0)
    if (n_obs < 2).any():
        bad = [fund_cols[i] for i in np.where(n_obs < 2)[0]]
        raise InsufficientDataError(f"funds with fewer than 2 valid returns: {bad}")
    overlap = valid.T @ valid
    low = [(fund_cols[i], fund_cols[j], int(overlap[i, j]))
           for i in range(n_funds) for j in range(i + 1, n_funds) if overlap[i, j] < min_overlap]
    if low:
        raise InsufficientDataError(
            f"{len(low)} fund pair(s) have fewer than {min_overlap} overlapping observations, "
            f"e.g. {low[:3]}")

    # ── Step 1: geometric CAGR per fund (own valid days only) ────────────
    raw_cagr_uncapped = np.array([_geometric_cagr(returns_df[c].dropna()) for c in fund_cols])
    raw_cagr = raw_cagr_uncapped.copy()

    # ── Step 2: pairwise-complete sample covariance (annualised) ─────────
    vals = returns_df.values.astype(float)
    if np.isinf(vals).any():
        bad = [fund_cols[j] for j in np.where(np.isinf(vals).any(axis=0))[0]]
        raise InsufficientDataError(f"infinite return values in: {bad}")
    sample_cov_raw = returns_df.cov(min_periods=min_overlap).values * 252
    if not np.isfinite(sample_cov_raw).all():
        raise InsufficientDataError("covariance is not finite after pairwise estimation: "
                                    f"{cov_health(sample_cov_raw)}")
    health_before = cov_health(sample_cov_raw)
    sample_cov_raw, repair_info = repair_covariance(sample_cov_raw)   # symmetrise + variance-preserving PD fix
    psd_adjusted = bool(repair_info["repaired"])      # pairwise estimation need not be PSD
    raw_vols = np.sqrt(np.diag(sample_cov_raw))

    flagged = []
    for i, col in enumerate(fund_cols):
        reasons = []
        if raw_cagr[i] > MAX_CAGR_THRESHOLD:
            reasons.append(f"CAGR {raw_cagr[i]*100:.1f}% > {MAX_CAGR_THRESHOLD*100:.0f}% (capped for estimation)")
            raw_cagr[i] = MAX_CAGR_THRESHOLD
        if raw_vols[i] < MIN_VOL_THRESHOLD:
            reasons.append(f"vol {raw_vols[i]*100:.1f}% < {MIN_VOL_THRESHOLD*100:.0f}% (flag only; volatility NOT altered)")
        if reasons:
            flagged.append((col, reasons))
            logger.warning("Quality flag - %s: %s", col, "; ".join(reasons))

    # ── Step 3: Ledoit-Wolf type covariance shrinkage ────────────────────
    T_eff = int(np.median(n_obs))
    cov_mat, lw_delta = ledoit_wolf_shrinkage(sample_cov_raw, T_eff, return_delta=True)
    vols = np.sqrt(np.diag(cov_mat))

    # ── Step 4: return shrinkage toward market prior ─────────────────────
    ann_returns = shrink_returns(raw_cagr, n_obs)

    # ── Step 5: downside deviation and Sortino ───────────────────────────
    semi_vols = np.zeros(n_funds)
    sortinos = np.zeros(n_funds)
    daily_rf = RF / 252
    for i, col in enumerate(fund_cols):
        r = returns_df[col].dropna().values
        down = r[r < daily_rf] - daily_rf
        semi_vols[i] = float(np.sqrt(np.mean(down ** 2) * 252)) if len(down) > 10 else vols[i]
        sortinos[i] = float((ann_returns[i] - RF) / semi_vols[i]) if semi_vols[i] > 0 else 0.0

    fund_sharpes = np.where(vols > 0, (ann_returns - RF) / vols, 0.0)

    logger.info("Returns: raw [%.1f%%-%.1f%%] -> shrunk [%.1f%%-%.1f%%]",
                raw_cagr.min() * 100, raw_cagr.max() * 100, ann_returns.min() * 100, ann_returns.max() * 100)
    logger.info("Vol: [%.1f%%-%.1f%%]  Sharpe: [%.2f-%.2f]", vols.min() * 100, vols.max() * 100,
                fund_sharpes.min(), fund_sharpes.max())

    extra_stats = {
        "semi_vols": semi_vols,
        "sortinos": sortinos,
        "raw_cagrs": raw_cagr,
        "raw_cagrs_uncapped": raw_cagr_uncapped,
        "raw_vols": raw_vols,
        "n_obs": n_obs,
        "min_pair_overlap": int(overlap[np.triu_indices(n_funds, 1)].min()),
        "psd_adjusted": psd_adjusted,
        "covariance_diagnostics": {"before_repair": health_before, "repair": repair_info,
                                   "n_obs_min": int(n_obs.min()), "n_obs_max": int(n_obs.max())},
        "lw_delta": float(lw_delta),
        "quality_flags": {col: reasons for col, reasons in flagged},
    }
    return ann_returns, cov_mat, vols, fund_sharpes, extra_stats


# ── VALUATION LOGIC ──────────────────────────────────────────────────────────

def valuation_z(pe, pb):
    z_pe = (pe - NIFTY_MEAN_PE) / NIFTY_STD_PE
    z_pb = (pb - NIFTY_MEAN_PB) / NIFTY_STD_PB
    return z_pe, z_pb, (z_pe + z_pb) / 2


def equity_from_z(z):
    """Map combined z-score → equity allocation in [50%, 90%]."""
    z_c = np.clip(z, -2.0, 2.0)
    return float(np.clip(0.70 - 0.10 * z_c, 0.50, 0.90))


def get_non_equity(E, z):
    """
    Split non-equity (1-E) into debt/gold/cash.
    Higher z (overvalued market) → more debt+gold, less cash.
    """
    rem = 1.0 - E
    d = np.clip(0.55 + 0.05 * z, 0.30, 0.70)
    g = np.clip(0.30 + 0.05 * z, 0.10, 0.50)
    c = np.clip(0.15 - 0.10 * z, 0.05, 0.30)
    t = d + g + c
    return float(rem * d / t), float(rem * g / t), float(rem * c / t)


# ── PORTFOLIO STATISTICS ──────────────────────────────────────────────────────

def portfolio_vol_from_weights(E, w_eq, D, G, C, cov_mat):
    """
    Full portfolio volatility including equity sleeve + debt + gold + cash.
    Uses sigma_eq = E * sleeve_vol to correctly scale cross-asset covariance.
    """
    sleeve_vol = float(np.sqrt(np.clip(w_eq @ cov_mat @ w_eq, 0, None)))
    sigma_eq   = E * sleeve_vol
    var = (
        sigma_eq ** 2 +
        D ** 2 * DEBT_VOL ** 2 +
        G ** 2 * GOLD_VOL ** 2 +
        C ** 2 * CASH_VOL ** 2 +
        2 * sigma_eq * D * DEBT_VOL * RHO_EQ_DEBT +
        2 * sigma_eq * G * GOLD_VOL * RHO_EQ_GOLD +
        2 * D * G * DEBT_VOL * GOLD_VOL * RHO_DEBT_GOLD
    )
    return float(np.sqrt(max(var, 0.0))), sleeve_vol


def portfolio_return(E, w_eq, D, G, C, ann_returns):
    eq_ret = float(np.dot(w_eq, ann_returns))
    return E * eq_ret + D * DEBT_RET + G * GOLD_RET + C * CASH_RET


def portfolio_semi_vol(E, w_eq, D, G, C, semi_vols):
    """
    Approximate portfolio-level downside vol using weighted semi-vols.
    Full portfolio semi-variance requires daily simulation; this is a
    practical first-order approximation: sigma_down_p ≈ E * w'*sigma_down.
    """
    sleeve_semi = float(np.dot(w_eq, semi_vols))
    return float(E * sleeve_semi)


def portfolio_sortino(E, w_eq, D, G, C, ann_returns, semi_vols):
    ret    = portfolio_return(E, w_eq, D, G, C, ann_returns)
    s_vol  = portfolio_semi_vol(E, w_eq, D, G, C, semi_vols)
    return float((ret - RF) / s_vol) if s_vol > 0 else 0.0


# ── OPTIMIZATION ─────────────────────────────────────────────────────────────

# ── FEASIBILITY HELPERS ──────────────────────────────────────────────────────

VOL_SOLVER_MARGIN = 1e-4     # solver targets (cap - margin) so rounding cannot breach the cap
VOL_FEAS_TOL      = 1e-9     # a returned portfolio must satisfy vol <= cap + this (numerical noise only)
WEIGHT_TOL        = 1e-6     # tolerance for bounds / sum-to-one on reported (rounded) weights
WEIGHT_DECIMALS   = 6


class OptimizationInfeasible(Exception):
    """No portfolio satisfying every constraint was found. Carries diagnostics."""

    def __init__(self, message, details=None):
        super().__init__(message)
        self.details = details or {}


def project_weights(w, lo=MIN_FUND_W, hi=MAX_FUND_W):
    """
    Euclidean projection of w onto {lo <= w_i <= hi, sum w_i = 1}, by bisection
    on a common shift. Raises OptimizationInfeasible if the bounds cannot sum to 1.
    """
    w = np.asarray(w, dtype=float)
    n = len(w)
    if n * lo > 1.0 + 1e-12 or n * hi < 1.0 - 1e-12:
        raise OptimizationInfeasible(
            f"weight bounds [{lo}, {hi}] cannot sum to 1 with {n} funds",
            {"n_funds": n, "min_funds": int(np.ceil(1.0 / hi)), "max_funds": int(np.floor(1.0 / lo))})
    a, b = lo - w.max() - 1.0, hi - w.min() + 1.0
    for _ in range(200):
        m = 0.5 * (a + b)
        if np.clip(w + m, lo, hi).sum() > 1.0:
            b = m
        else:
            a = m
    out = np.clip(w + 0.5 * (a + b), lo, hi)
    resid = 1.0 - out.sum()
    if abs(resid) > 1e-15:                       # spread residual over free weights
        free = np.where((out > lo + 1e-12) & (out < hi - 1e-12))[0]
        if len(free):
            out[free] += resid / len(free)
    return out


def check_portfolio(w, E, D, G, C, cov_mat, vol_cap=VOL_CAP):
    """Independent validation of every constraint. Returns a dict; ok only if ALL hold."""
    w = np.asarray(w, dtype=float)
    vol, sleeve = portfolio_vol_from_weights(E, w, D, G, C, cov_mat)
    bounds_ok = bool(np.all(w >= MIN_FUND_W - WEIGHT_TOL) and np.all(w <= MAX_FUND_W + WEIGHT_TOL))
    sum_ok = bool(abs(w.sum() - 1.0) <= WEIGHT_TOL)
    alloc_ok = bool(abs(E + D + G + C - 1.0) <= 1e-9 and min(E, D, G, C) >= -1e-12)
    equity_range_ok = bool(0.50 - 1e-9 <= E <= 0.90 + 1e-9)
    vol_ok = bool(vol <= vol_cap + VOL_FEAS_TOL)
    return {"ok": bounds_ok and sum_ok and alloc_ok and equity_range_ok and vol_ok,
            "bounds_ok": bounds_ok, "sum_ok": sum_ok, "allocation_ok": alloc_ok,
            "equity_range_ok": equity_range_ok, "vol_ok": vol_ok,
            "portfolio_vol": vol, "vol_cap": vol_cap, "min_weight": float(w.min()),
            "max_weight": float(w.max()), "weight_sum": float(w.sum())}


def _regularised_objective(w, E, D, G, C, ann_returns, prev_weights,
                           lambda_div=LAMBDA_DIVERSIFICATION,
                           lambda_tc=LAMBDA_TURNOVER, tc_bps=TC_BPS):
    """
    Regularised negative portfolio return:
        obj = -port_return + lambda_div * HHI(w) + lambda_tc * TC * turnover
    The penalties are soft terms in the objective; the volatility ceiling, weight
    bounds and budget are hard constraints.
    """
    ret = portfolio_return(E, w, D, G, C, ann_returns)
    hhi = float(np.dot(w, w))
    turnover = float(np.sum(np.abs(w - prev_weights)))
    return -ret + lambda_div * hhi + lambda_tc * (tc_bps / 10000.0) * turnover


def _min_vol_weights(n, E, D, G, C, cov_mat, vol_cap=VOL_CAP):
    """
    Minimum-volatility weights within the bounds (ignores return). Deterministic
    (fixed seed). Always returns bound-feasible weights and their volatility.
    """
    def obj(w):
        return portfolio_vol_from_weights(E, w, D, G, C, cov_mat)[0]

    rng = np.random.default_rng(12345)
    starts = [np.ones(n) / n] + [rng.dirichlet(np.ones(n) * 3) for _ in range(4)]
    best_w, best_v = None, np.inf
    for w0 in starts:
        try:
            r = minimize(obj, project_weights(w0), method='SLSQP',
                         bounds=[(MIN_FUND_W, MAX_FUND_W)] * n,
                         constraints=[{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}],
                         options={'ftol': 1e-14, 'maxiter': 3000})
            cand = project_weights(r.x)
        except OptimizationInfeasible:
            raise
        except Exception:
            continue
        v = obj(cand)
        if v < best_v:
            best_w, best_v = cand, v
    if best_w is None:
        best_w = project_weights(np.ones(n) / n)
        best_v = obj(best_w)
    return best_w, float(best_v)


def _solve_primary(E, D, G, C, ann_returns, cov_mat, prev_weights, vol_cap, seed, extra_starts=()):
    """Multi-start SLSQP at fixed (E, D, G, C). Returns (w, vol, obj) or None."""
    n = len(ann_returns)
    target = vol_cap - VOL_SOLVER_MARGIN

    def vol_constraint(w):
        return target - portfolio_vol_from_weights(E, w, D, G, C, cov_mat)[0]

    rng = np.random.default_rng(seed)
    inits = [np.ones(n) / n, prev_weights] + list(extra_starts) + [rng.dirichlet(np.ones(n) * 2) for _ in range(8)]
    best = None
    for w0 in inits:
        w0 = project_weights(np.asarray(w0, dtype=float) / np.sum(w0))
        try:
            r = minimize(_regularised_objective, w0,
                         args=(E, D, G, C, ann_returns, prev_weights), method='SLSQP',
                         bounds=[(MIN_FUND_W, MAX_FUND_W)] * n,
                         constraints=[{'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0},
                                      {'type': 'ineq', 'fun': vol_constraint}],
                         options={'ftol': 1e-13, 'maxiter': 5000})
        except Exception:
            continue
        if not r.success:
            continue
        cand = np.round(project_weights(r.x), WEIGHT_DECIMALS)
        chk = check_portfolio(cand, E, D, G, C, cov_mat, vol_cap)
        if not (chk["bounds_ok"] and chk["sum_ok"] and chk["vol_ok"]):
            continue
        obj = _regularised_objective(cand, E, D, G, C, ann_returns, prev_weights)
        if best is None or obj < best[2]:
            best = (cand, chk["portfolio_vol"], obj)
    return best


def optimize_for_pe_pb(pe, pb, ann_returns, cov_mat, vols, fund_sharpes, funds,
                       vol_cap=VOL_CAP, prev_weights=None, semi_vols=None):
    """
    Main optimisation entry point. Maximise portfolio return (with diversification
    and turnover penalties) subject to HARD constraints:
        portfolio volatility <= vol_cap, 3% <= w_i <= 25%, sum w_i = 1,
        equity share in [50%, 90%], equity + debt + gold + cash = 1.

    Resolution order (the first that yields a fully validated portfolio wins):
      "optimal"            multi-start SLSQP at the valuation-rule equity share
      "min_vol_weights"    minimum-volatility weights at the rule's equity share
      "equity_reduced"     equity lowered in 0.5pp steps (>= 50%) until feasible,
                           then SLSQP (or min-vol weights) at that equity share
    Every candidate is re-validated by check_portfolio() AFTER all rounding and
    scaling. If nothing satisfies all constraints, OptimizationInfeasible is
    raised; an invalid portfolio is never returned.
    """
    n = len(funds)
    z_pe, z_pb, z = valuation_z(pe, pb)
    E_val = equity_from_z(z)
    D0, G0, C0 = get_non_equity(E_val, z)

    if prev_weights is None:
        prev_weights = np.ones(n) / n
    prev_weights = np.asarray(prev_weights, dtype=float)
    prev_weights = prev_weights / prev_weights.sum()
    if semi_vols is None:
        semi_vols = np.asarray(vols).copy()

    project_weights(np.ones(n) / n)      # raises early if the bounds cannot hold for n funds
    seed = int(pe * 100 + pb * 10)

    status, E_f, D_f, G_f, C_f, best_w = None, E_val, D0, G0, C0, None

    sol = _solve_primary(E_val, D0, G0, C0, ann_returns, cov_mat, prev_weights, vol_cap, seed)
    if sol is not None:
        best_w, status = sol[0], "optimal"
    else:
        logger.warning("Primary optimiser found no feasible solution at PE=%.1f PB=%.1f", pe, pb)
        w_mv, v_mv = _min_vol_weights(n, E_val, D0, G0, C0, cov_mat, vol_cap)
        w_mv = np.round(project_weights(w_mv), WEIGHT_DECIMALS)
        if check_portfolio(w_mv, E_val, D0, G0, C0, cov_mat, vol_cap)["ok"]:
            best_w, status = w_mv, "min_vol_weights"
        else:
            E = E_val
            while E > 0.50 + 1e-12 and best_w is None:
                E = max(0.50, E - 0.005)
                D, G, C = get_non_equity(E, z)
                # scan with the min-vol weights; at the exact floor recompute them for that equity share
                w_try = w_mv if E > 0.50 + 1e-12 else np.round(
                    project_weights(_min_vol_weights(n, E, D, G, C, cov_mat, vol_cap)[0]), WEIGHT_DECIMALS)
                if check_portfolio(w_try, E, D, G, C, cov_mat, vol_cap)["ok"]:
                    sol = _solve_primary(E, D, G, C, ann_returns, cov_mat, prev_weights, vol_cap, seed,
                                         extra_starts=[w_try])
                    best_w = sol[0] if sol is not None else w_try
                    status, E_f, D_f, G_f, C_f = "equity_reduced", E, D, G, C
            if best_w is None:
                D, G, C = get_non_equity(0.50, z)
                w_floor, v_floor = _min_vol_weights(n, 0.50, D, G, C, cov_mat, vol_cap)
                raise OptimizationInfeasible(
                    f"No portfolio satisfies the {vol_cap*100:.0f}% volatility ceiling within the weight "
                    f"bounds, even at the 50% equity floor (lowest achievable volatility "
                    f"{v_floor*100:.2f}%).",
                    {"pe": pe, "pb": pb, "equity_target": E_val, "min_achievable_vol_at_50pct_equity": v_floor,
                     "vol_cap": vol_cap})

    chk = check_portfolio(best_w, E_f, D_f, G_f, C_f, cov_mat, vol_cap)
    if not chk["ok"]:           # defensive: must never happen
        raise OptimizationInfeasible("final constraint validation failed", {"check": chk, "status": status})

    ret_final = portfolio_return(E_f, best_w, D_f, G_f, C_f, ann_returns)
    v_final, sl_vol = chk["portfolio_vol"], portfolio_vol_from_weights(E_f, best_w, D_f, G_f, C_f, cov_mat)[1]
    sharpe = float((ret_final - RF) / v_final) if v_final > 0 else 0.0
    sortino_p = portfolio_sortino(E_f, best_w, D_f, G_f, C_f, ann_returns, semi_vols)
    semi_vol_p = portfolio_semi_vol(E_f, best_w, D_f, G_f, C_f, semi_vols)

    return {
        "pe": pe, "pb": pb,
        "z_pe": round(z_pe, 4), "z_pb": round(z_pb, 4), "z": round(z, 4),
        "equity": round(E_f, 4), "debt": round(D_f, 4), "gold": round(G_f, 4), "cash": round(C_f, 4),
        "port_ret": round(ret_final, 4), "port_vol": round(v_final, 6),
        "sharpe": round(sharpe, 4), "eq_vol": round(sl_vol, 4),
        "fund_weights": [round(float(w), WEIGHT_DECIMALS) for w in best_w],
        "fund_sharpes": [round(float(s), 3) for s in fund_sharpes],
        "fund_returns": [round(float(r), 4) for r in ann_returns],
        "fund_vols": [round(float(v), 4) for v in vols],
        "constraint_ok": True,
        "status": status,
        "equity_target": round(E_val, 4),
        "constraint_check": {k: (round(v, 8) if isinstance(v, float) else v) for k, v in chk.items()},
        "sortino": round(sortino_p, 4), "semi_vol": round(semi_vol_p, 4),
        "concentration_hhi": round(float(np.dot(best_w, best_w)), 4),
        "turnover": round(float(np.sum(np.abs(best_w - prev_weights))), 4),
    }



# ── EFFICIENT FRONTIER ────────────────────────────────────────────────────────

def compute_frontier(ann_returns, cov_mat, z=0.25, n_points=12, semi_vols=None, vol_cap=VOL_CAP):
    """
    Return-risk frontier across equity allocations 50% -> 90% (valuation z held
    fixed). At each equity share the weights maximise the regularised return
    objective subject to the weight bounds and budget ONLY (the volatility
    ceiling is not applied, so this is a sweep of the return-maximising
    optimiser, not a minimum-variance efficient frontier). Weights are
    projected onto the bounds; each point reports whether it is within the cap.
    """
    n = len(ann_returns)
    frontier = []
    w_prev = np.ones(n) / n
    for E_fix in np.linspace(0.50, 0.90, n_points):
        E_fix = float(E_fix)
        D, G, C = get_non_equity(E_fix, z)
        r = minimize(_regularised_objective, np.ones(n) / n, args=(E_fix, D, G, C, ann_returns, w_prev),
                     method='SLSQP', bounds=[(MIN_FUND_W, MAX_FUND_W)] * n,
                     constraints=[{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}],
                     options={'ftol': 1e-12, 'maxiter': 2000})
        if not r.success:
            logger.warning("Frontier point E=%.2f failed: %s", E_fix, r.message)
            continue
        w_opt = np.round(project_weights(r.x), WEIGHT_DECIMALS)
        v, _ = portfolio_vol_from_weights(E_fix, w_opt, D, G, C, cov_mat)
        ret = portfolio_return(E_fix, w_opt, D, G, C, ann_returns)
        frontier.append({"v": round(v, 4), "r": round(ret, 4), "E": round(E_fix, 2),
                         "within_vol_cap": bool(v <= vol_cap + VOL_FEAS_TOL)})
        w_prev = w_opt.copy()
    return sorted(frontier, key=lambda x: x["v"])


# ── ALLOCATION HISTORY ────────────────────────────────────────────────────────

def get_optimizer_state(funds=None, ann_returns=None, cov_mat=None,
                        vols=None, fund_sharpes=None, extra_stats=None):
    """
    Optimiser state. With no arguments returns ILLUSTRATIVE synthetic parameters
    (flagged by the caller); never used for real results.
    """
    if funds is None:
        funds = list(FUNDS_DEFAULT)
        ann_returns, cov_mat, vols = _SYNTHETIC_RETURNS, _SYNTHETIC_COV, _SYNTHETIC_VOLS
        fund_sharpes = (ann_returns - RF) / vols
        extra_stats = {"semi_vols": vols.copy(), "sortinos": (ann_returns - RF) / vols,
                       "raw_cagrs": ann_returns.copy(), "quality_flags": {}}
    if extra_stats is None:
        extra_stats = {"semi_vols": vols.copy(), "sortinos": fund_sharpes.copy(),
                       "raw_cagrs": ann_returns.copy(), "quality_flags": {}}
    return {"funds": funds, "ann_returns": ann_returns, "cov_mat": cov_mat, "vols": vols,
            "fund_sharpes": fund_sharpes, "extra_stats": extra_stats}


# ── DIAGNOSTICS ───────────────────────────────────────────────────────────────

def compute_diagnostics(funds, ann_returns, cov_mat, vols, extra_stats):
    """Equal-weight comparison, correlations and fund Sortino (model basis)."""
    n = len(funds)
    cov = np.asarray(cov_mat, dtype=float)
    v = np.sqrt(np.diag(cov))
    corr = cov / np.outer(v, v)
    w_eq = np.ones(n) / n
    iu = np.triu_indices(n, 1)
    return {
        "funds": list(funds),
        "equal_weight": {"return": float(np.dot(w_eq, ann_returns)),
                         "vol": float(np.sqrt(w_eq @ cov @ w_eq)), "hhi": float(np.sum(w_eq ** 2))},
        "fund_sortino": [float(x) for x in extra_stats["sortinos"]],
        "correlation": [[round(float(x), 4) for x in row] for row in corr],
        "avg_pairwise_correlation": float(np.mean(corr[iu])),
        "min_pair_overlap_obs": extra_stats.get("min_pair_overlap"),
        "psd_adjusted": extra_stats.get("psd_adjusted"),
        "lw_delta": extra_stats.get("lw_delta"),
    }
