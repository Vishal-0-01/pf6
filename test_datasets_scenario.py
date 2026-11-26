import os, json, shutil
import numpy as np, pandas as pd, pytest
from fixture_data import make_fixture_dir
import datasets as DS, scenario as SC, perf, hypotheses as HY, montecarlo as MC, optimizer as OPT

@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    d = str(make_fixture_dir(tmp_path_factory.mktemp("fx")))
    return d, DS.load_all(d)

@pytest.fixture(scope="module")
def scn(fx):
    return SC.run_scenario(fx[1])

# ---- dataset loader / provenance
def test_all_fixture_datasets_valid(fx):
    assert all(v["status"] == "ok" for v in fx[1].values()), {k: v["problems"] for k, v in fx[1].items()}

def test_missing_dataset_reported(tmp_path):
    d = make_fixture_dir(str(tmp_path), skip=("gold",))
    r = DS.load_all(d)
    assert r["gold"]["status"] == "missing" and r["nifty_tri"]["status"] == "ok"
    out = SC.run_scenario(r)
    assert out["evaluated"] is False and out["status"] == "datasets_unavailable"

def test_checksum_tamper_detected(tmp_path):
    d = make_fixture_dir(str(tmp_path))
    with open(os.path.join(d, "debt.csv"), "a") as f: f.write("2024-12-31,999\n")
    assert DS.load_dataset("debt", d)["status"] == "invalid"

def test_non_daily_or_short_series_invalid(tmp_path):
    d = make_fixture_dir(str(tmp_path))
    df = pd.read_csv(os.path.join(d, "cash.csv"), parse_dates=["date"])
    df = df[df["date"].dt.day == 28]                         # monthly-ish
    p = os.path.join(d, "cash.csv"); df.to_csv(p, index=False)
    prov = DS.read_provenance(d); prov["cash"]["sha256"] = DS.sha256_file(p); DS.write_provenance(prov, d)
    r = DS.load_dataset("cash", d)
    assert r["status"] == "invalid" and r["problems"]

def test_shipped_data_dir_contains_no_market_data():
    shipped = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
    assert not [f for f in os.listdir(shipped) if f.endswith(".csv")]
    assert all(v["status"] == "missing" for v in DS.load_all(shipped).values())

def test_fingerprint_changes_with_data(tmp_path):
    d = make_fixture_dir(str(tmp_path)); f1 = DS.fingerprint_data(d)
    with open(os.path.join(d, "cash.csv"), "a") as f: f.write("\n")
    assert DS.fingerprint_data(d) != f1

# ---- independent recomputation of the scenario
def _indep_levels(d, key):
    df = pd.read_csv(os.path.join(d, f"{key}.csv"), parse_dates=["date"])
    return dict(zip(df["date"], df["value"]))

def test_scenario_independent_replay(fx, scn):
    d, _ = fx
    L = {k: _indep_levels(d, k) for k in ("nifty_tri", "debt", "gold", "cash")}
    common = sorted(set(L["nifty_tri"]) & set(L["debt"]) & set(L["gold"]) & set(L["cash"]))
    base = max(x for x in common if x < pd.Timestamp("2014-01-01"))
    dates = [x for x in common if base <= x <= pd.Timestamp("2024-12-31")]
    assert [str(x.date()) for x in dates] == scn["series"]["dates"]
    order = ["nifty_tri", "debt", "gold", "cash"]
    # weights per year taken from the reported decisions, re-validated independently
    W = {}
    for rec in scn["decisions"]:
        w = rec["weights_final"]; assert abs(sum(w) - 1) < 1e-9 and 0.5 - 1e-9 <= w[0] <= 0.9 + 1e-9
        W[rec["year"]] = w
    vals, series, cur_year, tot = None, [100.0], None, 100.0
    for a, b in zip(dates[:-1], dates[1:]):
        if b.year != cur_year:
            cur_year = b.year; vals = [tot * x for x in W[cur_year]]
        vals = [v * (L[k][b] / L[k][a]) for v, k in zip(vals, order)]
        tot = sum(vals); series.append(tot)
    series = np.array(series)
    assert np.allclose(series, scn["series"]["wealth"]["dynamic_constrained"], rtol=0, atol=2e-4)   # API rounds to 4 dp
    dd = series / np.maximum.accumulate(series) - 1
    assert np.allclose(dd, scn["series"]["drawdown"]["dynamic_constrained"], atol=1e-6)
    m = scn["metrics"]["dynamic_constrained"]
    assert m["max_drawdown"] == pytest.approx(dd.min(), abs=1e-6)
    yrs = (dates[-1] - dates[0]).days / 365.25
    assert m["cagr"] == pytest.approx((series[-1] / 100) ** (1 / yrs) - 1, abs=1e-9)
    r = series[1:] / series[:-1] - 1
    ppy = len(r) / yrs
    assert m["volatility"] == pytest.approx(r.std(ddof=1) * np.sqrt(ppy), abs=1e-9)
    assert m["sharpe"] == pytest.approx(((series[-1] / 100) ** (1 / yrs) - 1 - 0.065) / (r.std(ddof=1) * np.sqrt(ppy)), abs=1e-9)

def test_nifty_tri_metrics_independent(fx, scn):
    d, _ = fx
    lv = pd.Series(_indep_levels(d, "nifty_tri")).sort_index()
    common = sorted(set(lv.index) & set(_indep_levels(d, "debt")) & set(_indep_levels(d, "gold")) & set(_indep_levels(d, "cash")))
    sel = pd.Series([lv[x] for x in common], index=common)
    sel = sel[(sel.index >= sel.index[sel.index < "2014-01-01"][-1]) & (sel.index <= "2024-12-31")]
    w = 100 * sel / sel.iloc[0]
    m = scn["metrics"]["nifty_50_tri"]
    assert m["max_drawdown"] == pytest.approx((w / w.cummax() - 1).min(), abs=1e-9)
    # calendar year returns
    ye = w.groupby(w.index.year).last()
    prev = 100.0
    for y, v in ye.items():
        if y < 2014:
            prev = v; continue
        assert m["calendar_year_returns"][y] == pytest.approx(v / prev - 1, abs=1e-9); prev = v

def test_daily_drawdown_not_zero_when_every_calendar_year_is_positive():
    idx = pd.bdate_range("2013-12-02", "2016-12-30")
    r = np.full(len(idx), 0.0); r[:] = 0.0008
    for y in (2014, 2015, 2016):                       # dip 10% mid-year, recover and end the year up
        m = (idx >= f"{y}-03-01") & (idx <= f"{y}-03-31"); r[m] = (0.90) ** (1 / m.sum()) - 1
    s, w = perf.summarize(pd.Series(r[1:], index=idx[1:]), idx[0])
    ann = [v for y, v in s["calendar_year_returns"].items() if y in (2014, 2015)]
    assert len(ann) == 2 and all(x > 0 for x in ann) and s["max_drawdown"] < -0.09        # annual-only drawdown would be 0

def test_decisions_use_only_information_available_at_decision_date(fx):
    d, loaded = fx
    base = SC.run_scenario(loaded)
    # corrupt every valuation reading AFTER 31 Dec 2018 and all returns after 2018: 2014-2019 decisions must not move
    v = loaded["nifty_valuation"]["df"].copy(); v.loc["2019-01-01":, :] = [99.0, 9.0]
    l2 = {k: dict(x) for k, x in loaded.items()}; l2["nifty_valuation"] = {**loaded["nifty_valuation"], "df": v}
    for k in ("nifty_tri", "debt", "gold", "cash"):
        df = loaded[k]["df"].copy(); df.loc["2019-01-01":, "value"] *= np.random.default_rng(3).uniform(.5, 1.5, (df.index >= "2019-01-01").sum())
        l2[k] = {**loaded[k], "df": df}
    alt = SC.run_scenario(l2)
    for a, b in zip(base["decisions"], alt["decisions"]):
        if a["year"] <= 2019:
            assert a["weights_final"] == b["weights_final"] and a["pe"] == b["pe"], a["year"]

def test_decision_math_independent(scn):
    for r in scn["decisions"]:
        z = ((r["pe"] - 22.0) / 5.0 + (r["pb"] - 3.2) / 0.6) / 2
        e = min(0.9, max(0.5, 0.70 - 0.10 * max(-2, min(2, z))))
        assert r["equity_target"] == pytest.approx(e, abs=1e-12)
        assert r["equity_final"] <= r["equity_target"] + 1e-12
        assert sum(r["weights_final"]) == pytest.approx(1, abs=1e-9)
        assert r["constraint_status"] in ("met", "reduced", "breached_at_floor", "not_checked_insufficient_trailing_data")
        if r["constraint_status"] in ("met", "reduced"):
            assert r["exante_vol_final"] <= 0.10 + 1e-9
        if r["constraint_status"] == "reduced":
            assert r["equity_final"] < r["equity_target"]

def test_valuation_missing_before_decision_date_fails_loudly(fx):
    d, loaded = fx
    v = loaded["nifty_valuation"]["df"].loc["2015-03-01":]
    l2 = {**loaded, "nifty_valuation": {**loaded["nifty_valuation"], "df": v}}
    with pytest.raises(SC.ScenarioError):
        SC.run_scenario(l2)

# ---- hypotheses
def test_h1_h3_computed_and_consistent(scn):
    h1, h3 = HY.evaluate_h1_h3(scn)
    m = scn["metrics"]
    assert h1["difference"] == pytest.approx(m["dynamic_constrained"]["sharpe"] - m["static_70_18_10_2"]["sharpe"])
    lo, hi = h1["ci95"]; assert lo < hi
    exp = ("SUPPORTED" if h1["difference"] > 0 and lo > 0 else "DIRECTIONALLY SUPPORTED (not statistically significant)" if h1["difference"] > 0 else "NOT SUPPORTED")
    assert h1["verdict"] == exp
    assert h3["verdict"] == ("SUPPORTED" if abs(m["dynamic_constrained"]["max_drawdown"]) < abs(m["nifty_50_tri"]["max_drawdown"]) else "NOT SUPPORTED")
    h1b, _ = HY.evaluate_h1_h3(scn); assert h1b["ci95"] == h1["ci95"]          # seeded: reproducible

def test_h1_h3_not_evaluated_without_data():
    h1, h3 = HY.evaluate_h1_h3({"evaluated": False, "message": "x"})
    assert h1["verdict"] == h3["verdict"] == "NOT EVALUATED"

def test_hypothesis_verdict_can_be_negative():
    # a scenario in which the 'dynamic' series is strictly worse than static must give NOT SUPPORTED
    idx = pd.bdate_range("2014-01-01", periods=600)
    rng = np.random.default_rng(1)
    st = pd.Series(rng.normal(0.0006, 0.005, 600), index=idx); dy = st * 0.5 - 0.0002
    sc = {"evaluated": True, "_returns": {"dynamic_constrained": dy, "static_70_18_10_2": st, "nifty_50_tri": st * 2},
          "metrics": {k: perf.summarize(v, idx[0] - pd.Timedelta(days=1))[0] for k, v in
                      {"dynamic_constrained": dy, "static_70_18_10_2": st, "nifty_50_tri": st * 2, "dynamic_target_only": dy}.items()}}
    h1, h3 = HY.evaluate_h1_h3(sc)
    assert h1["verdict"] == "NOT SUPPORTED" and h3["verdict"] == "SUPPORTED"      # TRI proxy has twice the risk here
