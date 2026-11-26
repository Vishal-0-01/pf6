# Hypothesis tests (verdict rules fixed in `hypotheses.py` before any result)

| | Statement | Data | Rule |
|---|---|---|---|
| H1 | Dynamic allocation Sharpe > static 70/18/10/2 | historical scenario (daily) | difference of Sharpe; paired moving-block bootstrap (block 21, B=2000, seed 20260825), 95% percentile CI. SUPPORTED if diff > 0 and CI lower bound > 0; DIRECTIONALLY SUPPORTED if diff > 0 but CI includes 0; else NOT SUPPORTED |
| H2 | Optimised sleeve volatility < equal-weight sleeve, comparable expected return | fund NAVs | Comparable = optimised expected return >= equal-weight return - 1.0 pp. SUPPORTED if lower vol and comparable; LOWER VOLATILITY BUT RETURN NOT COMPARABLE; NOT SUPPORTED if vol not lower. Primary evidence is ex-ante and in-sample. Realised in-sample and a single-split hold-out (fit on first half of the common window, volatility on the second) are reported alongside |
| H3 | Dynamic portfolio max drawdown < Nifty 50 TRI | historical scenario (daily) | SUPPORTED if |MDD dynamic| < |MDD TRI|; bootstrap interval for the difference reported |

If a dataset is missing the verdict is NOT EVALUATED. Results are produced by the running application
(`/api/hypotheses`) from the imported data; this document contains no results. The 1.0 pp tolerance is a researcher
choice and should be justified in the dissertation. The optimiser maximises return subject to a ceiling; H2 is not guaranteed.
