# Historical benchmark datasets

This folder is intentionally EMPTY of market data in the delivered project. The ZIP contains no Nifty, valuation,
gold, debt or cash series because none could be retrieved from the build environment (no network access), and
the project rule is that data are never typed in, estimated or generated.

Import real data with `tools/build_dataset.py` (see its header). Each import writes `data/<key>.csv` and an entry
in `data/provenance.json` with source, retrieval date, date range, observation count and SHA-256 checksum.
The application re-computes the checksum on every start; a changed file is rejected.

| key | what it must be | frequency | coverage needed |
|---|---|---|---|
| nifty_tri | Nifty 50 **Total Returns** Index (NSE Indices). Not the price index | daily | from about Jan 2011 to Dec 2024 |
| nifty_valuation | Nifty 50 trailing P/E and P/B (NSE Indices) | daily or month-end | a reading within 10 days before 31 Dec of each year 2013-2023, and the latest available |
| gold | INR gold (e.g. a gold ETF NAV series) | daily | same as nifty_tri |
| debt | debt proxy (e.g. gilt / short-duration fund NAV) | daily | same |
| cash | cash proxy (liquid fund NAV or money-market index) | daily | same |

Choice of gold, debt and cash proxies is a research decision that you must make and document. Direct-plan NAV
series only exist from January 2013, so 3-year trailing statistics for 2014 are unavailable for such proxies; where
fewer than 252 trailing observations exist, the scenario records that the volatility check was skipped.
If a dataset is missing or invalid the scenario, hypotheses H1 and H3 report "NOT EVALUATED".
