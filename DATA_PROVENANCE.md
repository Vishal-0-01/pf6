# Data provenance

| Data | Source | Retrieval | Stored in project? |
|---|---|---|---|
| Fund NAVs (14 schemes + proxy) | AMFI data via mftool / mfapi.in at run time | each (re)start, timestamp in `/health` | No (fetched live; cache keyed by fingerprint, TTL 24 h) |
| Nifty 50 TRI | NSE Indices (official download, to be imported by you) | recorded at import | `data/nifty_tri.csv` after import |
| Nifty 50 P/E, P/B | NSE Indices (to be imported by you) | recorded at import | `data/nifty_valuation.csv` after import |
| Gold, debt, cash proxies | Your choice (e.g. mfapi.in NAV series via `import-mfapi`, scheme name verified) | recorded at import | `data/gold.csv`, `debt.csv`, `cash.csv` after import |

`data/provenance.json` holds, per dataset: file, source, retrieved_on, SHA-256, start, end, observations, median spacing
and maximum gap. The loader recomputes the checksum and rejects altered files. The delivered project contains none of these
datasets: the build environment had no network access, and no market value may be typed in or estimated.
The model's fixed constants (P/E 22 +/- 5, P/B 3.2 +/- 0.6, defensive return/volatility/correlation assumptions, 12% prior,
6.5% risk-free) are ASSUMPTIONS and have no verified source in the code; document their basis in the dissertation.
