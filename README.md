# HW4: Who Should Be in the Room (Applied ML for Business)

Run from a folder that contains the course `data/` directory alongside these files.

| File | Purpose |
|---|---|
| `make_vectors.py` | Reproduces `stocks.csv` and `managers.csv` from `data/` and `external.parquet`. Deterministic, with fixed component signs. |
| `fetch_external.py` | Builds `external.parquet` from SEC EDGAR: dated filing text, SIC from each filing's header, bge-base-en-v1.5 embeddings (approved revision). Columns `e*`/`sic` are the final features; `b*`/`bt_sic` are the back-test features, all public before 2025-07-01 or before the listing date. |
| `model.py` | Shared helpers used by the back-tests. |
| `eval2.py` | Back-test framework (Test 1/2 tuning and held-out splits, Test 3 analogue); running it prints the tuning-split grid. |
| `eval3.py`, `eval4.py` | First factor kept vs dropped; content settings with all factors kept. |
| `eval6.py` | Blend rule and investor-profile weight on the Test 3 analogue. |
| `eval5.py` | Final model vs earlier version vs no-content baseline (the table in design.md). |
| `eval7.py` | Appetite-weight sensitivity on the held-out split; first-factor check for the final model. |
| `evalk.py` | SVD rank within the final model. |
