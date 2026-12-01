# HW4 — Who should be in the room

Two tables, `stocks.csv` (197 × 16) and `managers.csv` (200 × 16), in one shared
space where cosine scores how well a stock suits an investor.

## Reproducing the tables

`make_vectors.py` runs offline. It needs the four supplied files in `data/`
(not committed here) and `external.parquet`, and is deterministic — every seed
is fixed, and two runs agree exactly.

```
python make_vectors.py
python check_tables.py stocks.csv managers.csv   # the checker supplied with the brief
```

## Files

| file | what it is |
|---|---|
| `make_vectors.py` | builds the two tables; offline, deterministic |
| `hw4lib.py` | the model: holdings matrix, ALS, the cold-start map |
| `external.parquet` | the one outside data file — SEC industry codes, business prose and its encoder vectors for all 197 companies |
| `build_external.py` | the online step that produced `external.parquet` from EDGAR |
| `backtest.py` | the forward folds and the leave-one-listing-out test |
| `tune_run.py`, `tune_check.py`, `final_eval.py` | the search over design choices, the robustness pass and the final numbers |
| `design.md`, `answers.md` | the written parts |

## Rebuilding `external.parquet`

Only needed to redo the collection; the committed file is enough to reproduce
the tables.

```
SEC_USER_AGENT="Your Name your.email@example.com" python build_external.py
```

SEC asks automated clients to identify themselves and to stay under ten
requests a second; the script sleeps between requests, and you should put your
own name and e-mail in `SEC_USER_AGENT`. It downloads
`BAAI/bge-base-en-v1.5` at revision `70e8c52057794ed37381f7da00a03097927500a7`,
one of the six models the brief permits.
