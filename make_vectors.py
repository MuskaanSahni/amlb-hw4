"""make_vectors.py -- build stocks.csv and managers.csv for HW4.

Offline and deterministic: it reads only `data/` (the four supplied files) and
`external.parquet` (everything brought in from outside, produced by the online
step in build_external.py), and writes the two 16-column tables.

    python make_vectors.py

Everything substantive lives in hw4lib.py, which backtest.py also imports, so
the tables that are submitted come out of exactly the code that was tested.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hw4lib import DATA, DEFAULTS, HERE, K, QUARTERS, build_vectors, load, unit

# The information cutoff in the handout: only holdings public by this date, and
# for a 2026 listing only information published before that listing came out.
CUTOFF = "2026-03-02"

# Settings chosen on the back-tests in backtest.py; see design.md.
PARAMS = dict(DEFAULTS)
PARAMS.update(
    # --- the factorisation of the holdings matrix ---
    fitter="als", k=16, reg=0.15, alpha=8.0, iters=25, seed=0, n_seeds=5,
    half_life=1.3,        # a quarter counts half as much as the one after it
    size_weight=0.8,      # weight a position by its share of the investor's book
    idf=0.0,              # no extra down-weighting of widely held stocks
    # --- the content side ---
    w_text=1.0, w_sic=1.0, w_cat=0.0, center=False,
    topk=8, tau=0.2,      # sector blend: eight neighbours, moderately sharp
    topk_ipo=33, rho=0.5, # half the cold vector is the recent-listing blend
    w_ridge=0.2, ridge_lam=3.0,   # signed ridge map, to separate near-identical peers
    shrink=12.0,          # how fast a stock trusts its own factors over content
    # --- explicit control of the common direction ---
    mgr_c0=-0.2,          # investors tilted away from the market average
    mgr_c1=0.0,
    stk_c0=0.0, stk_c1=0.15,   # a mild popularity tilt on stocks
)


def main() -> None:
    comp, mgr, hold, fil = load()
    ext = pd.read_parquet(os.path.join(HERE, "external.parquet"))
    ext = ext.set_index("stock_id").loc[comp.stock_id].reset_index()

    ecols = [c for c in ext.columns if c.startswith("e") and c[1:].isdigit()]
    emb = ext[ecols].to_numpy(dtype=float)
    meta = {"sic": ext.sic.fillna("").tolist(),
            "filer_category": ext.filer_category.fillna("").tolist()}

    # a reference company counts as a recent listing if it listed in 2025 H2
    is_ipo = [(s.status == "ipo_2025H2") for s in comp.itertuples()]
    query_ipo = [(s.status != "established") for s in comp.itertuples()]

    usable = hold[hold.filing_date < CUTOFF]
    assert usable.filing_date.max() < CUTOFF
    X, Y = build_vectors(usable, QUARTERS, mgr.manager_id.tolist(), comp.stock_id.tolist(),
                         meta, emb, is_ipo, PARAMS, query_ipo=query_ipo)
    X, Y = unit(X), unit(Y)

    cols = [f"d{j}" for j in range(1, K + 1)]
    s = pd.DataFrame(Y, columns=cols)
    s.insert(0, "stock_id", comp.stock_id.values)
    m = pd.DataFrame(X, columns=cols)
    m.insert(0, "manager_id", mgr.manager_id.values)

    s.to_csv(os.path.join(HERE, "stocks.csv"), index=False, float_format="%.10g")
    m.to_csv(os.path.join(HERE, "managers.csv"), index=False, float_format="%.10g")
    print(f"wrote stocks.csv {s.shape} and managers.csv {m.shape}")


if __name__ == "__main__":
    main()
