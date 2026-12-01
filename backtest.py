"""backtest.py -- historical checks that mirror the three marked tests.

No part of a back-test may use information that was not public at its simulated
decision date: the holdings window is cut by filing_date, and for the 2025
listings the company prose is the pre-listing prospectus, not the later 10-K.

Usage:  python backtest.py            (runs the default grid)
"""
from __future__ import annotations

import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hw4lib import (DATA, HERE, QUARTERS, auc, build_vectors, load, unit)

EXT = os.path.join(HERE, "external.parquet")


def first_quarter_on_or_after(date: str) -> str | None:
    for q in QUARTERS:
        if q >= date:
            return q
    return None


def load_content(comp, use_pre=False):
    ext = pd.read_parquet(EXT).set_index("stock_id").loc[comp.stock_id].reset_index()
    ecols = [c for c in ext.columns if c.startswith("e") and c[1:].isdigit()]
    emb = ext[ecols].to_numpy(dtype=float)
    if use_pre:
        pcols = [c for c in ext.columns if c.startswith("p") and c[1:].isdigit()]
        if pcols:
            pre = ext[pcols].to_numpy(dtype=float)
            has = np.abs(pre).sum(1) > 0
            emb = np.where(has[:, None], pre, emb)
    meta = {"sic": ext.sic.fillna("").tolist(),
            "filer_category": ext.filer_category.fillna("").tolist()}
    return meta, emb


# --------------------------------------------------------------------------- #
# test 1 and test 2 analogues: the 2025 H2 listings, cold-started
# --------------------------------------------------------------------------- #
# Each fold is one simulated decision date D.  Holdings are those filed strictly
# before D; the listings scored are the ones that came to market on or after D;
# ownership is read at the first quarter-end on or after each listing date --
# the same shape as the marked Test 1, where D is 2 March 2026.
FOLDS = [
    dict(name="2025Q3", D="2025-07-01", train=["2025-03-31"],
         lo="2025-07-01", hi="2025-09-30", eval_q="2025-09-30"),
    dict(name="2025Oct", D="2025-10-01", train=["2025-03-31", "2025-06-30"],
         lo="2025-10-01", hi="2025-11-19", eval_q="2025-12-31"),
    # the only window in which earlier listings are themselves already held, so
    # the only one that can say anything about leaning on recent listings
    dict(name="2025Dec", D="2025-11-20",
         train=["2025-03-31", "2025-06-30", "2025-09-30"],
         lo="2025-11-20", hi="2025-12-31", eval_q="2025-12-31"),
]


def bt12_fold(fold, comp, mgr, hold, fil, meta, emb, params, min_holders=3, verbose=False):
    mgr_ids = mgr.manager_id.tolist()
    stock_ids = comp.stock_id.tolist()
    D, q = fold["D"], fold["eval_q"]

    # a reference stock is "a recent listing" if it had listed by D
    is_ipo_ref = [(s.status != "established" and s.listing_date != "" and s.listing_date < D)
                  for s in comp.itertuples()]
    query_ipo = [s.status != "established" for s in comp.itertuples()]

    X, Y = build_vectors(hold[hold.filing_date < D], fold["train"], mgr_ids, stock_ids,
                         meta, emb, is_ipo_ref, params, query_ipo=query_ipo)
    Xu = unit(X)
    filers = [m for m in mgr_ids if m in set(fil[fil.quarter_end == q].manager_id)]
    fidx = [mgr_ids.index(m) for m in filers]

    targets = comp[(comp.status == "ipo_2025H2") &
                   (comp.listing_date >= fold["lo"]) & (comp.listing_date <= fold["hi"])]
    per_stock, cold, posmap = {}, {}, {}
    for _, row in targets.iterrows():
        pos = set(hold[(hold.quarter_end == q) & (hold.stock_id == row.stock_id)].manager_id)
        if len(pos) < min_holders:
            continue
        v = Y[stock_ids.index(row.stock_id)]          # cold: no holdings existed at D
        lab = np.array([1 if m in pos else 0 for m in filers])
        a = auc(Xu[fidx] @ v, lab)
        if a is None:
            continue
        per_stock[row.stock_id], cold[row.stock_id], posmap[row.stock_id] = a, v, pos

    t1 = float(np.mean(list(per_stock.values()))) if per_stock else float("nan")

    pair = []
    for a_id, b_id in itertools.combinations(sorted(cold), 2):
        onlyA = posmap[a_id] - posmap[b_id]
        onlyB = posmap[b_id] - posmap[a_id]
        if not onlyA or not onlyB:
            continue
        iA = [mgr_ids.index(m) for m in sorted(onlyA)]
        iB = [mgr_ids.index(m) for m in sorted(onlyB)]
        d_i = Xu[iA] @ (cold[a_id] - cold[b_id])
        d_j = Xu[iB] @ (cold[b_id] - cold[a_id])
        D2 = d_i[:, None] + d_j[None, :]
        pair.append(float((np.sign(D2) * 0.5 + 0.5).mean()))
    t2 = float(np.mean(pair)) if pair else float("nan")
    if verbose:
        print(f"   [{fold['name']}] per-listing AUC:",
              {k: round(v, 3) for k, v in sorted(per_stock.items())})
    return t1, t2, len(per_stock), len(pair)


def bt12(comp, mgr, hold, fil, meta, emb, params, min_holders=3, verbose=False):
    out = [bt12_fold(f, comp, mgr, hold, fil, meta, emb, params, min_holders, verbose)
           for f in FOLDS]
    t1 = float(np.nanmean([o[0] for o in out]))
    t2 = float(np.nanmean([o[1] for o in out]))
    return t1, t2, sum(o[2] for o in out), sum(o[3] for o in out)


# --------------------------------------------------------------------------- #
# test 3 analogue: new holdings in Q4 2025, decided at 15 Nov 2025
# --------------------------------------------------------------------------- #
def bt3(comp, mgr, hold, fil, meta, emb, params, decision="2025-11-15",
        train=("2025-03-31", "2025-06-30", "2025-09-30"), prev="2025-09-30",
        target="2025-12-31", min_new=3, groups=4):
    mgr_ids = mgr.manager_id.tolist()
    stock_ids = comp.stock_id.tolist()
    is_ipo = [(s.status != "established" and s.listing_date != ""
               and s.listing_date < decision) for s in comp.itertuples()]
    X, Y = build_vectors(hold[hold.filing_date < decision], list(train), mgr_ids,
                         stock_ids, meta, emb, is_ipo, params)
    Xu, Yu = unit(X), unit(Y)

    tradable = [s.stock_id for s in comp.itertuples()
                if s.status == "established" or (s.listing_date and s.listing_date <= prev)]
    tset = set(tradable)
    held_prev = hold[hold.quarter_end == prev].groupby("manager_id").stock_id.apply(set).to_dict()
    held_next = hold[hold.quarter_end == target].groupby("manager_id").stock_id.apply(set).to_dict()

    new_holders = {s: 0 for s in tradable}
    for m in mgr_ids:
        for s in held_next.get(m, set()) - held_prev.get(m, set()):
            if s in new_holders:
                new_holders[s] += 1
    cands = [s for s in tradable if new_holders[s] >= min_new]

    pop = {s: len(set(hold[(hold.quarter_end == prev) & (hold.stock_id == s)].manager_id))
           for s in cands}
    order = sorted(cands, key=lambda s: pop[s])
    bucket = {s: min(i * groups // max(len(order), 1), groups - 1) for i, s in enumerate(order)}

    filers = set(fil[fil.quarter_end == target].manager_id)
    si = {s: i for i, s in enumerate(stock_ids)}
    per_mgr = []
    for m in mgr_ids:
        if m not in filers:
            continue
        prevset = held_prev.get(m, set())
        nxt = held_next.get(m, set())
        gs = []
        for g in range(groups):
            cs = [s for s in cands if bucket[s] == g and s not in prevset]
            if len(cs) < 3:
                continue
            lab = np.array([1 if s in nxt else 0 for s in cs])
            if lab.sum() == 0 or lab.sum() == len(cs):
                continue
            sc = Yu[[si[s] for s in cs]] @ Xu[mgr_ids.index(m)]
            a = auc(sc, lab)
            if a is not None:
                gs.append(a)
        if gs:
            per_mgr.append(float(np.mean(gs)))
    return (float(np.mean(per_mgr)) if per_mgr else float("nan")), len(per_mgr), len(cands)


def evaluate(params, comp, mgr, hold, fil, meta, emb, meta_pre=None, emb_pre=None,
             verbose=False, loo=True, forward=True):
    """Return the three analogues.  `*_pre` is the content snapshot that existed
    before each 2025 listing came to market; it is what the cold-start tests use."""
    mp, ep = (meta_pre, emb_pre) if emb_pre is not None else (meta, emb)
    out = {}
    if forward:
        t1, t2, n1, n2 = bt12(comp, mgr, hold, fil, mp, ep, params, verbose=verbose)
        out.update(t1_fwd=t1, t2_fwd=t2, n_fwd=n1)
    if loo:
        t1l, t2l, n1l, n2l = bt_loo(comp, mgr, hold, fil, mp, ep, params, verbose=verbose,
                                    emb_ref=params.get("_emb_ref"))
        out.update(t1=t1l, t2=t2l, n1=n1l, n2=n2l)
    t3, n3, nc = bt3(comp, mgr, hold, fil, meta, emb, params)
    out.update(t3=t3, n3=n3)
    out["obj"] = float(np.nanmean([out.get("t1", np.nan), out.get("t2", np.nan), t3]))
    return out


if __name__ == "__main__":
    comp, mgr, hold, fil = load()
    meta, emb = load_content(comp)
    meta_pre, emb_pre = load_content(comp, use_pre=True)
    res = evaluate({}, comp, mgr, hold, fil, meta, emb, meta_pre, emb_pre, verbose=True)
    print(json.dumps(res, indent=2))


# --------------------------------------------------------------------------- #
# leave-one-listing-out: the closest analogue of the real Test 1 / Test 2
# --------------------------------------------------------------------------- #
# The forward folds above are honest about time but thin: in the only window
# that has recent listings to lean on, four listings qualify.  Here instead the
# clock is left at the real decision date -- four quarters of holdings, 33
# listings from 2025 already held -- and one listing at a time is deleted from
# the holdings file entirely, so it is as cold as a 2026 listing is.  Its
# owners at the first quarter-end on or after it listed are the outcome.  The
# model still sees other quarters that postdate that listing, so the level is
# optimistic; what it is used for is the ordering of design choices.
def bt_loo(comp, mgr, hold, fil, meta, emb, params, min_holders=3, verbose=False,
           emb_ref=None):
    mgr_ids = mgr.manager_id.tolist()
    stock_ids = comp.stock_id.tolist()
    is_ipo = [s.status != "established" and s.listing_date != "" for s in comp.itertuples()]
    held = {q: hold[hold.quarter_end == q].groupby("stock_id").manager_id.apply(set).to_dict()
            for q in QUARTERS}

    targets = []
    for s in comp[comp.status == "ipo_2025H2"].itertuples():
        q = first_quarter_on_or_after(s.listing_date)
        if q is None:
            continue
        pos = held[q].get(s.stock_id, set())
        if len(pos) >= min_holders:
            targets.append((s.stock_id, q, pos))

    per_stock, cold, posmap, Xref = {}, {}, {}, None
    for sid, q, pos in targets:
        X, Y = build_vectors(hold[hold.stock_id != sid], QUARTERS, mgr_ids, stock_ids,
                             meta, emb, is_ipo, params, emb_ref=emb_ref)
        Xu = unit(X)
        if Xref is None:
            Xref = Xu
        filers = sorted(set(fil[fil.quarter_end == q].manager_id) & set(mgr_ids))
        fidx = [mgr_ids.index(m) for m in filers]
        v = Y[stock_ids.index(sid)]
        a = auc(Xu[fidx] @ v, np.array([1 if m in pos else 0 for m in filers]))
        if a is not None:
            per_stock[sid], cold[sid], posmap[sid] = a, v, pos
    t1 = float(np.mean(list(per_stock.values()))) if per_stock else float("nan")

    pair = []
    for a_id, b_id in itertools.combinations(sorted(cold), 2):
        onlyA, onlyB = posmap[a_id] - posmap[b_id], posmap[b_id] - posmap[a_id]
        if not onlyA or not onlyB:
            continue
        iA = [mgr_ids.index(m) for m in sorted(onlyA)]
        iB = [mgr_ids.index(m) for m in sorted(onlyB)]
        d = (Xref[iA] @ (cold[a_id] - cold[b_id]))[:, None] + \
            (Xref[iB] @ (cold[b_id] - cold[a_id]))[None, :]
        pair.append(float((np.sign(d) * 0.5 + 0.5).mean()))
    t2 = float(np.mean(pair)) if pair else float("nan")
    if verbose:
        print("   [LOO] per-listing AUC:", {k: round(v, 3) for k, v in sorted(per_stock.items())})
    return t1, t2, len(per_stock), len(pair)
