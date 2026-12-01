"""Robustness pass: re-check each chosen setting one at a time around the point
the coordinate search landed on, sweep the rank, and report the forward folds."""
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hw4lib import load, DEFAULTS
import backtest as bt

comp, mgr, hold, fil = load()
meta, emb = bt.load_content(comp)
meta_pre, emb_pre = bt.load_content(comp, use_pre=True)
BEST = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   "work", "best_params.json")))
for k in ("k", "iters", "topk", "topk_ipo", "seed"):
    if k in BEST:
        BEST[k] = int(BEST[k])
BEST["center"] = bool(BEST["center"]) if isinstance(BEST["center"], bool) else BEST["center"] == "True"


def ev(p, **kw):
    return bt.evaluate(p, comp, mgr, hold, fil, meta, emb, meta_pre, emb_pre, **kw)


def show(tag, r):
    print(f"{tag:<30} t1={r.get('t1',np.nan):.3f} t2={r.get('t2',np.nan):.3f} "
          f"t3={r['t3']:.3f} obj={r['obj']:.4f}"
          + (f"  | forward t1={r['t1_fwd']:.3f} t2={r['t2_fwd']:.3f}" if 't1_fwd' in r else ""),
          flush=True)


if __name__ == "__main__":
    show("chosen", ev(BEST, forward=True))
    print("\n== rank (padded to 16 columns) ==")
    for k in [4, 6, 8, 12, 16]:
        show(f"  k={k}", ev({**BEST, "k": k}))
    print("\n== seed stability (ALS init) ==")
    for s in [0, 1, 2, 3]:
        show(f"  seed={s}", ev({**BEST, "seed": s}))
    print("\n== one-at-a-time re-check ==")
    grid = dict(rho=[0.35, 0.5, 0.65, 0.8], tau=[0.12, 0.2, 0.4, 0.8],
                topk=[8, 15, 25], topk_ipo=[8, 16, 33], w_sic=[0.4, 0.7, 1.0, 1.5],
                w_cat=[0.0, 0.1], shrink=[0.0, 3.0, 6.0, 12.0],
                alpha=[8.0, 14.0, 25.0], reg=[0.05, 0.08, 0.15],
                idf=[0.0, 0.5, 1.0, 1.5], half_life=[0.8, 1.3, 2.5, 8.0],
                size_weight=[0.0, 0.25, 0.5], mgr_c1=[-0.2, -0.1, 0.0, 0.1],
                mgr_c0=[-0.1, 0.0, 0.1], stk_c1=[-0.1, 0.0, 0.1, 0.2],
                fitter=["als", "svd"])
    for name, vals in grid.items():
        print(f" -- {name} (chosen {BEST.get(name)})")
        for v in vals:
            show(f"    {name}={v}", ev({**BEST, name: v}))
