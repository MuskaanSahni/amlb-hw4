"""Evaluation of the submitted configuration, plus the rank sweep behind the
choice of sixteen dimensions."""
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import backtest as bt
from hw4lib import load
from make_vectors import PARAMS

comp, mgr, hold, fil = load()
meta, emb = bt.load_content(comp)
mp, ep = bt.load_content(comp, use_pre=True)

def show(tag, r):
    print(f"{tag:<26} LOO  t1={r.get('t1',np.nan):.3f} t2={r.get('t2',np.nan):.3f} "
          f"t3={r['t3']:.3f}   forward t1={r.get('t1_fwd',np.nan):.3f} "
          f"t2={r.get('t2_fwd',np.nan):.3f}", flush=True)

print("n1/n2/n3 are the numbers of listings / listing pairs / investors scored\n")
r = bt.evaluate(PARAMS, comp, mgr, hold, fil, meta, emb, mp, ep, forward=True, verbose=True)
show("SUBMITTED", r)
print("  counts:", {k: r[k] for k in ("n1", "n2", "n3", "n_fwd")})

print("\n== rank sweep (all else held; vectors padded to 16 columns) ==")
for k in [2, 4, 6, 8, 12, 16]:
    show(f"  k={k}", bt.evaluate({**PARAMS, "k": k}, comp, mgr, hold, fil, meta, emb, mp, ep,
                                 forward=True))

print("\n== what each ingredient is worth (drop one at a time) ==")
for tag, over in [("no content at all (warm only)", dict(rho=0.0, w_ridge=0.0, w_text=0.0, w_sic=0.0)),
                  ("no text, SIC only", dict(w_text=0.0)),
                  ("no SIC, text only", dict(w_sic=0.0)),
                  ("no recent-listing blend", dict(rho=0.0)),
                  ("no ridge map", dict(w_ridge=0.0)),
                  ("no common-direction tilt", dict(mgr_c0=0.0, stk_c1=0.0)),
                  ("no position-size weight", dict(size_weight=0.0)),
                  ("single ALS seed", dict(n_seeds=1))]:
    show(f"  {tag}", bt.evaluate({**PARAMS, **over}, comp, mgr, hold, fil, meta, emb, mp, ep,
                                 forward=True))
