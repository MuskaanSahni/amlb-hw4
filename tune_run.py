import sys, os, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hw4lib import load, DEFAULTS
import backtest as bt

comp, mgr, hold, fil = load()
meta, emb = bt.load_content(comp)
meta_pre, emb_pre = bt.load_content(comp, use_pre=True)

def ev(p, **kw):
    return bt.evaluate(p, comp, mgr, hold, fil, meta, emb, meta_pre, emb_pre, **kw)

def show(tag, r):
    print(f"{tag:<34} t1={r.get('t1',np.nan):.3f} t2={r.get('t2',np.nan):.3f} "
          f"t3={r['t3']:.3f} obj={r['obj']:.4f}"
          + (f"   fwd t1={r['t1_fwd']:.3f} t2={r['t2_fwd']:.3f}" if 't1_fwd' in r else ""),
          flush=True)

def sweep(base, name, values, forward=False):
    out = []
    for v in values:
        p = {**base, name: v}
        r = ev(p, forward=forward)
        show(f"  {name}={v}", r)
        out.append((r["obj"], v, r))
    out.sort(key=lambda x: -x[0])
    print(f"  --> best {name}={out[0][1]} obj={out[0][0]:.4f}")
    return out[0][1]

if __name__ == "__main__":
    base = dict(DEFAULTS)
    t0 = time.time()
    show("baseline (content, no tilt)", ev(base, forward=True))
    print(f"[{time.time()-t0:.0f}s]")

    stages = [
        ("center",     [True, False]),
        ("rho",        [0.0, 0.2, 0.35, 0.5, 0.65, 0.8]),
        ("tau",        [0.03, 0.05, 0.08, 0.12, 0.2, 0.4]),
        ("topk",       [8, 15, 25, 40, 70]),
        ("topk_ipo",   [4, 8, 12, 20, 33]),
        ("w_sic",      [0.0, 0.2, 0.4, 0.6, 1.0, 1.5]),
        ("w_cat",      [0.0, 0.15, 0.35]),
        ("fitter",     ["als", "svd"]),
        ("alpha",      [4.0, 8.0, 14.0, 25.0, 40.0]),
        ("reg",        [0.02, 0.05, 0.08, 0.15, 0.3]),
        ("idf",        [0.0, 0.5, 1.0, 1.5]),
        ("half_life",  [0.5, 0.8, 1.3, 2.5, 8.0]),
        ("size_weight",[0.0, 0.25, 0.5, 0.8]),
        ("shrink",     [0.0, 1.0, 3.0, 6.0, 12.0]),
        ("mgr_c1",     [-0.3, -0.15, 0.0, 0.15]),
        ("mgr_c0",     [-0.2, -0.1, 0.0, 0.1]),
        ("stk_c1",     [-0.15, 0.0, 0.15, 0.3]),
    ]
    for rnd in (1, 2):
        for name, vals in stages:
            print(f"\n== round {rnd}: {name} ==", flush=True)
            base[name] = sweep(base, name, vals)
    json.dump(base, open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                      "work", "best_params.json"), "w"), indent=1, default=str)
    print("\nchosen:", json.dumps({k: v for k, v in base.items()}, default=str))
    show("FINAL", ev(base, forward=True, verbose=False))
    print(f"[total {time.time()-t0:.0f}s]")
