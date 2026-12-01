"""hw4lib.py -- shared machinery for HW4: holdings matrices, the latent factor
model, the content-based cold-start map, and the three back-tests that mirror
the marked tests.  make_vectors.py and backtest.py both import this."""
from __future__ import annotations

import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
QUARTERS = ["2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31"]
K = 16


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def load():
    comp = pd.read_csv(os.path.join(DATA, "companies.csv"), dtype=str).fillna("")
    mgr = pd.read_csv(os.path.join(DATA, "manager_info.csv"))
    hold = pd.read_csv(os.path.join(DATA, "holdings.csv"), dtype={"manager_id": str, "stock_id": str})
    fil = pd.read_csv(os.path.join(DATA, "filings.csv"), dtype=str)
    return comp, mgr, hold, fil


def confidence_matrix(hold, mgr_ids, stock_ids, quarters, half_life=1.0, size_weight=0.5):
    """Managers x stocks matrix of holding confidence.

    A position counts once per quarter it is reported, discounted geometrically
    as the quarter gets older, and scaled by how big the position is inside that
    manager's own reported book, so a 5% stake says more than a 0.1% one.
    """
    mi = {m: i for i, m in enumerate(mgr_ids)}
    si = {s: i for i, s in enumerate(stock_ids)}
    C = np.zeros((len(mgr_ids), len(stock_ids)))
    last = max(quarters)
    h = hold[hold.quarter_end.isin(quarters)]
    h = h[h.manager_id.isin(mi) & h.stock_id.isin(si)]
    if len(h):
        tot = h.groupby(["quarter_end", "manager_id"]).value_usd.transform("sum")
        share = h.value_usd.to_numpy() / np.maximum(tot.to_numpy(), 1.0)
        w = (1.0 - size_weight) + size_weight * np.minimum(share / 0.02, 3.0)
        age = np.array([QUARTERS.index(last) - QUARTERS.index(q) for q in h.quarter_end])
        w = w * 0.5 ** (age / max(half_life, 1e-9))
        np.add.at(C, (h.manager_id.map(mi).to_numpy(), h.stock_id.map(si).to_numpy()), w)
    return C


# --------------------------------------------------------------------------- #
# latent factors
# --------------------------------------------------------------------------- #
def idf_scale(C, strength=1.0):
    n = (C > 0).sum(0).astype(float)
    idf = np.log1p(C.shape[0] / np.maximum(n, 1.0)) ** strength
    return C * idf


def fit_svd(C, k=K):
    """Truncated SVD of the weighted matrix; deterministic, sign-fixed."""
    U, S, Vt = np.linalg.svd(C, full_matrices=False)
    U, S, Vt = U[:, :k], S[:k], Vt[:k]
    for j in range(Vt.shape[0]):                       # deterministic sign
        if Vt[j][np.argmax(np.abs(Vt[j]))] < 0:
            Vt[j], U[:, j] = -Vt[j], -U[:, j]
    root = np.sqrt(S)
    return U * root, (Vt.T * root)


def fit_als_multi(C, k=K, reg=0.08, alpha=14.0, iters=25, seed=0, n_seeds=1):
    """Average several ALS solutions after rotating them onto the first.

    ALS is only identified up to an orthogonal rotation of the factor space, so
    separate runs are not comparable term by term; a Procrustes rotation puts
    them in the same frame, and averaging there removes most of the run-to-run
    noise without changing the geometry.
    """
    X0, Y0 = fit_als(C, k, reg, alpha, iters, seed)
    if n_seeds <= 1:
        return X0, Y0
    A0 = np.vstack([X0, Y0])
    Xs, Ys = [X0], [Y0]
    for s in range(1, n_seeds):
        X, Y = fit_als(C, k, reg, alpha, iters, seed + s)
        U, _, Vt = np.linalg.svd(np.vstack([X, Y]).T @ A0)
        R = U @ Vt
        Xs.append(X @ R)
        Ys.append(Y @ R)
    return np.mean(Xs, 0), np.mean(Ys, 0)


def fit_als(C, k=K, reg=0.08, alpha=14.0, iters=25, seed=0):
    """Weighted implicit-feedback factorisation (Hu, Koren & Volinsky 2008).

    minimise  sum_{i,s} (1 + alpha*c_is) (p_is - x_i . y_s)^2 + reg(||X||^2+||Y||^2)
    with p_is = 1{c_is > 0}.  The matrix is small, so this is dense ALS.
    """
    rng = np.random.default_rng(seed)
    n, m = C.shape
    P = (C > 0).astype(float)
    W = 1.0 + alpha * C
    X = rng.normal(0, 0.01, (n, k))
    Y = rng.normal(0, 0.01, (m, k))
    I = np.eye(k)
    for _ in range(iters):
        G = Y.T @ Y
        for i in range(n):
            w = W[i] - 1.0
            A = G + (Y.T * w) @ Y + reg * I
            b = (Y.T * W[i]) @ P[i]
            X[i] = np.linalg.solve(A, b)
        G = X.T @ X
        for s in range(m):
            w = W[:, s] - 1.0
            A = G + (X.T * w) @ X + reg * I
            b = (X.T * W[:, s]) @ P[:, s]
            Y[s] = np.linalg.solve(A, b)
    return X, Y


# --------------------------------------------------------------------------- #
# geometry helpers
# --------------------------------------------------------------------------- #
def unit(V, eps=1e-12):
    n = np.linalg.norm(V, axis=-1, keepdims=True)
    return V / np.maximum(n, eps)


def set_alignment(V, axis, target):
    """Rewrite each row so that its cosine with `axis` equals `target`.

    cos(i, s) splits into a part along the common axis -- which behaves like an
    intercept and so carries "how active is this investor" / "how widely held is
    this stock" -- and a part orthogonal to it, which carries taste.  This lets
    the two be mixed explicitly instead of being whatever the factorisation left.
    """
    a = unit(np.asarray(axis, float).reshape(1, -1))[0]
    U = unit(V)
    along = U @ a
    rest = U - np.outer(along, a)
    rn = np.linalg.norm(rest, axis=1, keepdims=True)
    rhat = rest / np.maximum(rn, 1e-12)
    t = np.clip(np.asarray(target, float), -0.985, 0.985).reshape(-1, 1)
    return t * a + np.sqrt(np.maximum(1 - t ** 2, 0.0)) * rhat


def zscore(x):
    x = np.asarray(x, float)
    sd = x.std()
    return (x - x.mean()) / (sd if sd > 1e-12 else 1.0)


# --------------------------------------------------------------------------- #
# evaluation primitives
# --------------------------------------------------------------------------- #
def auc(scores, labels):
    scores, labels = np.asarray(scores, float), np.asarray(labels, int)
    pos, neg = labels.sum(), (1 - labels).sum()
    if pos == 0 or neg == 0:
        return None
    r = pd.Series(scores).rank(method="average").to_numpy()
    return (r[labels == 1].sum() - pos * (pos + 1) / 2) / (pos * neg)


# --------------------------------------------------------------------------- #
# content side: similarity between companies from EDGAR information
# --------------------------------------------------------------------------- #
def sic_affinity(sic_a, sic_b):
    """1.0 same 4-digit code, 0.75 same 3-digit, 0.5 same 2-digit, else 0."""
    a = [str(s or "").zfill(4) for s in sic_a]
    b = [str(s or "").zfill(4) for s in sic_b]
    A = np.array(a)[:, None]
    B = np.array(b)[None, :]
    ok = (A != "0000") & (B != "0000")
    d4 = (A == B)
    d3 = np.array([[x[:3] == y[:3] for y in b] for x in a])
    d2 = np.array([[x[:2] == y[:2] for y in b] for x in a])
    out = np.where(d4, 1.0, np.where(d3, 0.75, np.where(d2, 0.5, 0.0)))
    return out * ok


def content_similarity(meta_q, meta_r, emb_q, emb_r, w_text=1.0, w_sic=0.6, w_cat=0.15,
                       center=True):
    """Similarity of every query company to every reference company.

    Filings share a great deal of boilerplate, so raw encoder cosines sit in a
    narrow band near 0.8.  Subtracting the mean of the reference companies --
    all of which are public information at the decision date -- removes that
    common direction and leaves the part that distinguishes one business from
    another."""
    if center:
        mu = emb_r.mean(0, keepdims=True)
        emb_q, emb_r = emb_q - mu, emb_r - mu
    S = w_text * (unit(emb_q) @ unit(emb_r).T)
    if w_sic:
        S = S + w_sic * sic_affinity(meta_q["sic"], meta_r["sic"])
    if w_cat:
        egc_q = np.array([("Emerging growth" in c) or ("Non-accelerated" in c)
                          for c in meta_q["filer_category"]], float)
        egc_r = np.array([("Emerging growth" in c) or ("Non-accelerated" in c)
                          for c in meta_r["filer_category"]], float)
        S = S + w_cat * (egc_q[:, None] == egc_r[None, :]).astype(float)
    return S


def _kernel(S, Yhat, topk, tau):
    out = np.zeros((S.shape[0], Yhat.shape[1]))
    k = min(topk, S.shape[1])
    for i in range(S.shape[0]):
        s = S[i]
        idx = np.argpartition(-s, k - 1)[:k] if k < s.size else np.arange(s.size)
        w = np.exp((s[idx] - s[idx].max()) / max(tau, 1e-6))
        w /= w.sum()
        out[i] = w @ Yhat[idx]
    return out


def ridge_map(emb_q, emb_r, Yhat, lam=1.0):
    """Kernel ridge from company text onto the factor space.

    The neighbour blends below use non-negative weights, so two companies whose
    eight nearest neighbours coincide -- which happens constantly among
    clinical-stage biotechs -- come out with almost the same vector and tie on
    Test 2.  A ridge fit uses signed weights over all the reference companies,
    so it keeps moving as the text moves.
    """
    mu = emb_r.mean(0, keepdims=True)
    Zr, Zq = unit(emb_r - mu), unit(emb_q - mu)
    Kr = Zr @ Zr.T
    A = np.linalg.solve(Kr + lam * np.trace(Kr) / Kr.shape[0] * np.eye(Kr.shape[0]), Yhat)
    return unit((Zq @ Zr.T) @ A)


def cold_blend(S, Yhat, ipo_ref, query_ipo, topk=25, tau=0.08, rho=0.0, topk_ipo=12):
    """Give a company with no holdings a vector in the factor space.

    Two blends of the companies that do have factors are mixed:

      * the sector blend -- a sharp, similarity-weighted average over every
        company with factors, which says "this company looks like those";
      * the new-listing blend -- the same over recent listings only, which says
        "and it is a new issue, so the investors who buy new issues matter".

    A low `tau` keeps each blend close to a few genuine neighbours.  A flat
    blend would collapse every cold company onto the same point, which costs
    nothing on Test 1 but scores exactly 0.5 on Test 2.
    """
    base = _kernel(S, Yhat, topk, tau)
    out = base.copy()
    jj = np.where(np.asarray(ipo_ref, bool))[0]
    q = np.asarray(query_ipo, bool)
    if rho > 0 and jj.size >= 3 and q.any():
        sub = _kernel(S[:, jj], Yhat[jj], min(topk_ipo, jj.size), tau)
        out[q] = (1 - rho) * base[q] + rho * sub[q]
    return unit(out)


# --------------------------------------------------------------------------- #
# putting it together
# --------------------------------------------------------------------------- #
DEFAULTS = dict(
    fitter="als", k=K, reg=0.08, alpha=14.0, iters=25, seed=0, n_seeds=1,
    half_life=1.3, size_weight=0.5, idf=1.0,
    w_text=1.0, w_sic=0.6, w_cat=0.15, center=True, topk=25, tau=0.08,
    topk_ipo=12, rho=0.0, w_ridge=0.0, ridge_lam=1.0,
    shrink=3.0,            # holders needed before a stock trusts its own factors
    mgr_c0=0.0, mgr_c1=0.0,    # investor "breadth" tilt along the common axis
    stk_c0=0.0, stk_c1=0.0,    # stock popularity tilt along the common axis
)


def build_vectors(hold, quarters, mgr_ids, stock_ids, meta, emb, is_ipo, p,
                  query_ipo=None, emb_ref=None):
    """Return (managers x k, stocks x k) using only `hold` restricted to `quarters`.

    `meta`, `emb`, `is_ipo` are aligned to `stock_ids`.
    """
    p = {**DEFAULTS, **p}
    h = hold[hold.quarter_end.isin(quarters)]
    hs = set(h.stock_id)
    warm_mask = np.array([s in hs for s in stock_ids])
    warm = [s for s, w in zip(stock_ids, warm_mask) if w]

    C = confidence_matrix(h, mgr_ids, warm, quarters, p["half_life"], p["size_weight"])
    A = idf_scale(C, p["idf"])
    if p["fitter"] == "svd":
        X, Yw = fit_svd(A, p["k"])
    else:
        scale = A[A > 0].mean() if (A > 0).any() else 1.0
        X, Yw = fit_als_multi(A / scale, p["k"], p["reg"], p["alpha"],
                              p["iters"], p["seed"], p["n_seeds"])

    Xh, Ywh = unit(X), unit(Yw)
    n_holders = (C > 0).sum(0).astype(float)

    meta_w = {kk: [v for v, w in zip(vv, warm_mask) if w] for kk, vv in meta.items()}
    emb_w = (emb if emb_ref is None else emb_ref)[warm_mask]
    ipo_w = np.asarray(is_ipo, float)[warm_mask]

    S = content_similarity(meta, meta_w, emb, emb_w,
                           p["w_text"], p["w_sic"], p["w_cat"], p["center"])
    # a warm stock must not be its own neighbour-of-record
    widx = {s: j for j, s in enumerate(warm)}
    for i, s in enumerate(stock_ids):
        if s in widx:
            S[i, widx[s]] = -9.0
    qipo = np.asarray(is_ipo if query_ipo is None else query_ipo, bool)
    Ycon = cold_blend(S, Ywh, ipo_w, qipo, p["topk"], p["tau"], p["rho"], p["topk_ipo"])
    if p["w_ridge"] > 0:
        R = ridge_map(emb, (emb if emb_ref is None else emb_ref)[warm_mask], Ywh, p["ridge_lam"])
        Ycon = unit((1 - p["w_ridge"]) * Ycon + p["w_ridge"] * R)

    Y = np.zeros((len(stock_ids), p["k"]))
    for i, s in enumerate(stock_ids):
        if s in widx:
            n = n_holders[widx[s]]
            w = n / (n + p["shrink"])
            Y[i] = w * Ywh[widx[s]] + (1 - w) * Ycon[i]
        else:
            Y[i] = Ycon[i]
    Y = unit(Y)

    axis = unit(Y.mean(0, keepdims=True))[0]
    if p["mgr_c0"] or p["mgr_c1"]:
        breadth = zscore(np.log1p((C > 0).sum(1)))
        cur = unit(Xh) @ axis
        Xh = set_alignment(Xh, axis, cur + p["mgr_c0"] + p["mgr_c1"] * breadth)
    if p["stk_c0"] or p["stk_c1"]:
        pop = np.zeros(len(stock_ids))
        for i, s in enumerate(stock_ids):
            if s in widx:
                pop[i] = n_holders[widx[s]]
        zp = zscore(np.log1p(pop))
        cur = Y @ axis
        Y = set_alignment(Y, axis, cur + p["stk_c0"] + p["stk_c1"] * zp)
    return unit(Xh), unit(Y)
