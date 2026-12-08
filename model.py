"""Shared model code used by make_vectors.py (final tables) and backtest.py (experiments)."""
import numpy as np
import pandas as pd

K_CF = 15


def unit(Z):
    n = np.linalg.norm(Z, axis=1, keepdims=True)
    return Z / np.where(n == 0, 1, n)


def load():
    h = pd.read_csv("data/holdings.csv")
    c = pd.read_csv("data/companies.csv", dtype={"listing_date": str})
    m = pd.read_csv("data/manager_info.csv")
    f = pd.read_csv("data/filings.csv")
    return h, c, m, f


def presence(h, c, m, qw, cut):
    """Recency-weighted presence matrix (investors x stocks) from reports filed by `cut`."""
    si = {s: k for k, s in enumerate(c.stock_id)}
    mi = {x: k for k, x in enumerate(m.manager_id)}
    X = np.zeros((len(m), len(c)))
    for q, w in qw.items():
        hq = h[(h.quarter_end == q) & (h.filing_date <= cut) & (h.value_usd > 0)]
        r, cc = hq.manager_id.map(mi).values, hq.stock_id.map(si).values
        X[r, cc] = np.maximum(X[r, cc], w)
    return X


def cf(X, k=K_CF):
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    return U[:, :k] * np.sqrt(s[:k]), Vt[:k].T * np.sqrt(s[:k])


def content(ext, c, fit_mask, n_pca=24, w_sic=1.0):
    """Content features: PCA of text embeddings (fitted on fit_mask stocks only) + SIC one-hots."""
    ext = ext.set_index("stock_id").loc[c.stock_id]
    E = ext[[f"e{j}" for j in range(768)]].to_numpy(dtype=float)
    mu = E[fit_mask].mean(0)
    _, _, Vt = np.linalg.svd(E[fit_mask] - mu, full_matrices=False)
    T = unit((E - mu) @ Vt[:n_pca].T)
    sic = ext.sic.fillna("").astype(str).str.strip()
    feats = [T]
    if w_sic > 0:
        for digits in (2, 3):
            code = sic.str[:digits].where(sic.str.len() >= digits, "na")
            levels = sorted(set(code[fit_mask]))
            D = np.stack([(code == l).to_numpy(float) for l in levels], 1)
            feats.append(w_sic * D / np.sqrt(2))
    return np.hstack(feats)


def ridge_map(Z, B, train_mask, alpha, sample_w=None):
    Zt, Bt = Z[train_mask], B[train_mask]
    w = np.ones(len(Zt)) if sample_w is None else sample_w[train_mask]
    zm = (Zt * w[:, None]).sum(0) / w.sum()
    bm = (Bt * w[:, None]).sum(0) / w.sum()
    Zc, Bc = (Zt - zm) * np.sqrt(w)[:, None], (Bt - bm) * np.sqrt(w)[:, None]
    W = np.linalg.solve(Zc.T @ Zc + alpha * np.eye(Z.shape[1]), Zc.T @ Bc)
    return (Z - zm) @ W + bm


def stock_factors(A, B, Z, n_hold, train_mask, alpha, lam):
    """Blend own CF factors with content prediction; weight on own factors = n/(n+lam)."""
    Bu = unit(B)
    Bh = unit(ridge_map(Z, Bu, train_mask, alpha, sample_w=np.sqrt(n_hold + 1)))
    w = (n_hold / (n_hold + lam))[:, None] if lam > 0 else (n_hold > 0)[:, None].astype(float)
    return unit(w * Bu + (1 - w) * Bh)


def appetite(X, listing_mask):
    n_ipo = (X[:, listing_mask] > 0).sum(1)
    n_all = (X > 0).sum(1)
    r = (n_ipo + 0.5) / (n_all + 5.0)
    return r / r.max()


def assemble(A, Bf, rate, is_listing, gamma):
    inv = np.hstack([unit(A), gamma * rate[:, None]])
    stk = np.hstack([Bf, gamma * is_listing[:, None].astype(float)])
    return inv, stk
