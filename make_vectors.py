"""make_vectors.py: reproduces stocks.csv and managers.csv offline from data/ and external.parquet.
Deterministic: SVD, PCA and ridge only, so no random seeds are needed."""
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


# ---------------- final tables ----------------
CUT = "2026-03-02"
QW = {"2025-12-31": 1.0, "2025-09-30": 0.5, "2025-06-30": 0.25, "2025-03-31": 0.125}
DROP1, ALPHA, N_PCA, W_SIC, GAMMA, LAM = True, 1, 16, 1.0, 1.0, 2.0

if __name__ == "__main__":
    h, c, m, f = load()
    ext = pd.read_parquet("external.parquet")
    X = presence(h, c, m, QW, CUT)                         # only reports public by 2 March 2026
    n_hold = (X > 0).sum(0).astype(float)
    A, B = cf(X, K_CF + 1)
    A, B = (A[:, 1:], B[:, 1:]) if DROP1 else (A[:, :K_CF], B[:, :K_CF])
    is26 = (c.status == "ipo_2026").values
    is25 = (c.status == "ipo_2025H2").values
    est = (c.status == "established").values
    Z = content(ext, c, np.ones(len(c), bool), N_PCA, W_SIC)
    Bf = stock_factors(A, B, Z, n_hold, (~is26) & (n_hold > 0), ALPHA, LAM)
    rate = appetite(X, is25)
    inv, stk = assemble(A, Bf, rate, ~est, GAMMA)
    cols = [f"d{j}" for j in range(1, 17)]
    pd.concat([c.stock_id, pd.DataFrame(np.round(stk, 8), columns=cols)], axis=1).to_csv("stocks.csv", index=False)
    pd.concat([m.manager_id, pd.DataFrame(np.round(inv, 8), columns=cols)], axis=1).to_csv("managers.csv", index=False)
    print("wrote stocks.csv and managers.csv")
