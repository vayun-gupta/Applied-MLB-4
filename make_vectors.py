"""make_vectors.py: reproduces stocks.csv and managers.csv offline from data/ and external.parquet.

Deterministic (SVD, PCA and ridge only), so no random seeds are needed.
Settings were chosen by the back-tests in eval2.py (see design.md).
"""
import numpy as np
import pandas as pd

CUT = "2026-03-02"                     # only holdings public by this date
QW = {"2025-12-31": 1.0, "2025-09-30": 0.5, "2025-06-30": 0.25, "2025-03-31": 0.125}
K_CF = 15                              # collaborative dimensions; dimension 16 = listing appetite
N_PCA, W_SIC, ALPHA = 16, 0.5, 1.0     # content tower
LAM = 0.0                              # weight n/(n + LAM) on own factors (LAM = 0: any held stock keeps its own)
BETA = 0.5                             # weight of the investor content profile
GAMMA = 1.0                            # weight of the listing-appetite dimension


def fix_signs(V):
    """Deterministic sign per component (largest-magnitude entry positive), so the tables
    reproduce exactly on any machine; cosines do not depend on these signs."""
    idx = np.abs(V).argmax(0)
    return np.sign(V[idx, np.arange(V.shape[1])])


def unit(Z):
    n = np.linalg.norm(Z, axis=1, keepdims=True)
    return Z / np.where(n == 0, 1, n)


def presence(h, c, m):
    si = {s: k for k, s in enumerate(c.stock_id)}
    mi = {x: k for k, x in enumerate(m.manager_id)}
    X = np.zeros((len(m), len(c)))
    for q, w in QW.items():
        hq = h[(h.quarter_end == q) & (h.filing_date <= CUT) & (h.value_usd > 0)]
        r, cc = hq.manager_id.map(mi).values, hq.stock_id.map(si).values
        X[r, cc] = np.maximum(X[r, cc], w)
    return X


def content(ext, c, fit):
    ext = ext.set_index("stock_id").loc[c.stock_id]
    E = ext[[f"e{j}" for j in range(768)]].to_numpy(float)
    mu = E[fit].mean(0)
    _, _, Vt = np.linalg.svd(E[fit] - mu, full_matrices=False)
    P = Vt[:N_PCA].T
    P = P * fix_signs(P)
    feats = [unit((E - mu) @ P)]
    sic = ext.sic.fillna("").astype(str).str.strip()
    for d in (2, 3):
        code = sic.str[:d].where(sic.str.len() >= d, "na")
        levels = sorted(set(code[fit]))
        D = np.stack([(code == l).to_numpy(float) for l in levels], 1)
        feats.append(W_SIC * D / np.sqrt(2))
    return np.hstack(feats)


def ridge_map(Z, B, train, alpha, w):
    Zt, Bt, wt = Z[train], B[train], w[train]
    zm = (Zt * wt[:, None]).sum(0) / wt.sum()
    bm = (Bt * wt[:, None]).sum(0) / wt.sum()
    Zc, Bc = (Zt - zm) * np.sqrt(wt)[:, None], (Bt - bm) * np.sqrt(wt)[:, None]
    W = np.linalg.solve(Zc.T @ Zc + alpha * np.eye(Z.shape[1]), Zc.T @ Bc)
    return (Z - zm) @ W + bm


def main():
    h = pd.read_csv("data/holdings.csv")
    c = pd.read_csv("data/companies.csv", dtype={"listing_date": str})
    m = pd.read_csv("data/manager_info.csv")
    ext = pd.read_parquet("external.parquet")

    X = presence(h, c, m)
    n = (X > 0).sum(0).astype(float)
    est = (c.status == "established").values
    prior = (c.status == "ipo_2025H2").values           # listings known at the cutoff
    fit = est | prior                                   # 2026 listings are only predicted

    # 1. Collaborative factors (dims 1-15)
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    sg = fix_signs(Vt[:K_CF].T)
    A = U[:, :K_CF] * sg * np.sqrt(s[:K_CF])
    B = Vt[:K_CF].T * sg * np.sqrt(s[:K_CF])

    # 2. Content tower: prospectus / 10-K embedding PCs + SIC -> collaborative factors
    Z = content(ext, c, fit)
    Bu = unit(B)
    Bh = unit(ridge_map(Z, Bu, fit & (n > 0), ALPHA, np.sqrt(n + 1)))
    w = ((n / (n + LAM)) if LAM > 0 else (n > 0).astype(float))[:, None]
    Bf = unit(w * Bu + (1 - w) * Bh)

    # 3. Investor profile: own factors plus the mean factors of the stocks it holds
    Au = unit(unit(A) + BETA * unit((X > 0).astype(float) @ Bf))

    # 4. Listing appetite (dim 16)
    rate = ((X[:, prior] > 0).sum(1) + 0.5) / ((X > 0).sum(1) + 5.0)
    rate = rate / rate.max()
    inv = unit(np.hstack([Au, GAMMA * rate[:, None]]))
    stk = unit(np.hstack([Bf, GAMMA * (~est)[:, None].astype(float)]))

    cols = [f"d{j}" for j in range(1, 17)]
    pd.concat([c.stock_id, pd.DataFrame(np.round(stk, 8), columns=cols)], axis=1).to_csv("stocks.csv", index=False)
    pd.concat([m.manager_id, pd.DataFrame(np.round(inv, 8), columns=cols)], axis=1).to_csv("managers.csv", index=False)
    print("wrote stocks.csv and managers.csv")


if __name__ == "__main__":
    main()
