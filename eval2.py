"""eval2.py: proper back-tests (point-in-time features: see fetch_external.py). Every fit uses only reports filed by the simulated decision date.
Test 1/2 analogue: each 2025H2 listing with >=3 holders, refit at its listing date.
  Tuning split = listings dated Jul-Sep 2025; held-out split = listings dated Oct-Dec 2025.
Test 3 analogue: decision date 2025-11-30 (Sep 2025 reports public); candidates = stocks trading at
  30 Sep 2025 (established + listings up to then) not held at Sep; outcome = held at Dec 2025."""
import itertools, sys, json
import numpy as np, pandas as pd
from scipy.stats import rankdata
from model import load, presence, unit, ridge_map

h, c, m, f = load()
ext = pd.read_parquet("external.parquet").set_index("stock_id").loc[c.stock_id]
# Back-tests use the point-in-time feature set: every filing was public before 2025-07-01
# (established stocks) or before the company's own listing date (listings).
E = ext[[f"b{j}" for j in range(768)]].to_numpy(float)
sic = ext.bt_sic.fillna("").astype(str).str.strip()
QW = {"2025-12-31": 1.0, "2025-09-30": 0.5, "2025-06-30": 0.25, "2025-03-31": 0.125}
est = (c.status == "established").values
lst = c.listing_date.fillna("").values
midx = {x: k for k, x in enumerate(m.manager_id)}


def auc(s, y):
    p = y.sum(); n = len(y) - p
    if p == 0 or n == 0:
        return np.nan
    r = rankdata(s)
    return (r[y == 1].sum() - p * (p + 1) / 2) / (p * n)


def content(fit, n_pca, w_sic):
    mu = E[fit].mean(0)
    _, _, Vt = np.linalg.svd(E[fit] - mu, full_matrices=False)
    feats = [unit((E - mu) @ Vt[:n_pca].T)]
    if w_sic > 0:
        for d in (2, 3):
            code = sic.str[:d].where(sic.str.len() >= d, "na")
            levels = sorted(set(code[fit]))
            D = np.stack([(code == l).to_numpy(float) for l in levels], 1)
            feats.append(w_sic * D / np.sqrt(2))
    return np.hstack(feats)


class State:
    """Everything fitted from reports filed by `cut`, with listings before `listed_before` treated as known."""
    def __init__(self, cut, listed_before):
        self.X = presence(h, c, m, QW, cut)
        self.n = (self.X > 0).sum(0).astype(float)
        self.prior = np.array([(l != "" and l < listed_before) for l in lst])
        self.fit = est | self.prior
        U, s, Vt = np.linalg.svd(self.X, full_matrices=False)
        self.A = U[:, :17] * np.sqrt(s[:17]); self.B = Vt[:17].T * np.sqrt(s[:17])
        self.Z = {}

    def vectors(self, p):
        A, B = (self.A[:, 1:], self.B[:, 1:]) if p["drop1"] else (self.A[:, :15], self.B[:, :15])
        key = (p["n_pca"], p["w_sic"])
        if key not in self.Z:
            self.Z[key] = content(self.fit, *key)
        Z = self.Z[key]
        Bu = unit(B)
        train = self.fit & (self.n > 0)
        Bh = unit(ridge_map(Z, Bu, train, p["alpha"], sample_w=np.sqrt(self.n + 1)))
        w = (self.n / (self.n + p["lam"]))[:, None] if p["lam"] > 0 else (self.n > 0)[:, None].astype(float)
        Bf = unit(w * Bu + (1 - w) * Bh)
        Au = unit(A)
        if p["beta"] > 0:   # investor content profile: mean of held stocks' final factors
            P = unit((self.X > 0).astype(float) @ Bf)
            Au = unit(Au + p["beta"] * P)
        n_ipo = (self.X[:, self.prior] > 0).sum(1) if self.prior.any() else np.zeros(len(m))
        rate = (n_ipo + 0.5) / ((self.X > 0).sum(1) + 5.0); rate = rate / rate.max()
        inv = unit(np.hstack([Au, p["gamma"] * rate[:, None]]))
        stk = unit(np.hstack([Bf, p["gamma"] * (~est)[:, None].astype(float)]))
        return inv, stk


# ---------- Test 1/2 cases ----------
cases = []
for k in np.where(c.status == "ipo_2025H2")[0]:
    q = "2025-09-30" if lst[k] <= "2025-09-30" else "2025-12-31"
    filers = f[f.quarter_end == q].manager_id.map(midx).values
    held = set(h[(h.quarter_end == q) & (h.stock_id == c.stock_id[k])].manager_id.map(midx))
    y = np.array([i in held for i in filers], int)
    if y.sum() >= 3:
        cases.append(dict(k=k, d=lst[k], filers=filers, y=y, split="tune" if lst[k] <= "2025-09-30" else "test"))
states = {d: State(d, d) for d in sorted({cs["d"] for cs in cases})}


def t12(p, split):
    sc = {}
    for cs in cases:
        if split != "all" and cs["split"] != split:
            continue
        inv, stk = states[cs["d"]].vectors(p)
        sc[cs["k"]] = (inv @ stk[cs["k"]], cs["filers"], cs["y"])
    t1 = np.nanmean([auc(s[fl], y) for s, fl, y in sc.values()])
    t2 = []
    for a, b in itertools.combinations(sc, 2):
        sa, fa, ya = sc[a]; sb, fb, yb = sc[b]
        HA, HB = set(fa[ya == 1]), set(fb[yb == 1])
        I, J = list(HA - HB), list(HB - HA)
        if not I or not J:
            continue
        d_ = np.array([[sa[i] + sb[j] - sa[j] - sb[i] for j in J] for i in I])
        t2.append(np.mean(np.where(d_ > 1e-12, 1.0, np.where(np.abs(d_) <= 1e-12, 0.5, 0.0))))
    return t1, (np.mean(t2) if t2 else np.nan), len(sc), len(t2)


# ---------- Test 3 analogue ----------
S3 = State("2025-11-30", "2025-10-01")
Sep = presence(h, c, m, {"2025-09-30": 1}, "2025-11-30") > 0
Dec = presence(h, c, m, {"2025-12-31": 1}, "2026-03-02") > 0
trade = est | S3.prior
new = Dec & ~Sep
ok = np.where(trade)[0][new[:, trade].sum(0) >= 3]
grp = pd.qcut(pd.Series(Sep.sum(0)[ok]).rank(method="first"), 4, labels=False).values
sep_filers = set(f[f.quarter_end == "2025-09-30"].manager_id.map(midx))
dec_filers = set(f[f.quarter_end == "2025-12-31"].manager_id.map(midx))


def t3(p):
    inv, stk = S3.vectors(p)
    res = []
    for i in range(len(m)):
        if i not in sep_filers or i not in dec_filers:
            continue
        g = []
        for q in range(4):
            js = [j for j, gg in zip(ok, grp) if gg == q and not Sep[i, j]]
            if len(js) >= 3:
                a = auc(stk[js] @ inv[i], new[i, js].astype(int))
                if not np.isnan(a):
                    g.append(a)
        if g:
            res.append(np.mean(g))
    return np.mean(res)


if __name__ == "__main__":
    print("Test1/2 cases:", {s: sum(cs['split'] == s for cs in cases) for s in ("tune", "test")})
    print("Test3: candidate stocks", len(ok), "of which listings", int((~est[ok]).sum()))
    rows = []
    grid = dict(drop1=[False, True], alpha=[1, 10], n_pca=[8, 16, 32], w_sic=[0.0, 0.5, 1.0],
                gamma=[0.0, 0.5, 1.0, 2.0], beta=[0.0, 0.5], lam=[2.0])
    for vals in itertools.product(*grid.values()):
        p = dict(zip(grid, vals))
        a1, a2, n1, n2 = t12(p, "tune")
        rows.append({**p, "tune_t1": a1, "tune_t2": a2})
    df = pd.DataFrame(rows)
    df["tune_score"] = (df.tune_t1 + df.tune_t2) / 2
    df.to_csv("grid_t12.csv", index=False)
    print(df.sort_values("tune_score", ascending=False).head(10).round(3).to_string())
