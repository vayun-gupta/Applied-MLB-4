"""backtest.py: historical tests on the 2025 data (Test 1/2 and Test 3 analogues).
Every fit uses only reports filed by the simulated decision date."""
import itertools
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from model import *

h, c, m, f = load()
ext = pd.read_parquet(sys.argv[1] if len(sys.argv) > 1 else "external.parquet")
QW = {"2025-12-31": 1.0, "2025-09-30": 0.5, "2025-06-30": 0.25, "2025-03-31": 0.125}
est = (c.status == "established").values
lst = c.listing_date.fillna("").values
sidx = {s: k for k, s in enumerate(c.stock_id)}
midx = {x: k for k, x in enumerate(m.manager_id)}


def auc(s, y):
    p = y.sum(); n = len(y) - p
    if p == 0 or n == 0:
        return np.nan
    r = rankdata(s)
    return (r[y == 1].sum() - p * (p + 1) / 2) / (p * n)


# ---- Test 1 / Test 2 analogue on the 2025H2 listings ----
qe = ["2025-09-30", "2025-12-31"]
cases = []
for k in np.where(c.status == "ipo_2025H2")[0]:
    q = next(x for x in qe if x >= lst[k])
    filers = f[f.quarter_end == q].manager_id.map(midx).values
    held = set(h[(h.quarter_end == q) & (h.stock_id == c.stock_id[k])].manager_id.map(midx))
    y = np.array([i in held for i in filers], int)
    if y.sum() >= 3:
        cases.append((k, lst[k], filers, y))
print(f"Test 1 analogue: {len(cases)} listings with >=3 holders")


def run_listings(alpha, n_pca, w_sic, gamma, drop1):
    cache = {}
    scores = {}
    for k, d, filers, y in cases:
        if d not in cache:
            X = presence(h, c, m, QW, d)                     # only reports filed before listing
            n_hold = (X > 0).sum(0).astype(float)
            prior = np.array([(l != "" and l < d) for l in lst])  # listings before this date
            fit = est | prior
            A, B = cf(X, K_CF + 1)
            A, B = (A[:, 1:], B[:, 1:]) if drop1 else (A[:, :K_CF], B[:, :K_CF])
            Z = content(ext, c, fit, n_pca, w_sic)
            Bf = stock_factors(A, B, Z, n_hold, fit & (n_hold > 0), alpha, 0)
            rate = appetite(X, prior) if prior.any() else np.ones(len(m))
            inv, stk = assemble(A, Bf, rate, ~est, gamma)
            cache[d] = (unit(inv), unit(stk))
        inv, stk = cache[d]
        scores[k] = (inv @ stk[k], filers, y)
    t1 = np.nanmean([auc(s[fl], y) for s, fl, y in scores.values()])
    # Test 2: pairs of listings, i held A not B, j held B not A
    t2 = []
    keys = list(scores)
    for a, b in itertools.combinations(keys, 2):
        sa, fa, ya = scores[a]; sb, fb, yb = scores[b]
        HA = set(fa[ya == 1]); HB = set(fb[yb == 1])
        I, J = list(HA - HB), list(HB - HA)
        if not I or not J:
            continue
        res = []
        for i in I:
            for j in J:
                d_ = sa[i] + sb[j] - sa[j] - sb[i]
                res.append(1.0 if d_ > 1e-12 else 0.5 if abs(d_) <= 1e-12 else 0.0)
        t2.append(np.mean(res))
    return t1, np.mean(t2) if t2 else np.nan



def run_test3(drop1, gamma):
    cut = "2025-08-31"
    X = presence(h, c, m, QW, cut)
    A, B = cf(X, K_CF + 1)
    A, B = (A[:, 1:], B[:, 1:]) if drop1 else (A[:, :K_CF], B[:, :K_CF])
    prior = np.array([(l != "" and l <= "2025-06-30") for l in lst])
    rate = appetite(X, prior) if prior.any() else np.ones(len(m))
    inv, stk = assemble(A, unit(B), rate, ~est, gamma)
    inv, stk = unit(inv), unit(stk)
    Jun = presence(h, c, m, {"2025-06-30": 1}, cut) > 0
    Dec = presence(h, c, m, {"2025-12-31": 1}, "2026-03-02") > 0
    trade = est | prior
    new = Dec & ~Jun
    ok = np.where(trade)[0][new[:, trade].sum(0) >= 3]
    pop = Jun.sum(0)[ok]
    grp = pd.qcut(pd.Series(pop).rank(method="first"), 4, labels=False).values
    res = []
    for i in range(len(m)):
        if not Jun[i].any():
            continue
        g = []
        for q in range(4):
            js = [j for j, gg in zip(ok, grp) if gg == q and not Jun[i, j]]
            if len(js) >= 3:
                a = auc(stk[js] @ inv[i], new[i, js].astype(int))
                if not np.isnan(a):
                    g.append(a)
        if g:
            res.append(np.mean(g))
    return np.mean(res)


for d1 in [False, True]:
    for g in [0.0, 1.0, 4.0]:
        print(f"Test 3 analogue drop1={d1} gamma={g}: {run_test3(d1, g):.3f}", flush=True)

rows = []
for drop1, alpha, n_pca, w_sic, gamma in itertools.product([False, True], [1, 10], [16, 32], [0.0, 1.0], [0.0, 1.0, 2.0, 4.0, 8.0]):
    t1, t2 = run_listings(alpha, n_pca, w_sic, gamma, drop1)
    rows.append(dict(drop1=drop1, alpha=alpha, n_pca=n_pca, w_sic=w_sic, gamma=gamma, test1=round(t1, 3), test2=round(t2, 3)))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv("backtest_listings.csv", index=False)
