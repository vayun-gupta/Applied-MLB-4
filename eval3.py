from eval2 import *
base = dict(drop1=True, alpha=1, n_pca=16, w_sic=1.0, gamma=0.0, beta=0.0, lam=2.0)
print("== Held-out (Oct-Dec listings) and all-22, for the tuned content settings ==")
for g in [0.0, 0.5, 1.0, 2.0]:
    for b in [0.0, 0.5]:
        p = {**base, "gamma": g, "beta": b}
        tu = t12(p, "tune"); te = t12(p, "test"); al = t12(p, "all")
        print(f"gamma={g} beta={b} | tune T1={tu[0]:.3f} T2={tu[1]:.3f} | HELD-OUT T1={te[0]:.3f} T2={te[1]:.3f} (pairs {te[3]}) | all T1={al[0]:.3f} T2={al[1]:.3f}")
print("== Baselines on held-out ==")
for name, p in [("first factor kept", {**base, "drop1": False}), ("no SIC", {**base, "w_sic": 0.0}), ("previous submission (gamma 1)", {**base, "gamma": 1.0})]:
    te = t12(p, "test"); al = t12(p, "all"); print(f"{name}: HELD-OUT T1={te[0]:.3f} T2={te[1]:.3f} | all T1={al[0]:.3f} T2={al[1]:.3f}")
# shared-vector baseline: every listing gets the same content vector -> emulate by zeroing content
print("== Test 3 analogue (decision 2025-11-30) ==")
for d1 in [False, True]:
    for lam in [0.0, 2.0, 5.0, 10.0]:
        for g in [0.0, 1.0]:
            for b in [0.0, 0.5]:
                p = {**base, "drop1": d1, "lam": lam, "gamma": g, "beta": b}
                print(f"drop1={d1} lam={lam} gamma={g} beta={b}: T3={t3(p):.3f}", flush=True)
