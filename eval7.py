from eval2 import *
final=dict(drop1=False,alpha=1,n_pca=16,w_sic=0.5,gamma=1.0,beta=0.5,lam=0.0)
for g in [0.0,0.5,1.0,2.0]:
    te=t12({**final,"gamma":g},"test"); print(f"appetite weight {g}: held-out T1={te[0]:.3f} T2={te[1]:.3f}")
d1={**final,"drop1":True}; print("first factor dropped: T3=%.3f"%t3(d1), "| kept: T3=%.3f"%t3(final))
