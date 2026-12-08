from eval2 import *
import pandas as pd
rows=[]
for alpha,n_pca,w_sic in itertools.product([1,10],[8,16,32],[0.0,0.5,1.0]):
    p=dict(drop1=False,alpha=alpha,n_pca=n_pca,w_sic=w_sic,gamma=0.0,beta=0.0,lam=5.0)
    tu=t12(p,"tune"); rows.append(dict(alpha=alpha,n_pca=n_pca,w_sic=w_sic,tune_t1=tu[0],tune_t2=tu[1]))
d=pd.DataFrame(rows); d["s"]=(d.tune_t1+d.tune_t2)/2
print(d.sort_values("s",ascending=False).round(3).head(6).to_string())
best=d.sort_values("s",ascending=False).iloc[0]
base=dict(drop1=False,alpha=int(best.alpha),n_pca=int(best.n_pca),w_sic=float(best.w_sic),lam=5.0)
print("chosen content settings (tune split only):",base)
for g in [0.0,0.5,1.0,2.0,4.0]:
  for b in [0.0,0.5]:
    p={**base,"gamma":g,"beta":b}; tu=t12(p,"tune"); te=t12(p,"test"); al=t12(p,"all")
    print(f"gamma={g} beta={b} | tune {tu[0]:.3f}/{tu[1]:.3f} | HELD-OUT {te[0]:.3f}/{te[1]:.3f} | all {al[0]:.3f}/{al[1]:.3f} | T3 {t3(p):.3f}")
# held-out listings that have appetite information (listed after mid-Nov, when Sep reports were public)
late=[cs for cs in cases if cs['split']=='test']
print("held-out listing dates:",[cs['d'] for cs in late])
# no-content baseline: listings get mean profile (shared vector) -> T2 = 0.5
