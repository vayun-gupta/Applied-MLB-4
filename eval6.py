from eval2 import *
base=dict(drop1=False,alpha=1,n_pca=16,w_sic=0.5,gamma=1.0)
rows=[]
for lam in [0.0,2.0,5.0,10.0]:
    for b in [0.0,0.25,0.5,1.0]:
        p={**base,"lam":lam,"beta":b}; rows.append(dict(lam=lam,beta=b,t3=t3(p)))
d=pd.DataFrame(rows); print(d.pivot(index='lam',columns='beta',values='t3').round(4))
best=d.sort_values('t3',ascending=False).iloc[0]; print('best by T3:',dict(best))
