from eval2 import *
final=dict(drop1=False,alpha=1,n_pca=16,w_sic=0.5,gamma=1.0,beta=0.5,lam=0.0)
nocontent={**final,"alpha":1e12}   # ridge collapses to the weighted mean: every listing shares one vector
nocontent_noapp={**nocontent,"gamma":0.0}
prev=dict(drop1=True,alpha=1,n_pca=16,w_sic=1.0,gamma=1.0,beta=0.0,lam=2.0)
out={}
for name,p in [("final",final),("previous submission",prev),("no content (shared listing vector)",nocontent),("no content, no appetite",nocontent_noapp)]:
    tu=t12(p,"tune"); te=t12(p,"test"); al=t12(p,"all")
    out[name]=dict(tune_t1=tu[0],tune_t2=tu[1],held_t1=te[0],held_t2=te[1],all_t1=al[0],all_t2=al[1],t3=t3(p))
    print(name, {k:round(v,3) for k,v in out[name].items()})
print("pairs: tune",t12(final,'tune')[3],"held-out",t12(final,'test')[3],"all",t12(final,'all')[3])
json.dump(out,open("final_eval.json","w"),indent=1)
