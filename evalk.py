import eval2
from eval2 import *
final=dict(drop1=False,alpha=1,n_pca=16,w_sic=0.5,gamma=1.0,beta=0.5,lam=0.0)
orig=State.vectors
for K in [8,12,15,16,20]:
    def vec(self,p,K=K):
        A,B=self.A_full[:,:K],self.B_full[:,:K]
        self.A=np.hstack([A,np.zeros((A.shape[0],17-K))]) if K<17 else A
        return None
    # rebuild states with rank K
    def mk(cut,lb):
        s=State(cut,lb); U,sv,Vt=np.linalg.svd(s.X,full_matrices=False)
        s.A=U[:,:K+1]*np.sqrt(sv[:K+1]); s.B=Vt[:K+1].T*np.sqrt(sv[:K+1]); return s
    eval2.states={d:mk(d,d) for d in eval2.states}
    eval2.S3=mk("2025-11-30","2025-10-01")
    # drop1=False uses [:, :15]; patch to use K columns
    def vectors(self,p,K=K):
        A,B=self.A[:,:K],self.B[:,:K]
        key=(p["n_pca"],p["w_sic"])
        if key not in self.Z: self.Z[key]=content(self.fit,*key)
        Z=self.Z[key]; Bu=unit(B); train=self.fit&(self.n>0)
        Bh=unit(ridge_map(Z,Bu,train,p["alpha"],sample_w=np.sqrt(self.n+1)))
        w=((self.n/(self.n+p["lam"])) if p["lam"]>0 else (self.n>0).astype(float))[:,None]; Bf=unit(w*Bu+(1-w)*Bh)
        Au=unit(unit(A)+p["beta"]*unit((self.X>0).astype(float)@Bf))
        n_ipo=(self.X[:,self.prior]>0).sum(1) if self.prior.any() else np.zeros(len(m))
        rate=(n_ipo+0.5)/((self.X>0).sum(1)+5.0); rate=rate/rate.max()
        return unit(np.hstack([Au,p["gamma"]*rate[:,None]])), unit(np.hstack([Bf,p["gamma"]*(~est)[:,None].astype(float)]))
    State.vectors=vectors
    tu=eval2.t12(final,"tune"); te=eval2.t12(final,"test")
    print(f"K={K}: tune {tu[0]:.3f}/{tu[1]:.3f} held-out {te[0]:.3f}/{te[1]:.3f} T3 {eval2.t3(final):.3f}",flush=True)
