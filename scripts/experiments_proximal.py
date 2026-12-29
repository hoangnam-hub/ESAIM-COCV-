"""Section S6.2 of the supplement: repeated solution of problem P (proximal steps) with exact optimal transport on a grid in dimension one.
Data: Omega=(0,3), V=0, sigma=1, p=0.9, 0.2, 0.5 on (0,1), (1,2), (2,3), m=0.7, initial density 1/2 on (0,1) and on (2,3).
Writes proximal.csv.  Needs cvxpy and clarabel."""
import numpy as np, cvxpy as cp, pandas as pd
def problem(n):
    h=3/n; x=h*(np.arange(n)+.5); return x,np.full(n,h),np.where(x<1,.9,np.where(x<2,.2,.5))
def equilibrium(w,p,m):
    f=lambda l:np.exp(l*p)/np.sum(w*np.exp(l*p)); lo,hi=0.,100.
    for _ in range(200):
        mid=(lo+hi)/2
        if np.sum(w*p*f(mid))<m: lo=mid
        else: hi=mid
    return hi,f(hi)
def step(x,w,p,m,old,tau):
    n=len(x); C=(x[:,None]-x[None,:])**2/(2*tau); g=cp.Variable((n,n),nonneg=True); r=cp.sum(g,axis=1); con=[cp.sum(g,axis=0)==old*w,p@r>=m]
    P=cp.Problem(cp.Minimize(-cp.sum(cp.entr(r))-np.log(w)@r+cp.sum(cp.multiply(C,g))),con); P.solve(solver=cp.CLARABEL)
    q=np.maximum(np.asarray(r.value).ravel(),1e-300); return q/q.sum()/w,float(con[1].dual_value),P.status
def run(n,tau,K,m=.7):
    x,w,p=problem(n); r=np.where((x>1)&(x<2),0.,1.); r/=np.sum(w*r); li,ri=equilibrium(w,p,m); F=lambda q:np.sum(w*q*np.log(np.maximum(q,1e-300)))
    rows=[dict(n=n,tau=tau,k=0,t=0.,gap=F(r)-F(ri),lam=np.nan,entropy_to_equilibrium=np.sum(w*r*np.log(np.maximum(r,1e-300)/ri)),bound=np.nan,mass_middle=0.,status="",lam_inf=li)]
    for k in range(1,K+1):
        r,lam,st=step(x,w,p,m,r,tau); q=np.exp(lam*p); q/=np.sum(w*q)
        rows.append(dict(n=n,tau=tau,k=k,t=k*tau,gap=F(r)-F(ri),lam=lam,entropy_to_equilibrium=np.sum(w*r*np.log(r/ri)),bound=np.sum(w*r*np.log(r/q)),mass_middle=np.sum((w*r)[(x>1)&(x<2)]),status=st,lam_inf=li))
    return rows
if __name__=="__main__":
    out=[]
    for n in (30,60,120): out+=run(n,1.,8)
    out+=run(120,.5,6)
    for tau,K in ((.2,5),(.1,10),(.05,20)): out+=run(120,tau,K)
    pd.DataFrame(out).to_csv("proximal.csv",index=False)
