"""Table S2 of the supplement."""
import numpy as np, pandas as pd, time, sys, os, cvxpy as cp, scipy.sparse as sp
sys.path.insert(0, os.getcwd()); from sps import *; from experiments_siting import mesh2, start2
Vf=lambda x:x**2/2; A1=lambda x:((x>.5)&(x<2)).astype(float)
def conic(M,rp,m,k,sig2):
    ne=len(M.I); n=M.n; B=sp.csr_matrix((np.r_[np.ones(ne),-np.ones(ne)],(np.r_[M.I,M.J],np.r_[np.arange(ne),np.arange(ne)])),shape=(n,ne)); r=cp.Variable(n); f=cp.Variable(ne)
    P=cp.Problem(cp.Minimize(sig2*cp.sum(cp.multiply(M.w,-cp.entr(r)))+(M.w*M.V)@r+.5*cp.sum_squares(f)),[cp.multiply(M.w,r)-M.w*rp+B@cp.multiply(np.sqrt(k),f)==0,(M.w*M.p)@r>=m]); P.solve(solver=cp.CLARABEL)
    return r.value,P.solver_stats.solve_time,P.status,float(P.constraints[1].dual_value)
def ascent(M,m,dt,sig2,rp,tol=1e-6):
    S=SPS(M,m,dt,sig2); k,u=S.predictor(rp,0.); lam=0.; rho=4*sig2/np.ptp(M.p)**2
    for it in range(1,5000):
        u,r,_=S.inner(lam,u,rp,k); f=S.G(r)-m
        if abs(f)<=tol: return it
        lam=max(0.,lam-rho*f)
def med(f,k):
    T=[]
    for _ in range(k): t=time.time(); f(); T.append(time.time()-t)
    return np.median(T)
res=[]
def compare(tag,M,m,rp,dt,sig2,kc,k):
    o=dict(dim=tag,N=M.n); S=SPS(M,m,dt,sig2); r,lam=S.step(rp); I=S.info; o.update(lam=lam,trials=I["trials"],newton=I["newton"],lin=S.lin,balance=I["balance"],eta=I["eta"],gap=I["gap"],sps=med(lambda:SPS(M,m,dt,sig2).step(rp),k))
    S=SPS(M,m,dt,sig2,1e-10,"bisect"); S.step(rp); o.update(bis_trials=S.info["trials"],bis_newton=S.info["newton"],bis=med(lambda:SPS(M,m,dt,sig2,1e-10,"bisect").step(rp),k)); o.update(da_trials=ascent(M,m,dt,sig2,rp),da=med(lambda:ascent(M,m,dt,sig2,rp),1 if k<3 else 3))
    c=[conic(M,rp,m,SPS(M,m,dt,sig2).predictor(rp,0.)[0],sig2) for _ in range(kc)]; o.update(con=np.median([q[1] for q in c]),status=c[0][2],con_L1=np.sum(M.w*np.abs(c[0][0]-r)),con_dlam=abs(c[0][3]-lam))
    res.append(o); print({a:(float(b) if isinstance(b,np.floating) else b) for a,b in o.items()},flush=True); pd.DataFrame(res).to_csv("efficiency.csv",index=False)
if __name__=="__main__":
    for N in (1000,4000,16000,64000):
        M,x,h=chain_mesh(-7,7,N,Vf,A1); r=run(M,.6,gauss(M,x,1.2,.2),.7,.02)[0]; compare("1D",M,.6,r,.01,1.,3 if N<64000 else 1,5)
    for n in (32,64,128,256):
        M,X,Y,s_,h=mesh2(n); r=run(M,.8,start2(M,X,Y),1.5,.05,.5)[0]; compare("2D",M,.8,r,.02,.5,3 if n<256 else 1,5 if n<256 else 1)
