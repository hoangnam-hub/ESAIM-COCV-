"""Location problem: Table S4 of the supplement and the data of Figure 2 of the paper."""
import numpy as np, pandas as pd, time, sys, os
sys.path.insert(0, os.getcwd()); from sps import *
def mesh2(n,L=3.,zones=((1.,3.0),(2.,1.6)),out=.7,x0=(2.,1.)):
    h=2*L/n; c=-L+h*(np.arange(n)+.5); X,Y=np.meshgrid(c,c,indexing="ij"); s_=np.full((n,n),out)
    for R,v in sorted(zones,reverse=True): s_[X**2+Y**2<R*R]=v
    ID=np.arange(n*n).reshape(n,n); I=np.r_[ID[:-1].ravel(),ID[:,:-1].ravel()]; J=np.r_[ID[1:].ravel(),ID[:,1:].ravel()]
    return Mesh(np.full(n*n,h*h),(.5*((X-x0[0])**2+(Y-x0[1])**2)).ravel(),(1-np.exp(-s_)).ravel(),I,J,np.ones(len(I)),False),X,Y,s_,h
def start2(M,X,Y,sd=.35,R=1.):          # Gaussian around the depot, truncated to the depot zone and normalised
    r=(np.exp(-.5*(X**2+Y**2)/sd**2)*(X**2+Y**2<R*R)).ravel(); return r/np.sum(M.w*r)
def particles(M,S_,r0,HD,m,sig2,T,n,h,Np,rng,nrec=30):
    """units on the cell centres: propose one of the four neighbours with probability 1/4 each, reject proposals outside, accept with
    min(1,exp(-(dV-lam(t)dp)/sig2)); time per proposal h^2/(4 sig2); lam(t) is the piecewise linear interpolation of the SPS values"""
    V=M.V.reshape(n,n); p=M.p.reshape(n,n); dt=h*h/(4*sig2); steps=int(round(T/dt)); mv=np.array([[1,0],[-1,0],[0,1],[0,-1]]); i,j=np.divmod(rng.choice(M.n,Np,p=M.w*r0),n); rec=[]
    for q in range(steps):
        d=mv[rng.integers(4,size=Np)]; a=i+d[:,0]; b=j+d[:,1]; ins=(a>=0)&(a<n)&(b>=0)&(b<n); a=np.where(ins,a,i); b=np.where(ins,b,j); lt=np.interp(q*dt,HD[:,0],HD[:,1])
        ac=np.log(rng.random(Np))<-(V[a,b]-V[i,j]-lt*(p[a,b]-p[i,j]))/sig2; i=np.where(ac,a,i); j=np.where(ac,b,j)
        if (q+1)%(steps//nrec)==0: rec.append(((q+1)*dt,p[i,j].mean(),np.mean(rng.exponential(1/S_[i,j])<=1),V[i,j].mean()))
    return np.array(rec)
if __name__=="__main__":
    sig2=.5; m=.85; T=3.; n=120; M,X,Y,S_,h=mesh2(n); r0=start2(M,X,Y); G=lambda r:np.sum(M.w*M.p*r); CV=lambda r:np.sum(M.w*M.V*r)
    rD,HD,cD,SD=run(M,m,r0,T,.025,sig2); rE,HE,_,_=run(M,0.,r0,T,.025,sig2); A=HD[HD[:,1]>0]; print("p initial",G(r0),"probabilities",np.unique(M.p)); print("DDU t*",cD,"lam",HD[-1,1],"rel",G(rD),"cost",CV(rD),"max gap",A[:,7].max(),"max balance",A[:,8].max(),"trials",A[:,4].mean(),flush=True); print("EXO",G(rE),CV(rE))
    ok=M.p>=m; idx=-np.ones(M.n,int); idx[ok]=np.arange(ok.sum()); e=ok[M.I]&ok[M.J]; Mh=Mesh(M.w[ok],M.V[ok],M.p[ok],idx[M.I[e]],idx[M.J[e]],M.W[e],False); rH=run(Mh,0.,r0[ok],T,.025,sig2)[0]; full=np.zeros(M.n); full[ok]=rH; print("mass of the initial density in the depot zone",np.sum(M.w[ok]*r0[ok])); print("HARD",G(full),CV(full),"ratio",CV(full)/CV(rD))
    rng=np.random.default_rng(7); oos=[]
    for nm,q in (("DDU",rD),("EXO",rE),("HARD",full)):
        P=M.w*q; P=P/P.sum(); fr=[np.mean(rng.exponential(1/S_.ravel()[rng.choice(M.n,10000,p=P)])<=1) for _ in range(10)]; oos.append((nm,G(q),np.mean(fr),min(fr),max(fr),np.std(fr,ddof=1),CV(q))); print("OOS",oos[-1],flush=True)
    pd.DataFrame(oos,columns="model reliability oos_mean oos_min oos_max oos_sd cost".split()).to_csv("siting.csv",index=False)
    fro=[]
    for mm in (.60,.65,.70,.75,.80,.85,.90,.94):
        q,Hq,tq,_=run(M,mm,r0,T,.05,sig2); fro.append((mm,CV(q),G(q),Hq[-1,1],tq[0] if tq else np.nan)); print(fro[-1],flush=True)
    recs=np.array([particles(M,S_,r0,HD,m,sig2,T,n,h,50000,np.random.default_rng(100+k)) for k in range(10)]); mean=recs.mean(0); sd=recs.std(0,ddof=1); act=mean[:,0]>cD[0]
    print("particles: 10 runs of 50000; reliability mean over runs, min/max over time",mean[act,1].min(),mean[act,1].max(),"largest sd between runs",sd[act,1].max(),"single-run range",recs[:,act,1].min(),recs[:,act,1].max(),"final",mean[-1],sd[-1])
    # smaller SPS step for the multiplier that the units receive
    rF,HF,cF,_=run(M,m,r0,T,.00625,sig2); recF=np.array([particles(M,S_,r0,HF,m,sig2,T,n,h,50000,np.random.default_rng(200+k)) for k in range(10)]); mf=recF.mean(0); a2=mf[:,0]>cF[0]; print("with tau/4: t*",cF,"SPS cost",CV(rF),"reliability",mf[a2,1].min(),mf[a2,1].max(),"sd",recF.std(0,ddof=1)[a2,1].max(),"cost",mf[-1,3],"dL1",np.sum(M.w*np.abs(rF-rD)))
    np.savez("siting.npz",rD=rD,rE=rE,full=full,HD=HD,HE=HE,rec=mean,recsd=sd,recF=mf,fro=np.array(fro,float),p=M.p,V=M.V,n=n,h=h,tsD=cD[0])
