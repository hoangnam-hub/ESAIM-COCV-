"""Equilibrium law: the multiplier of long SPS runs against the closed form sigma^2*(logit m - logit a), a = free equilibrium probability of A (T1),
and against the root of the scalar equation (T2).  Also writes the data of Figure 1."""
import numpy as np, pandas as pd, sys, os
sys.path.insert(0, os.getcwd()); from sps import *; import references as ref; import experiments_1d as e1
from scipy.integrate import quad
from scipy.optimize import brentq
lg=lambda q:np.log(q/(1-q)); Vf=e1.Vf; T=12.; tau=1/200; rows=[]
def add(*a): rows.append(a); print(a,flush=True); pd.DataFrame(rows,columns="problem m a lam_formula lam_T theta_formula theta_T t_contact".split()).to_csv("equilibrium.csv",index=False)
g=lambda lo,hi:quad(lambda x:np.exp(-x*x/2),lo,hi,epsabs=1e-14)[0]
pp,_,mu,sd=e1.probs["T1"]; M,x,h=chain_mesh(-7,7,2800,Vf,pp); r0=gauss(M,x,mu,sd); a=g(.5,2.)/g(-7,7)
for m in (.4,.5,.6,.7,.8,.9,.95,.99):
    r,H,c,S=run(M,m,r0,T,tau); lf=lg(m)-lg(a); add("T1",m,a,lf,H[-1,1],np.exp(-lf),np.exp(-H[-1,1]),c[0])
pp,m,mu,sd=e1.probs["T2"]; M,x,h=chain_mesh(-7,7,2800,Vf,pp); I=np.array([g(-7,-.5),g(-.5,1.),g(1.,7)]); q=np.array([.2,.5,.9]); f=lambda l:np.sum(q*I*np.exp(l*q))/np.sum(I*np.exp(l*q))-m; lf=brentq(f,0,50); r,H,c,S=run(M,m,gauss(M,x,mu,sd),T,tau); add("T2",m,f(0.)+m,lf,H[-1,1],np.exp(-lf),np.exp(-H[-1,1]),c[0])
pp,m,mu,sd=e1.probs["T1"]; M,x,h=chain_mesh(-7,7,2800,Vf,pp); r0=gauss(M,x,mu,sd); out={}
for t in (1.,): out["r"]=run(M,m,r0,t,1/1000)[0]; out["t"]=t
r,H,c,S=run(M,m,r0,6.,1/1000); ts,q_,C=ref.onset1(ref.RUNS[1]); m1,s1=ref.free1(ref.RUNS[1],1.); np.savez("overview.npz",x=x,H=H[:,:3],C=C,tsw=ts,ts=c[0],free=np.exp(-.5*((x-m1)/s1)**2)/s1/np.sqrt(2*np.pi),a=a,**out)
i=np.where(M.p>0)[0]; print("t=1: outside/inside at .5",out["r"][i[0]-1],out["r"][i[0]],"at 2",out["r"][i[-1]+1],out["r"][i[-1]],"theta(1)",np.exp(-np.interp(1.,H[:,0],H[:,1])),"lam(3)",np.interp(3.,H[:,0],H[:,1]),"free prob at t=1",ref.P1(ref.RUNS[1],1.),"at 6",ref.P1(ref.RUNS[1],6.))
