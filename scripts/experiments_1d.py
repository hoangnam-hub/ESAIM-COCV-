"""Tables 2 and 3 of the paper; Tables S1 and S3, the closing law and the data of Figure S1 of the supplement."""
import numpy as np, pandas as pd, time, sys, os
sys.path.insert(0, os.getcwd()); from sps import *; import references as ref
from scipy.optimize import brentq
Vf=lambda x:x**2/2; ind=lambda a,b:(lambda x:((x>a)&(x<b)).astype(float)); P3=lambda x:np.where(x<-.5,.2,np.where(x<1.,.5,.9))
probs={"T1":(ind(.5,2),.6,1.2,.2),"T2":(P3,.6,2.,.3)}; TE={"T1":1.,"T2":2.}; RN={"T1":1,"T2":5}
def part_joint():
    rows=[]
    for name,(pp,m,mu,sd) in probs.items():
        ts,xr,rr,lr,_=ref.line_reference(RN[name],TE[name],8960); g=[ref.line_reference(RN[name],TE[name],4480)]; print(name,"reference: own change in lam under mesh doubling",lr-g[0][3],"in L1",.003125*np.abs(g[0][2]-rr.reshape(4480,-1).mean(1)).sum(),flush=True)
        for j in range(5):
            N=280*2**j; inv=25*2**j; M,x,h=chain_mesh(-7,7,N,Vf,pp); r,H,c,S=run(M,m,gauss(M,x,mu,sd),TE[name],1/inv); i=np.where(np.abs(np.diff(M.p))>0)[0]; A=H[H[:,1]>0]
            e=h*np.abs(r-rr.reshape(N,-1).mean(1)).sum()
            J=max(abs(np.log(r[a+1]/r[a])-H[-1,1]*(M.p[a+1]-M.p[a])) for a in i)
            rows.append((name,h,1/inv,e,abs(H[-1,1]-lr),abs(c[0]-ts),J,A[:,4].mean(),A[:,4].max(),A[:,5].mean(),A[:,6].max(),A[:,7].max(),A[:,8].max(),np.diff(H[:,3]).max(),(m-H[:,2]).max(),S.repaired,abs(h*r.sum()-1))); print(rows[-1],flush=True)
    pd.DataFrame(rows,columns="prob h tau L1 lam tstar jump trials trials_max newton eta gap balance dF viol repaired mass".split()).to_csv("joint_refinement.csv",index=False)
def part_graded():
    rows=[]; TS={"T1":.6,"T2":1.4}
    for name,(pp,m,mu,sd) in probs.items():
        M,x,h=chain_mesh(-7,7,5600,Vf,pp); r0=gauss(M,x,mu,sd); rR,HR,cR,_=run(M,m,r0,TS[name]+.1,1/3200); j=HR[:,1]>0; sR=HR[j,0]-cR[0]; lR=HR[j,1]
        for n in (25,50,100,200,400):
            o=[name,n]
            for g in (False,True):
                r,H,c,S=run(M,m,r0,TS[name],1/n,graded=g); a=H[:,1]>0; t0=c[0]; s_=H[a,0]-t0; o+=[np.abs(H[a,1]-np.interp(np.sqrt(s_),np.sqrt(sR),lR)).max(),a.sum()]
            rows.append(o); print(o,flush=True)
    pd.DataFrame(rows,columns="prob inv_tau lam_uniform steps_uniform lam_graded steps_graded".split()).to_csv("graded_steps.csv",index=False)
def part_alternatives():
    pp,m,mu,sd=probs["T1"]; N=5600; tau=1/100; M,x,h=chain_mesh(-7,7,N,Vf,pp); r0=gauss(M,x,mu,sd); rS,HS,_,_=run(M,m,r0,1.,tau,graded=False); G=lambda r:np.sum(M.w*M.p*r); rows=[("SPS",0,0.,(m-HS[:,2]).max(),HS[-1,1],0)]
    for eta in (1e-1,1e-2,1e-3,1e-4):
        S=SPS(M,m,tau,1.,1e-12); r=r0; lam=0.; v=[]
        for n in range(100):
            k,u=S.predictor(r,lam); f=lambda l:G(S.inner(l,u,r,k)[1])-m+eta*l; lam=0. if f(0.)>=0 else brentq(f,0.,50.,xtol=1e-12); r=S.inner(lam,u,r,k)[1]; v.append(m-G(r))
        rows.append(("penalty",eta,h*np.abs(r-rS).sum(),max(v),lam,0)); print(rows[-1],flush=True)
    for l in (.2,.1,.05,.025):
        Ms,_,_=chain_mesh(-7,7,N,Vf,lambda x:.5*(np.tanh((x-.5)/l)-np.tanh((x-2)/l))); r,H,_,_=run(Ms,m,r0,1.,tau,graded=False); i=np.argmax(M.p>0); rows.append(("smoothed",l,h*np.abs(r-rS).sum(),m-G(r),H[-1,1],r[i-1]/r[i])); print(rows[-1],flush=True)
    print(rows[0],"theta",np.exp(-HS[-1,1])); pd.DataFrame(rows,columns="method par L1 violation lam ratio".split()).to_csv("alternatives.csv",index=False)
def polar(ext=None):
    """polar mesh of the disc of radius 3; with ext, rings of the last width are added until the radius is at least ext"""
    R=3.;Nr1,Nr2,Nth=60,80,48; a_=np.linspace(0,1,Nr1+1); b_=np.linspace(0,1,Nr2+1); g_=3.2; inn=1-np.expm1(g_*(1-a_))/np.expm1(g_); ou=1+(R-1)*np.expm1((g_+1)*b_)/np.expm1(g_+1); rf=np.r_[inn,ou[1:]]; rf[0]=0; rf=rf if ext is None else np.r_[rf,3+(rf[-1]-rf[-2])*np.arange(1,int(np.ceil((ext-3)/(rf[-1]-rf[-2])))+1)]; Nr=len(rf)-1
    rc=.5*(rf[1:]+rf[:-1]); dth=2*np.pi/Nth; th=(np.arange(Nth)+.5)*dth; X=rc[:,None]*np.cos(th); Y=rc[:,None]*np.sin(th); ID=np.arange(Nr*Nth).reshape(Nr,Nth); print("polar mesh",Nr,Nth,"radial spacing at the interface",rf[Nr1]-rf[Nr1-1],rf[Nr1+1]-rf[Nr1])
    M=Mesh(np.repeat(.5*(rf[1:]**2-rf[:-1]**2)*dth,Nth),(.5*((X-.8)**2+(Y-.5)**2)).ravel(),np.repeat((rc<1).astype(float),Nth),np.r_[ID[:-1].ravel(),ID.ravel()],np.r_[ID[1:].ravel(),np.roll(ID,-1,axis=1).ravel()],np.r_[np.repeat(rf[1:-1]*dth/np.diff(rc),Nth),np.repeat((rf[1:]-rf[:-1])/(rc*dth),Nth)],False)
    r0=np.exp(-.5*((X-.1)**2+Y**2)/.35**2).ravel(); r0/=np.sum(M.w*r0); return M,r0,(lambda r:dth*np.sum(np.sqrt(r[ID[Nr1-1]]*r[ID[Nr1]]))),X,Y
def part_onset():
    LR=[(ind(.5,2),.6,1.2,.2),(ind(1,8),.5,2.5,.3),(ind(-1,1),.9,0.,.4),(ind(-8,1),.8,.85,.08),(P3,.6,2.,.3)]; law=[]; O={}
    for i in range(6):
        if i<5:
            pp,m,mu,sd=LR[i]; N=44800 if i==3 else 11200; M,x,h=chain_mesh(-7,7,N,Vf,pp); r0=gauss(M,x,mu,sd); idx=np.where(np.abs(np.diff(M.p))>0)[0]; S2=lambda r:sum((M.p[a+1]-M.p[a])**2*np.sqrt(r[a]*r[a+1]) for a in idx); te,qe,Ce=ref.onset1(ref.RUNS[i+1]); edges=np.linspace(-7,7,N+1); exact=lambda t:np.diff(ref.norm.cdf((edges-ref.free1(ref.RUNS[i+1],t)[0])/ref.free1(ref.RUNS[i+1],t)[1]))/h
        else: m=.8; M,r0,S2,X,Y=polar(); te,qe,Ce=ref.onset_disc(); mt=lambda t:(np.array([.8,.5])+(np.array([.1,0.])-np.array([.8,.5]))*np.exp(-t),1+(.35**2-1)*np.exp(-2*t)); exact=lambda t:np.exp(-((X-mt(t)[0][0])**2+(Y-mt(t)[0][1])**2)/(2*mt(t)[1])).ravel()
        tf=1e-4 if i==3 else 1/1000; S=SPS(M,-1.,tf,1.,1e-12); r=r0; t=0.; dt=tf
        while dt>1e-9:                       # free flow up to contact with steps tf, tf/4, ...
            S.dt=dt
            while True:
                q=S.free(r)[0]
                if S.G(q)<m: break
                r=q; t+=dt
            dt/=4
        S.dt=1e-6; qq=(S.G(r)-S.G(S.free(r)[0]))/1e-6; C=4*qq/(np.sqrt(np.pi)*S2(r)); S.m=m; s1,s2=(4e-5,1e-3) if i==3 else (4e-4,1e-2); L=[]; rx=exact(te); rx/=np.sum(M.w*rx)   # constrained stage from the exact density at contact
        for a in ((1/5000,1/10000) if i==3 else (1/2000,1/4000)):
            K=int(np.ceil(np.sqrt(s2)/a)); S.m=S.G(rx); z=rx; lam=0.; l=[]
            for k in range(K): S.dt=(2*k+1)*a*a; z,lam=S.step(z,lam); l.append(lam)
            L.append(np.array(l))
        K=len(L[0]); s=(np.arange(1,K+1)*(1/5000 if i==3 else 1/2000))**2; f=L[1][1::2][:K]; y=2*f-L[0][:len(f)]; s=s[:len(y)]; w=s>=s1; F=np.polyfit(np.sqrt(s[w]),y[w]/np.sqrt(s[w]),2)
        O[i]=(s,y,Ce); at=lambda q:np.interp(q,s,y)/np.sqrt(q); law.append((i+1,t,te,C,Ce,C/Ce-1,at(s1),at(s2),F[2],F[2]/Ce-1,F[1],np.abs(y[w]-f[w]).max())); print(law[-1],flush=True)
    pd.DataFrame(law,columns="run tstar tstar_exact C_sps C_exact C_err ratio_s1 ratio_s2 a0 a0_err slope timeerr".split()).to_csv("onset_sps.csv",index=False); np.savez("onset_sps.npz",**{f"{i}_{k}":v for i,c_ in O.items() for k,v in zip("TLC",c_)})
def part_closing():
    F_=[]
    for lo,hi,mu,sd in ((-1,1,0.,.4),(.5,2,1.2,.2)):
        N=2800; M,x,h=chain_mesh(-7,7,N,Vf,ind(lo,hi)); A=M.p>0; e0=np.exp(-.5*((x-mu)/sd)**2)*A; e0/=h*e0.sum(); nA=A.sum(); Mh=Mesh(M.w[A],M.V[A],M.p[A],np.arange(nA-1),np.arange(1,nA),np.full(nA-1,1/h),True)
        rf=[]; run(Mh,0.,e0[A],2.,2e-3,cb=lambda t,r,l:rf.append(r.copy())); i0,i1=np.where(A)[0][[0,-1]]; u=np.unique(np.r_[np.logspace(-10,-2.5,600),1-np.logspace(-10,-2.5,600),np.linspace(10**-2.5,1-10**-2.5,4000)]); xe=-7+h*np.arange(1,N+1); qf=lambda r:np.interp(u,np.clip(h*np.cumsum(r),0,1),xe); prev=None
        for eps in (1e-1,1e-2,1e-3,1e-4,1e-5):
            z=dict(L1=0,W2=0,tr=0,k=0)
            def cb(t,r,l):
                f=np.zeros(N); f[A]=rf[z['k']]; z['k']+=1; z['L1']=max(z['L1'],h*np.abs(r-f).sum()); z['tr']+=2e-3*(r[i0-1]+r[i1+1])
                if z['k']%10==0: z['W2']=max(z['W2'],np.sqrt(np.trapezoid((qf(r)-qf(f))**2,u)))
            r,H,c,S=run(M,1-eps,e0,2.,2e-3,tol=eps*1e-6,graded=False,cb=cb); F_.append((lo,eps,z['L1'],z['L1']/eps,z['W2'],z['tr'],z['tr']/eps,H[:,4].max(),np.mean(H[2:,4]),H[-1,1],np.nan if prev is None else np.log10(prev/z['W2']),H[:,9].sum())); print(F_[-1],flush=True); prev=z['W2']
    pd.DataFrame(F_,columns="set risk L1 L1ratio W2 trace traceratio maxtrials meantrials lam order refresh".split()).to_csv("closing_sps.csv",index=False)
def part_membrane():
    pp,m,mu,sd=probs["T1"]; M,x,h=chain_mesh(-7,7,2800,Vf,pp); r0=gauss(M,x,mu,sd); sn={T:run(M,m,r0,T,1/1000)[0] for T in (.2,.5,3.)}; r,H,c,_=run(M,m,r0,3.,1/1000); f,Hf,_,_=run(M,0.,r0,3.,1/1000); i=np.where(M.p>0)[0]
    for T,s in sn.items(): print(T,"at .5:",s[i[0]-1],s[i[0]],"at 2:",s[i[-1]],s[i[-1]+1])
    print("contacts",c,"lam(3)",H[-1,1]); np.savez("membrane_sps.npz",x=x,H=H,Hf=Hf,ts=c[0],**{f"s{k}":v for k,v in sn.items()})
def part_contact():
    """the two-cell example: previous density (m,1-m), no positive free step is feasible"""
    M=Mesh(np.ones(2),np.zeros(2),np.array([1.,0.]),np.array([0]),np.array([1]),np.array([1.]),True); m=.7; S=SPS(M,m,.1); print("free trial minus m, steps 1e-6,1e-3,0.1:",[(setattr(S,'dt',q),S.G(S.free(np.array([m,1-m]))[0])-m)[1] for q in (1e-6,1e-3,.1)])
    for r0 in ([m,1-m],[.95,.05]): r,H,c,S=run(M,m,np.array(r0),4.,.1); print("start",r0,"contacts",c,"final",r,"lam",H[-1,1],"exact",np.log(m/(1-m)),"min G - m",H[:,2].min()-m,"max gap",H[:,7].max())
if __name__=="__main__":
    for f in (part_contact,part_joint,part_graded,part_alternatives,part_onset,part_closing,part_membrane): print("==",f.__name__,flush=True); f()
