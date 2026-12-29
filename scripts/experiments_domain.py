"""Sensitivity to the size of the domain (Sections 4.2 and 4.4 of the paper, S5.2 and S5.5 of the supplement).  The same mesh width is used in the common part of the two domains."""
import numpy as np, pandas as pd, sys, os
sys.path.insert(0, os.getcwd()); from sps import *; import references as ref; import experiments_1d as e1; from experiments_2d_refinement import square
rows=[]
def add(*a): rows.append(a); print(a,flush=True); pd.DataFrame(rows,columns="test quantity value".split()).to_csv("domain_size.csv",index=False)
def coefficient(M,r0,S2,m,tf):
    """contact time and onset coefficient from the free flow of SPS, as in Table 3 (b)"""
    S=SPS(M,-1.,tf,1.,1e-12); r=r0; t=0.; dt=tf
    while dt>1e-9:
        S.dt=dt
        while True:
            q=S.free(r)[0]
            if S.G(q)<m: break
            r=q; t+=dt
        dt/=4
    S.dt=1e-6; return t,4*(S.G(r)-S.G(S.free(r)[0]))/1e-6/(np.sqrt(np.pi)*S2(r))
if __name__=="__main__":
    # problem D, radial reference: outer radius 4 and 6 instead of 5
    b=ref.radial_reference(1.,4000,R=5.)
    for R_,N in ((4.,3200),(6.,4800)):
        a=ref.radial_reference(1.,N,R=R_); k=min(N,4000); add(f"D, radial reference, outer radius {R_:g} instead of 5","change of lam",abs(a[4]-b[4])); add(f"D, radial reference, outer radius {R_:g} instead of 5","change of density, L1",np.sum(b[2][:k]*np.abs(a[3][:k]-b[3][:k]))+np.sum(b[2][k:]*b[3][k:])+np.sum(a[2][k:]*a[3][k:]))
    # problem D, SPS on the square (-6,6)^2 instead of (-4,4)^2
    for n,inv in ((40,20),(80,40)):
        M,R,h=square(n); r0=np.exp(-R**2/(2*.35**2)); r0/=np.sum(M.w*r0); r,H,c,_=run(M,.8,r0,1.,1/inv,.5); m2=3*n//2; q=n//4
        M2,R2,_=square(m2,L=6.); z0=np.exp(-R2**2/(2*.35**2)); z0/=np.sum(M2.w*z0); z,H2,c2,_=run(M2,.8,z0,1.,1/inv,.5); Z=z.reshape(m2,m2); I=Z[q:q+n,q:q+n]
        nm=f"D, SPS with h={h:g}, square (-6,6)^2 instead of (-4,4)^2"; add(nm,"change of lam",abs(H[-1,1]-H2[-1,1])); add(nm,"change of density, L1",h*h*(np.abs(I.ravel()-r).sum()+Z.sum()-I.sum())); add(nm,"change of t*",abs(c[0]-c2[0])); add(nm,"largest density at the wall of (-4,4)^2",r.reshape(n,n)[0].max())
    # T1, T2: line references on (-10,10) instead of (-7,7)
    for nm,run_,T in (("T1",1,1.),("T2",5,2.)):
        a=ref.line_reference(run_,T,8960); c=ref.line_reference(run_,T,12800,L=10.); h=14/8960; q=(12800-8960)//2; add(f"{nm}, line reference on (-10,10) instead of (-7,7)","change of lam",abs(a[3]-c[3])); add(f"{nm}, line reference on (-10,10) instead of (-7,7)","change of density, L1",h*(np.abs(c[2][q:q+8960]-a[2]).sum()+c[2][:q].sum()+c[2][q+8960:].sum()))
    # Table 3: contact time and coefficient, runs 1-5 on (-10,10) instead of (-7,7), run 6 on a disc of radius 4.5 instead of 3
    LR=[(e1.ind(.5,2),.6,1.2,.2),(e1.ind(1,20),.5,2.5,.3),(e1.ind(-1,1),.9,0.,.4),(e1.ind(-20,1),.8,.85,.08),(e1.P3,.6,2.,.3)]
    for i,(pp,m,mu,sd) in enumerate(LR):
        o=[]
        for L in (7.,10.):
            N=round((44800 if i==3 else 11200)*L/7); M,x,h=chain_mesh(-L,L,N,e1.Vf,pp); idx=np.where(np.abs(np.diff(M.p))>0)[0]; o.append(coefficient(M,gauss(M,x,mu,sd),lambda r:sum((M.p[a+1]-M.p[a])**2*np.sqrt(r[a]*r[a+1]) for a in idx),m,1e-4 if i==3 else 1e-3))
        add(f"run {i+1}, (-10,10) instead of (-7,7)","change of t*",abs(o[0][0]-o[1][0])); add(f"run {i+1}, (-10,10) instead of (-7,7)","relative change of C_on",abs(o[1][1]/o[0][1]-1))
    o=[]
    for ext in (None,4.5): M,r0,S2,X,Y=e1.polar(ext); o.append(coefficient(M,r0,S2,.8,1e-3)); print("outer cells",np.hypot(X,Y).max())
    add("run 6, radius 4.5 instead of 3","change of t*",abs(o[0][0]-o[1][0])); add("run 6, radius 4.5 instead of 3","relative change of C_on",abs(o[1][1]/o[0][1]-1))
