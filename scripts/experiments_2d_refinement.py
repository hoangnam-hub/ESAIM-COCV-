"""Joint refinement in dimension two against the independent radial reference (problem D): V=|x|^2/2, sigma^2=1/2, A = unit disc, m=0.8."""
import numpy as np, pandas as pd, sys, os, time
sys.path.insert(0, os.getcwd()); from sps import *; import references as ref
def square(n,L=4.,sub=64):
    """square mesh; p of a cell cut by the circle is its cell average (fraction of the area inside the disc)"""
    h=2*L/n; c=-L+h*(np.arange(n)+.5); X,Y=np.meshgrid(c,c,indexing="ij"); ID=np.arange(n*n).reshape(n,n); I=np.r_[ID[:-1].ravel(),ID[:,:-1].ravel()]; J=np.r_[ID[1:].ravel(),ID[:,1:].ravel()]
    return Mesh(np.full(n*n,h*h),(.5*(X**2+Y**2)).ravel(),frac(X,Y,h,sub).ravel(),I,J,np.ones(len(I)),False),np.hypot(X,Y).ravel(),h
def cellmean(M,R,h,rr,sub=16):
    """cell averages of the radial reference on the square mesh"""
    n=int(np.sqrt(len(R))); c=-n*h/2+h*(np.arange(n)+.5); X,Y=np.meshgrid(c,c,indexing="ij"); o=((np.arange(sub)+.5)/sub-.5)*h; e=np.zeros((n,n)); d=5./len(rr)
    for u in o:
        for v in o: k=(np.hypot(X+u,Y+v)/d).astype(int); e+=np.where(k<len(rr),rr[np.minimum(k,len(rr)-1)],0.)
    return e.ravel()/sub**2
def frac(X,Y,h,sub):
    p=(X**2+Y**2<1).astype(float); o=((np.arange(sub)+.5)/sub-.5)*h; a,b=np.meshgrid(o,o)
    for i,j in zip(*np.where(np.abs(np.hypot(X,Y)-1)<h)): p[i,j]=np.mean((X[i,j]+a)**2+(Y[i,j]+b)**2<1)
    return p
if __name__=="__main__":
    ts,xr,wr,rr,lr,e=ref.radial_reference(1.,4000); r2=ref.radial_reference(1.,2000); rows=[]; print("reference",ts,lr,e,"change under mesh doubling: lam",lr-r2[4],"L1",np.sum(r2[2]*np.abs(r2[3]-(rr*wr).reshape(2000,2).sum(1)/r2[2])))
    for n,inv in ((20,10),(40,20),(80,40),(160,80)):
        M,R,h=square(n); r0=np.exp(-R**2/(2*.35**2)); r0/=np.sum(M.w*r0); t0=time.time(); r,H,c,S=run(M,.8,r0,1.,1/inv,.5); A=H[H[:,1]>0]
        w=np.searchsorted(np.linspace(0,5,4001),R)-1; ex=cellmean(M,R,h,rr); near=np.abs(R-1)<h
        rows.append((n,h,1/inv,h*h*np.abs(r-ex).sum(),abs(H[-1,1]-lr),abs(c[0]-ts),np.sum(M.w*M.p)/np.pi-1,A[:,4].mean(),A[:,5].mean(),A[:,7].max(),A[:,8].max(),h*h*np.abs(r-ex)[near].sum(),time.time()-t0)); print(rows[-1],flush=True)
        pd.DataFrame(rows,columns="n h tau L1 lam tstar areaerr trials newton gap balance L1near time".split()).to_csv("joint_refinement_2d.csv",index=False)
