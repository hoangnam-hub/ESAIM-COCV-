"""Independent references (nothing here uses sps.py).
1. Free flow for V = |x-c|^2/2, sigma = 1 on the whole space (Ornstein-Uhlenbeck, Gaussian in closed form): whole-space reference values of the
   contact times and onset constants, runs 1-6.  The walls of the bounded domains are not in this model; see experiments_domain.py.
2. Constrained flow after contact: reversible nearest-neighbour generator with rates exp(-(difference of V - lam p)/2),
   implicit Euler on the grid t_j = t_* + (j eta)^2, the multiplier of each step by Brent's method, three-level Richardson in eta, then Richardson in h."""
import numpy as np
from scipy.stats import norm, ncx2
from scipy.optimize import brentq
from scipy.integrate import quad
from scipy.linalg import solve_banded
RUNS={1:dict(br=[.5,2.],p=[0.,1.,0.],m=.6,mu=1.2,sd=.2),2:dict(br=[1.],p=[0.,1.],m=.5,mu=2.5,sd=.3),3:dict(br=[-1.,1.],p=[0.,1.,0.],m=.9,mu=0.,sd=.4),
      4:dict(br=[1.],p=[1.,0.],m=.8,mu=.85,sd=.08),5:dict(br=[-.5,1.],p=[.2,.5,.9],m=.6,mu=2.,sd=.3)}
def free1(R,t):
    mu=R["mu"]*np.exp(-t); s=np.sqrt(1+(R["sd"]**2-1)*np.exp(-2*t)); return mu,s
def P1(R,t):
    mu,s=free1(R,t); c=np.r_[0.,norm.cdf((np.array(R["br"])-mu)/s),1.]; return np.sum(np.array(R["p"])*np.diff(c))
def first_contact(P,m,T=6.,n=60001):
    t=np.linspace(0,T,n); v=np.array([P(q) for q in t])-m; i=np.argmax(v<0); return brentq(lambda q:P(q)-m,t[i-1],t[i],xtol=1e-15)
def onset1(R):
    t=first_contact(lambda q:P1(R,q),R["m"],3.,3001); mu,s=free1(R,t); b=np.array(R["br"]); d=np.diff(R["p"]); f=norm.pdf(b,mu,s)
    dmu=-mu; ds=(1-s*s)/s                      # d/dt of mean and of standard deviation
    dP=np.sum(-d*f*(-(dmu+(b-mu)/s*ds)))       # P = p_last - sum d*cdf(b)
    return t,-dP,-4*dP/(np.sqrt(np.pi)*np.sum(d*d*f))
def onset_disc():
    c=np.array([.8,.5]); x0=np.array([.1,0.]); sd=.35; m=.8; ms=lambda t:(c+(x0-c)*np.exp(-t),1+(sd*sd-1)*np.exp(-2*t))
    P=lambda t:ncx2.cdf(1/ms(t)[1],2,np.sum(ms(t)[0]**2)/ms(t)[1]); t=first_contact(P,m,1.,1001); h=1e-5; q=-(8*(P(t+h)-P(t-h))-(P(t+2*h)-P(t-2*h)))/(12*h)
    mu,v=ms(t); S=quad(lambda a:np.exp(-((np.cos(a)-mu[0])**2+(np.sin(a)-mu[1])**2)/(2*v))/(2*np.pi*v),0,2*np.pi,epsabs=1e-13)[0]; return t,q,4*q/(np.sqrt(np.pi)*S)
class Gen:
    def __init__(s,w,W,V,p,sig2): s.w,s.W,s.V,s.p,s.s2=w,W,V,p,sig2
    def step(s,r,lam,dt):
        q=(s.V-lam*s.p)/s.s2; d=np.diff(q); a=s.s2*s.W*np.exp(-d/2); b=s.s2*s.W*np.exp(d/2); n=len(r); ab=np.zeros((3,n)); ab[1]=s.w   # a: K->K+1, b: back
        ab[1,:-1]+=dt*a; ab[1,1:]+=dt*b; ab[0,1:]=-dt*b; ab[2,:-1]=-dt*a; return solve_banded((1,1),ab,s.w*r,check_finite=False)
    def march(s,r,m,span,J):
        eta=np.sqrt(span)/J; lam=0.; f=lambda l,dt:np.sum(s.w*s.p*s.step(r,l,dt))-m
        for j in range(1,J+1):
            dt=(2*j-1)*eta*eta; lo=max(0.,lam-1.); hi=lam+.5
            while f(lo,dt)>0 and lo>0: lo=max(0.,lo-1.)
            while f(hi,dt)<0: hi+=1.
            lam=brentq(f,lo,hi,args=(dt,),xtol=1e-13,rtol=1e-14); r=s.step(r,lam,dt)
        return np.r_[r,lam]
def richardson(g,r,m,span,J): a,b,c=(g.march(r,m,span,k) for k in (J,2*J,4*J)); d1=2*b-a; d2=2*c-b; z=(4*d2-d1)/3; return z,np.abs(z-d2).max()
def line_reference(run,T,N,J=100,L=7.):      # domain (-L,L) with no flux at its ends
    R=RUNS[run]; h=2*L/N; e=np.linspace(-L,L,N+1); x=(e[1:]+e[:-1])/2; t=onset1(R)[0]; mu,s=free1(R,t); r=np.diff(norm.cdf((e-mu)/s))/h; r/=h*r.sum()
    p=np.array(R["p"])[np.searchsorted(R["br"],x)]; z,err=richardson(Gen(np.full(N,h),np.full(N-1,1/h),x*x/2,p,1.),r,np.sum(h*p*r),T-t,J); return t,x,z[:-1],z[-1],err
DISC=dict(m=.8,sd=.35,sig2=.5)      # V=|x|^2/2, sigma^2=1/2, A = unit disc, centred start: radial on the plane and on a disc
def disc_contact(D=DISC): v=1/(2*np.log(1/(1-D["m"]))); return -.5*np.log((D["sig2"]-v)/(D["sig2"]-D["sd"]**2)),v
def radial_reference(T,N,J=100,R=5.,D=DISC):   # large-domain approximation: disc |x|<R, no flux at |x|=R, cells are rings with volume pi(e_out^2-e_in^2)
    t,v=disc_contact(D); e=np.linspace(0,R,N+1); x=(e[1:]+e[:-1])/2; w=np.pi*(e[1:]**2-e[:-1]**2); r=(np.exp(-e[:-1]**2/(2*v))-np.exp(-e[1:]**2/(2*v)))/w; r/=np.sum(w*r); p=(x<1).astype(float)
    z,err=richardson(Gen(w,2*np.pi*e[1:-1]/np.diff(x),x*x/2,p,D["sig2"]),r,np.sum(w*p*r),T-t,J); return t,x,w,z[:-1],z[-1],err
