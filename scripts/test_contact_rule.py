"""Test of the contact rule.  equality: two cells, a free step ends exactly at the level m.  test: random problems with 3 to 8 cells and a wide contact band (tolerance 1e-3), so that all branches are used;
in every step: feasibility, G <= m + tol if lam > 0, energy bound of Theorem 3.3, unit mass, positive step length."""
import numpy as np, sys, os, importlib.util
sys.path.insert(0, os.getcwd())
def load(path):
    q=importlib.util.spec_from_file_location("solver",path); a=importlib.util.module_from_spec(q); q.loader.exec_module(a); return a
def problem(A,rng):
    n=rng.integers(3,9); w=rng.uniform(.5,1.5,n); w/=w.sum(); V=rng.uniform(0,4,n); p=rng.uniform(0,1,n); r=rng.dirichlet(np.ones(n))/w; r=np.maximum(r,1e-6); r/=np.sum(w*r); G=np.sum(w*p*r)
    M=A.Mesh(w,V,p,np.arange(n-1),np.arange(1,n),rng.uniform(.5,5,n-1),True); m=G-rng.choice([0.,1e-3,.02,.1])*rng.uniform(); sig2=rng.uniform(.1,1.); return M,max(m,1e-3),r,rng.choice([.02,.05,.1,.3]),sig2
def test(path,N=3000,tol=1e-3,seed=1):
    A=load(path); rng=np.random.default_rng(seed); tot={}; zero=0; bad=dict(infeasible=0,energy=0,upper=0,mass=0)
    for _ in range(N):
        M,m,r0,tau,sig2=problem(A,rng); r,H,c,S=A.run(M,m,r0,3.,tau,sig2,tol)
        zero+=int(np.sum(np.diff(H[:,0])<=0)); bad["infeasible"]+=int((H[:,2]<m-1e-13).any()); bad["mass"]+=abs(np.sum(M.w*r)-1)>1e-11
        a=H[:,1]>0; bad["upper"]+=int((H[a,2]>m+tol).any()); bad["energy"]+=int((np.diff(H[:,3])>H[1:,7]+1e-11).any())
        for k,v in getattr(S,"log",{}).items(): tot[k]=tot.get(k,0)+int(v)
        tot["steps"]=tot.get("steps",0)+len(H)-1; tot["problems with several contacts"]=tot.get("problems with several contacts",0)+(len(c)>1)
    return dict(zero_length_events=zero,**bad,**tot)
def equality(path):
    """two cells; m is the probability after one free step, so this step ends at equality with a clear flag and the next free trial violates the constraint"""
    A=load(path); M=A.Mesh(np.ones(2),np.zeros(2),np.array([1.,0.]),np.array([0]),np.array([1]),np.array([1.]),True); r0=np.array([.95,.05]); m=A.SPS(M,0.,.1).G(A.SPS(M,0.,.1).free(r0)[0])
    r,H,c,S=A.run(M,m,r0,1.,.1); return dict(m=m,contact_times=c,zero_length_events=int(np.sum(np.diff(H[:,0])<=1e-12)),first_multipliers=H[:4,1].tolist(),bisection_trials=S.bis)
if __name__=="__main__":
    for q in sys.argv[1:] or ["sps.py"]: print(os.path.basename(os.path.dirname(os.path.abspath(q))),"\nequality",equality(q),"\nrandom problems",test(q),flush=True)
