import sys, pathlib as _pl
_r = next(p for p in _pl.Path(__file__).resolve().parents if (p / 'groundseg').is_dir()); sys.path.insert(0, str(_r / 'groundseg'))
from paths import SEMKITTI_ROOT, NUSCENES_ROOT, FIG_DIR, velo, label
import numpy as np
from scipy.optimize import minimize
from twod import grid_edges, reduce
def psi(t,tau): return t if tau is None else tau*np.log1p(t/tau)
rng=np.random.default_rng(0); worst=np.inf; agree=0
n=3; cells=[(i,j) for i in range(n) for j in range(n)]; E=grid_edges(n,n)
idx={x:k for k,x in enumerate(cells)}; Ei=np.array([(idx[a],idx[b]) for a,b in E])
for trial in range(60):
    lab=rng.integers(0,3,len(cells)); h=0.15
    P=dict(al=1.0,be=9.0,lam=rng.uniform(0.2,8),D=1.0,tA=0.02,tB=0.05,tJ=0.10)
    lo=np.array(lab==0,float); hi=np.array(lab==1,float)
    def G(u):
        pos=np.maximum(u,0); neg=np.maximum(-u,0)
        g=(lo*(P['be']*psi(pos,P['tB'])+P['al']*psi(neg,P['tA']))).sum()
        s=h-u; g+=(hi*(P['al']*psi(np.maximum(s,0),P['tA'])+P['be']*psi(np.maximum(-s,0),P['tB']))).sum()
        return g+P['lam']*P['D']*psi(np.abs(u[Ei[:,0]]-u[Ei[:,1]]),P['tJ']).sum()
    S,val=reduce({x:1.0 for x in cells if lab[idx[x]]==0},{x:1.0 for x in cells if lab[idx[x]]==1},cells,E,h,**P)
    brute=min(G(np.array([(k>>i)&1 for i in range(9)],float)*h) for k in range(512))
    agree+=abs(brute-val)<1e-9
    for s in range(40):
        r=minimize(G,rng.uniform(-0.1,0.3,9),method='Powell',options={'maxiter':4000,'xtol':1e-7,'ftol':1e-10})
        worst=min(worst,r.fun-val)
print("min-cut equals two-level brute force in",agree,"of 60 scenes")
print("smallest (G(u) - min-cut value) found by 2400 continuous local searches:",worst)
