import sys, pathlib as _pl
_r = next(p for p in _pl.Path(__file__).resolve().parents if (p / 'groundseg').is_dir()); sys.path.insert(0, str(_r / 'groundseg'))
from paths import SEMKITTI_ROOT, NUSCENES_ROOT, FIG_DIR, velo, label
import numpy as np
from scipy.stats import norm
rng=np.random.default_rng(0)
al,be,sig,h,nL,nR=1.0,9.0,0.02,0.15,50,50
q=al/(al+be)
def psi(t,tau): return t if tau is None else tau*np.log1p(t/tau)
def dpsi(t,tau): return 1.0 if tau is None else tau/(tau+t)
def pin(r): return np.where(r>=0,al*r,-be*r)
def fit(zL,zR,lam,tau):
    A=np.sort(zL);B=np.sort(zR)
    DL=pin(zL[None,:]-A[:,None]).sum(1); DR=pin(zR[None,:]-B[:,None]).sum(1)
    Q=DL[:,None]+DR[None,:]+lam*psi(np.abs(B[None,:]-A[:,None]),tau)
    i,j=np.unravel_index(np.argmin(Q),Q.shape); return B[j]-A[i]
f=norm.pdf(norm.ppf(q))/sig
for lam,tau,name in [(25,None,'TV'),(25,0.10,'LPASSO tau=10cm'),(25,0.02,'LPASSO tau=2cm')]:
    hs=np.array([fit(rng.normal(0,sig,nL),h+rng.normal(0,sig,nR),lam,tau) for _ in range(2000)])
    # predicted bias: solve fixed point b = -lam*dpsi(h+b)/(al+be)*(1/nL+1/nR)/f
    b=0.0
    for _ in range(50): b=-lam*dpsi(h+b,tau)/(al+be)*(1/nL+1/nR)/f
    print(f"{name:18s} mean bias {100*(hs.mean()-h):6.2f} cm  predicted {100*b:6.2f} cm  sd {100*hs.std():.2f} cm")
