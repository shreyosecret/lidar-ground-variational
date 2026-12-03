import sys, pathlib as _pl
_r = next(p for p in _pl.Path(__file__).resolve().parents if (p / 'groundseg').is_dir()); sys.path.insert(0, str(_r / 'groundseg'))
from paths import SEMKITTI_ROOT, NUSCENES_ROOT, FIG_DIR, velo, label
import numpy as np
from scipy.stats import norm
rng=np.random.default_rng(1)
al,be,sig,h,nL,nR=1.0,9.0,0.02,0.15,50,50
q=al/(al+be); f=norm.pdf(norm.ppf(q))/sig
def psi(t,tau): return t if tau is None else tau*np.log1p(t/tau)
def dpsi(t,tau): return 1.0 if tau is None else tau/(tau+t)
def pin(r): return np.where(r>=0,al*r,-be*r)
def solve(z,lam,tau):
    V=np.sort(z); n=len(z)
    J=lam*psi(np.abs(V[:,None]-V[None,:]),tau)
    cost=pin(z[0]-V); arg=[]
    for k in range(1,n):
        M=cost[None,:]+J            # [v, v']
        a=M.argmin(1); arg.append(a)
        cost=M[np.arange(len(V)),a]+pin(z[k]-V)
    v=cost.argmin(); path=[v]
    for a in reversed(arg): v=a[v]; path.append(v)
    return V[np.array(path[::-1])]
for lam,tau,name in [(25,None,'TV'),(25,0.10,'LPASSO tau=10cm'),(25,0.02,'LPASSO tau=2cm')]:
    hs=[];nj=[];sup=[]
    for _ in range(300):
        z=np.r_[rng.normal(0,sig,nL),h+rng.normal(0,sig,nR)]
        u=solve(z,lam,tau)
        hs.append(u[nL]-u[nL-1]); nj.append((np.abs(np.diff(u))>1e-12).sum())
    b=0.0
    for _ in range(50): b=-lam*dpsi(h+b,tau)/(al+be)*(1/nL+1/nR)/f
    nj=np.array(nj)
    print(f"{name:16s} bias {100*(np.mean(hs)-h):6.2f} cm (pred {100*b:5.2f})  sd {100*np.std(hs):.2f}  jumps: mean {nj.mean():.2f}, frac with 1 jump {np.mean(nj==1):.2f}")
print("---- location / sharpness / level gap")
rng=np.random.default_rng(2)
for lam,tau,name in [(25,None,'TV'),(25,0.10,'LPASSO tau=10cm'),(25,0.02,'LPASSO tau=2cm')]:
    exact=[];big=[];gap=[];width=[]
    for _ in range(300):
        z=np.r_[rng.normal(0,sig,nL),h+rng.normal(0,sig,nR)]
        u=solve(z,lam,tau); d=np.diff(u)
        k=np.argmax(np.abs(d)); exact.append(k==nL-1); big.append(d[k])
        gap.append(np.median(u[nL:])-np.median(u[:nL]))
        lo=np.median(u[:nL]); hi=np.median(u[nL:])
        mid=(u>lo+0.1*(hi-lo))&(u<hi-0.1*(hi-lo)); width.append(mid.sum())
    print(f"{name:16s} largest jump at true edge {np.mean(exact):.2f}; largest jump mean {100*np.mean(big):.1f} cm; level gap bias {100*(np.mean(gap)-h):.2f} cm; cells in transition {np.mean(width):.2f}")
