import sys, pathlib as _pl
_r = next(p for p in _pl.Path(__file__).resolve().parents if (p / 'groundseg').is_dir()); sys.path.insert(0, str(_r / 'groundseg'))
from paths import SEMKITTI_ROOT, NUSCENES_ROOT, FIG_DIR, velo, label
import numpy as np, networkx as nx, itertools
def psi(t,tau): return t if tau is None else tau*np.log1p(t/tau)
def grid_edges(nx_,ny):
    E=[]
    for i in range(nx_):
        for j in range(ny):
            if i+1<nx_: E.append(((i,j),(i+1,j)))
            if j+1<ny: E.append(((i,j),(i,j+1)))
    return E
def mincut(cells,E,wS,wT,c):
    """minimize sum_{x in S} wS[x] + sum_{x notin S} wT[x] + c*cut(S); return S"""
    G=nx.DiGraph(); s,t='s','t'; G.add_node(s); G.add_node(t)
    for x in cells:
        if wT.get(x,0)>0: G.add_edge(s,x,capacity=wT[x])   # cut if x not in S
        if wS.get(x,0)>0: G.add_edge(x,t,capacity=wS[x])   # cut if x in S
    for a,b in E:
        G.add_edge(a,b,capacity=c); G.add_edge(b,a,capacity=c)
    val,(src,_)=nx.minimum_cut(G,s,t)
    return set(src)-{s}, val
def energy_full(u,low,high,E,h,al,be,lam,D,tA,tB,tJ):
    g=0.0
    for x,z in low.items():  # points at 0, weight z
        v=u[x]; g+= z*(be*psi(v,tB) if v>0 else al*psi(-v,tA))
    for x,z in high.items():
        v=u[x]; s=h-v; g+= z*(al*psi(s,tA) if s>=0 else be*psi(-s,tB))
    for a,b in E: g+=lam*D*psi(abs(u[a]-u[b]),tJ)
    return g
def reduce(low,high,cells,E,h,al,be,lam,D,tA,tB,tJ):
    wS={x:be*psi(h,tB)*low[x] for x in low}; wT={x:al*psi(h,tA)*high[x] for x in high}
    return mincut(cells,E,wS,wT,lam*D*psi(h,tJ))
if __name__=="__main__":
    # sanity check of reduction theorem on a 4x4 grid with random two-level data
    rng=np.random.default_rng(0); worst=np.inf
    for trial in range(40):
        nxg,ny=4,4; cells=[(i,j) for i in range(nxg) for j in range(ny)]; E=grid_edges(nxg,ny)
        lab=rng.integers(0,3,len(cells))  # 0 low,1 high,2 empty
        low={x:1.0 for x,l in zip(cells,lab) if l==0}; high={x:1.0 for x,l in zip(cells,lab) if l==1}
        h=0.15; P=dict(al=1.0,be=9.0,lam=rng.uniform(0.5,6),D=1.0,tA=0.02,tB=0.05,tJ=0.10)
        S,val=reduce(low,high,cells,E,h,**P)
        # brute force over all subsets for two-level optimum
        best=min(energy_full({x:(h if (k>>i)&1 else 0.0) for i,x in enumerate(cells)},low,high,E,h,**P) for k in range(1<<16)) if trial<3 else val
        assert abs(best-val)<1e-9, (best,val)
        # random continuous u + coordinate descent must never beat val
        for start in range(30):
            u={x:rng.uniform(-0.1,0.3) for x in cells}
            for sweep in range(30):
                for x in cells:
                    cand=np.r_[np.linspace(-0.1,0.3,41),[0,h]]
                    vals=[energy_full({**u,x:v},low,high,E,h,**P) for v in cand]
                    u[x]=cand[int(np.argmin(vals))]
            g=energy_full(u,low,high,E,h,**P); worst=min(worst,g-val)
    print("min over searches of G(u) - min-cut value:", worst)
