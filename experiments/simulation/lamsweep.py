import sys, pathlib as _pl
_r = next(p for p in _pl.Path(__file__).resolve().parents if (p / 'groundseg').is_dir()); sys.path.insert(0, str(_r / 'groundseg'))
from paths import SEMKITTI_ROOT, NUSCENES_ROOT, FIG_DIR, velo, label
import numpy as np, itertools, fastae as F, lidarsim as L
D=0.4; HALF=30.0; labels=np.round(np.arange(-3.6,0.62,0.04),3)
def f1(p,t): tp=(p&t).sum(); return 2*tp/max(2*tp+(p&~t).sum()+(~p&t).sum(),1)
res={}
scenes=[(0.03,c,b) for c in [0.10,0.15,0.20] for b in [False,True]]
for slope,curb,bus in scenes:
    seed=int(slope*100)*100+int(curb*100)+(7 if bus else 0)+50000   # fresh seeds, not the benchmark's
    P,gt=L.scan(L.scene(seed,slope=slope,curb=curb,bus=bus),seed); w=(np.abs(P[:,0])<HALF)&(np.abs(P[:,1])<HALF); r=np.hypot(P[:,0],P[:,1])
    U,cnt,m,cell,n=F.grid_unary(P,labels,D,HALF); rho=(cnt>0).mean(); cz=w&(np.abs(np.abs(P[:,1])-6)<1)
    for kind,lam0 in [('TV',0.151),('LP',0.448),('HY',0.218)]:
        for mult in [2,4,8,16]:
            lab,_=F.alpha_expansion(labels,U,rho*lam0*mult,D,F.make_psiJ(kind),cycles=4); uu=labels[lab]
            band=lambda s_: (s_>=-0.10)&(s_<=0.12+0.001*r[m]); ok=band(P[m,2]-uu.reshape(-1)[cell]); ci,cj=cell//n,cell%n
            for di,dj in [(1,0),(-1,0),(0,1),(0,-1)]: ok|=band(P[m,2]-uu[np.clip(ci+di,0,n-1),np.clip(cj+dj,0,n-1)])
            g=np.zeros(len(P),bool); g[np.where(m)[0]]=ok
            res.setdefault((kind,mult),[]).append((f1(g[w],gt[w]),f1(g[cz],gt[cz])))
for k,v in sorted(res.items()):
    a=np.array(v); print(f"{k[0]} x{k[1]:<5} F1 {a[:,0].mean():.4f}  curb-zone F1 {a[:,1].mean():.4f}")
