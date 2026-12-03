import sys, pathlib as _pl
_r = next(p for p in _pl.Path(__file__).resolve().parents if (p / 'groundseg').is_dir()); sys.path.insert(0, str(_r / 'groundseg'))
from paths import SEMKITTI_ROOT, NUSCENES_ROOT, FIG_DIR, velo, label
import numpy as np, fastae as F, lidarsim as L
D=0.4; HALF=30.0; labels=np.round(np.arange(-3.6,0.62,0.04),3)
def f1(p,t): tp=(p&t).sum(); return 2*tp/max(2*tp+(p&~t).sum()+(~p&t).sum(),1)
res={}
for curb in [0.10,0.15,0.20]:
    for bus in [False,True]:
        seed=300+int(curb*100)+(7 if bus else 0)+50000
        P,gt=L.scan(L.scene(seed,slope=0.03,curb=curb,bus=bus),seed); w=(np.abs(P[:,0])<HALF)&(np.abs(P[:,1])<HALF); r=np.hypot(P[:,0],P[:,1])
        for dname,kap,tc,lam0,mults in [('log data',0.02,0.05,0.151,[8]),('linear data',None,None,1.17,[8,16,32,64])]:
            U,cnt,m,cell,n=F.grid_unary(P,labels,D,HALF,kappa=kap,tauc=tc); rho=(cnt>0).mean()
            for mult in mults:
                lab,_=F.alpha_expansion(labels,U,rho*lam0*mult,D,F.make_psiJ('TV'),cycles=4); uu=labels[lab]
                band=lambda s_: (s_>=-0.10)&(s_<=0.12+0.001*r[m]); ok=band(P[m,2]-uu.reshape(-1)[cell]); ci,cj=cell//n,cell%n
                for di,dj in [(1,0),(-1,0),(0,1),(0,-1)]: ok|=band(P[m,2]-uu[np.clip(ci+di,0,n-1),np.clip(cj+dj,0,n-1)])
                g=np.zeros(len(P),bool); g[np.where(m)[0]]=ok
                carzone=w&~gt   # non-ground recall = 1 - fraction of objects labeled ground
                res.setdefault((dname,mult),[]).append((f1(g[w],gt[w]),1-(g[carzone]).mean()))
for k,v in sorted(res.items()):
    a=np.array(v); print(f"TV jumps, {k[0]:11s} lam x{k[1]:<5} F1 {a[:,0].mean():.4f}  non-ground recall {a[:,1].mean():.4f}")
