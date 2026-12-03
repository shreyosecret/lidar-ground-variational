import sys, pathlib as _pl
_r = next(p for p in _pl.Path(__file__).resolve().parents if (p / 'groundseg').is_dir()); sys.path.insert(0, str(_r / 'groundseg'))
from paths import SEMKITTI_ROOT, NUSCENES_ROOT, FIG_DIR, velo, label
import numpy as np, time, itertools, pypatchworkpp, fastae as F, lidarsim as L, sys
D=0.4; HALF=30.0; labels=np.round(np.arange(-3.6,0.62,0.04),3)
cfg=[('TV','TV',0.151),('L-PASSO','LP',0.448),('Hybrid','HY',0.218),('Slope-tol','LS',0.377)]
def prf(pred,true):
    tp=(pred&true).sum(); fp=(pred&~true).sum(); fn=(~pred&true).sum()
    return tp/max(tp+fp,1), tp/max(tp+fn,1), 2*tp/max(2*tp+fp+fn,1)
rows=[]
for slope,curb,bus in itertools.product([0.0,0.03,0.06],[0.10,0.15,0.20],[False,True]):
    seed=int(slope*100)*100+int(curb*100)+(7 if bus else 0)
    sc=L.scene(seed,slope=slope,curb=curb,bus=bus); P,gt=L.scan(sc,seed)
    w=(np.abs(P[:,0])<HALF)&(np.abs(P[:,1])<HALF); r=np.hypot(P[:,0],P[:,1])
    curbzone=w&(np.abs(np.abs(P[:,1])-6.0)<1.0)
    pw=pypatchworkpp.patchworkpp(pypatchworkpp.Parameters()); pw.estimateGround(P)
    gpw=np.zeros(len(P),bool); gpw[pw.getGroundIndices()]=True
    preds={'Patchwork++':gpw}
    U,cnt,m,cell,n=F.grid_unary(P,labels,D,HALF); rho=(cnt>0).mean()
    for name,kind,lam0 in cfg:
        lab,e=F.alpha_expansion(labels,U,rho*lam0,D,F.make_psiJ(kind),cycles=4)
        uu=labels[lab]; s=P[m,2]-uu.reshape(-1)[cell]; band=lambda s_: (s_>=-0.10)&(s_<=0.12+0.001*r[m])
        g=np.zeros(len(P),bool); g[np.where(m)[0]]=band(s); preds[name]=g
        # neighborhood rule: ground if in band of own cell or any 4-neighbor cell
        ok=band(s); ci,cj=cell//n,cell%n
        for di,dj in [(1,0),(-1,0),(0,1),(0,-1)]:
            ni=np.clip(ci+di,0,n-1); nj=np.clip(cj+dj,0,n-1); ok|=band(P[m,2]-uu[ni,nj])
        g2=np.zeros(len(P),bool); g2[np.where(m)[0]]=ok; preds[name+'+nbr']=g2
    for name,g in preds.items():
        p,rc,f=prf(g[w],gt[w]); _,_,fc=prf(g[curbzone],gt[curbzone])
        rows.append((slope,curb,bus,name,p,rc,f,fc))
    print(f"slope {slope:.2f} curb {curb:.2f} bus {bus!s:5}: "+" | ".join(f"{nm} F1 {f:.3f}/curb {fc:.3f}" for (_,_,_,nm,_,_,f,fc) in rows[-9:]),flush=True)
import pickle; pickle.dump(rows,open('bench_rows.pkl','wb'))
