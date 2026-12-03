import sys, pathlib as _pl
_r = next(p for p in _pl.Path(__file__).resolve().parents if (p / 'groundseg').is_dir()); sys.path.insert(0, str(_r / 'groundseg'))
from paths import SEMKITTI_ROOT, NUSCENES_ROOT, FIG_DIR, velo, label
import numpy as np, time, pypatchworkpp, fastae as F
D=0.4; labels=np.round(np.arange(-2.6,0.62,0.04),3)
cfg=[('TV','TV',0.151),('L-PASSO','LP',0.448),('Hybrid','HY',0.218),('Slope-tol','LS',0.377)]
rows=[]
for fid in range(6):
    pts=np.fromfile(velo(0,fid),dtype=np.float32).reshape(-1,4)[:,:3].astype(float)
    pw=pypatchworkpp.patchworkpp(pypatchworkpp.Parameters()); pw.estimateGround(pts)
    gpw=np.zeros(len(pts),bool); gpw[pw.getGroundIndices()]=True
    t=time.time(); U,cnt,m,cell,n=F.grid_unary(pts,labels,D,40.0); tU=time.time()-t; rho=(cnt>0).mean(); r=np.hypot(pts[:,0],pts[:,1])
    line=f"scan {fid} rho={rho:.3f}"; save={}
    for name,kind,lam0 in cfg:
        lam=rho*lam0; t=time.time(); lab,e=F.alpha_expansion(labels,U,lam,D,F.make_psiJ(kind),cycles=4); tt=time.time()-t+tU
        u=labels[lab]; s=pts[m,2]-u.reshape(-1)[cell]; g=(s>=-0.10)&(s<=0.12+0.001*r[m])
        ag=(g==gpw[m]).mean(); rows.append((fid,name,g.mean(),ag,tt)); save[name]=u
        line+=f" | {name}: agree {100*ag:.1f}% ({tt:.1f}s)"
    print(line,flush=True); np.savez_compressed(f'cal_{fid}.npz',**save)
import collections
print("\nmean over 6 scans:")
for name,_,_ in cfg:
    a=np.array([(r[2],r[3],r[4]) for r in rows if r[1]==name]); print(f"  {name:10s} ground {100*a[:,0].mean():.1f}% agree {100*a[:,1].mean():.2f}% (min {100*a[:,1].min():.2f}%) time {a[:,2].mean():.1f}s")
