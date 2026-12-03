import sys, pathlib as _pl
_r = next(p for p in _pl.Path(__file__).resolve().parents if (p / 'groundseg').is_dir()); sys.path.insert(0, str(_r / 'groundseg'))
from paths import SEMKITTI_ROOT, NUSCENES_ROOT, FIG_DIR, velo, label
import numpy as np, time, pypatchworkpp, fastae as F, sys
D=0.4; HALF=40.0
labels=np.round(np.arange(-2.6,0.62,0.04),3)
cfg=[('TV','TV',0.151),('L-PASSO','LP',0.448),('Hybrid','HY',0.218),('Slope-tolerant','LS',0.377)]
def run(fid):
    pts=np.fromfile(velo(0,fid),dtype=np.float32).reshape(-1,4)[:,:3].astype(float)
    params=pypatchworkpp.Parameters(); pw=pypatchworkpp.patchworkpp(params)
    t=time.time(); pw.estimateGround(pts); tpw=time.time()-t
    gpw=np.zeros(len(pts),bool); gpw[pw.getGroundIndices()]=True
    t=time.time(); U,cnt,m,cell,n=F.grid_unary(pts,labels,D,HALF); tU=time.time()-t
    out={'pts':pts,'m':m,'gpw':gpw,'tpw':tpw,'cnt':cnt}
    r=np.hypot(pts[:,0],pts[:,1])
    for name,kind,lam in cfg:
        t=time.time(); lab,e=F.alpha_expansion(labels,U,lam,D,F.make_psiJ(kind),cycles=4); tt=time.time()-t+tU
        u=labels[lab].reshape(-1)[cell]; s=pts[m,2]-u
        g=np.zeros(len(pts),bool); g[np.where(m)[0]]=(s>=-0.10)&(s<=0.12+0.001*r[m])
        out[name]=(g,labels[lab],tt)
    return out
if __name__=="__main__":
    res=[]
    for fid in range(6):
        o=run(fid); m=o['m']; gpw=o['gpw'][m]
        line=f"scan {fid}: {m.sum()} pts in 80x80 m | PW++ ground {100*gpw.mean():.1f}% ({1000*o['tpw']:.0f} ms)"
        for name,_,_ in cfg:
            g=o[name][0][m]; agree=(g==gpw).mean(); line+=f" | {name}: ground {100*g.mean():.1f}%, agree {100*agree:.1f}%, {o[name][2]:.1f}s"
        print(line,flush=True)
        np.savez_compressed(f'out_{fid}.npz',pts=o['pts'],m=o['m'],gpw=o['gpw'],**{f'g_{k}':o[k][0] for k,_,_ in cfg},**{f'u_{k}':o[k][1] for k,_,_ in cfg})
