import sys, pathlib as _pl
_r = next(p for p in _pl.Path(__file__).resolve().parents if (p / 'groundseg').is_dir()); sys.path.insert(0, str(_r / 'groundseg'))
from paths import SEMKITTI_ROOT, NUSCENES_ROOT, FIG_DIR, velo, label
import numpy as np, fastae as F, pypatchworkpp
D=0.4; labels=np.round(np.arange(-2.6,0.62,0.04),3)
pts=np.fromfile(velo(0,0),dtype=np.float32).reshape(-1,4)[:,:3].astype(float)
pw=pypatchworkpp.patchworkpp(pypatchworkpp.Parameters()); pw.estimateGround(pts)
gpw=np.zeros(len(pts),bool); gpw[pw.getGroundIndices()]=True
U,cnt,m,cell,n=F.grid_unary(pts,labels,D,40.0); r=np.hypot(pts[:,0],pts[:,1])
print("occupied cells:",f"{100*(cnt>0).mean():.1f}%")
for kind,lams in [('TV',[0.02,0.05,0.151,0.3]),('LP',[0.03,0.06,0.12,0.224,0.448]),('LS',[0.03,0.06,0.12,0.377]),('HY',[0.03,0.06,0.218])]:
    for lam in lams:
        lab,e=F.alpha_expansion(labels,U,lam,D,F.make_psiJ(kind),cycles=4)
        u=labels[lab].reshape(-1)[cell]; s=pts[m,2]-u; g=(s>=-0.10)&(s<=0.12+0.001*r[m])
        print(f"{kind} lam={lam:<6} ground {100*g.mean():.1f}%  agree with PW++ {100*(g==gpw[m]).mean():.1f}%",flush=True)
