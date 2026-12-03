import sys, pathlib as _pl
_r = next(p for p in _pl.Path(__file__).resolve().parents if (p / 'groundseg').is_dir()); sys.path.insert(0, str(_r / 'groundseg'))
from paths import SEMKITTI_ROOT, NUSCENES_ROOT, FIG_DIR, velo, label
import numpy as np, sys; import fastae as F
labels=np.round(np.arange(-2.6,0.62,0.04),3); D=0.4; HALF=8.0
rng=np.random.default_rng(1); out=[]
for s in [0.02,0.05,0.08]:
  for th in [0,30]:
    n=60000; x=rng.uniform(-HALF,HALF,n); y=rng.uniform(-HALF,HALF,n)
    g=-1.8+s*(np.cos(np.radians(th))*x+np.sin(np.radians(th))*y); z=g+rng.normal(0,0.01,n)
    P=np.c_[x,y,z]
    U,cnt,m,cell,nn=F.grid_unary(P,labels,D,HALF,kappa=0.02); rho=(cnt>0).mean()
    m0=np.argmin(U,2)
    row=[s,th]
    for kind,lam0 in [('TV',0.151),('LP',0.448)]:
      for mult in [1,4]:
        lab,_=F.alpha_expansion(labels,U,rho*lam0*mult,D,F.make_psiJ(kind),cycles=4); u=labels[lab]
        jx=np.abs(np.diff(u,axis=0)); jy=np.abs(np.diff(u,axis=1)); mj=max(jx.max(),jy.max())
        dev=np.abs(u-labels[m0]).max()
        # ground labeling: band -10/+12
        uc=u.reshape(-1)[cell]; ok=(z[m]-uc>=-0.10)&(z[m]-uc<=0.12); 
        row+= [kind,mult,round(mj,2),round(dev,2),round(1-ok.mean(),4)]
    out.append(row); print(row,flush=True)
