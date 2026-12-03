import sys, pathlib as _pl
_r = next(p for p in _pl.Path(__file__).resolve().parents if (p / 'groundseg').is_dir()); sys.path.insert(0, str(_r / 'groundseg'))
from paths import SEMKITTI_ROOT, NUSCENES_ROOT, FIG_DIR, velo, label
import numpy as np, glob, os, sys, pickle, fastae as F
from tune import GROUND, f1, LAM0, PEN, D, HALF, labels
w,nw=int(sys.argv[1]),int(sys.argv[2]); outf=f'tune5_{w}.pkl'
allf=sorted(f[:-4] for f in glob.glob('train/*.bin'))[::2][w::nw]
res=pickle.load(open(outf,'rb')) if os.path.exists(outf) else {}
for fr in allf:
    k=os.path.basename(fr)
    if k in res: continue
    P=np.fromfile(fr+'.bin',dtype=np.float32).reshape(-1,4)[:,:3].astype(float); sem=np.fromfile(fr+'.label',dtype=np.uint32)&0xFFFF
    gt=np.isin(sem,list(GROUND)); wv=(np.abs(P[:,0])<HALF)&(np.abs(P[:,1])<HALF)&(sem>1); r=np.hypot(P[:,0],P[:,1]); d={}
    for a,eps in [(0.6,0.1),(0.6,0.3)]:
        U,cnt,m,cell,nn=F.grid_unary(P,labels,D,HALF,kappa=0.02,a_mcp=a,eps=eps); rho=(cnt>0).mean()
        for mult in [1,2,4]:
            lab,_=F.alpha_expansion(labels,U,rho*LAM0['TV']*mult,D,PEN['TV'],cycles=4); uu=labels[lab]
            band=lambda s_: (s_>=-0.10)&(s_<=0.12+0.001*r[m]); ok=band(P[m,2]-uu.reshape(-1)[cell]); ci,cj=cell//nn,cell%nn
            for di,dj in [(1,0),(-1,0),(0,1),(0,-1)]: ok|=band(P[m,2]-uu[np.clip(ci+di,0,nn-1),np.clip(cj+dj,0,nn-1)])
            g=np.zeros(len(P),bool); g[np.where(m)[0]]=ok; d[('TV+LMCPfloor',a,eps,mult)]=f1(g[wv],gt[wv])
    res[k]=d; pickle.dump(res,open(outf,'wb'))
