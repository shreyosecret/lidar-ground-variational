import sys, pathlib as _pl
_r = next(p for p in _pl.Path(__file__).resolve().parents if (p / 'groundseg').is_dir()); sys.path.insert(0, str(_r / 'groundseg'))
from paths import SEMKITTI_ROOT, NUSCENES_ROOT, FIG_DIR, velo, label
import numpy as np, glob, os, sys, pickle, pypatchworkpp, fastae as F
from scipy import ndimage
D=0.4; HALF=40.0; labels=np.round(np.arange(-2.6,0.62,0.04),3)
GROUND={40,44,48,49,60,72}; ROADS={40,44,60}; SIDES={48,49,72}
def prf(p,t):
    tp=(p&t).sum(); fp=(p&~t).sum(); fn=(~p&t).sum(); return tp/max(tp+fp,1),tp/max(tp+fn,1),2*tp/max(2*tp+fp+fn,1)
w_,nw=int(sys.argv[1]),int(sys.argv[2]); outf=f'untuned_{w_}.pkl'
frames=sorted(f[:-4] for f in glob.glob('train/*.bin'))[1::2][w_::nw]
res=pickle.load(open(outf,'rb')) if os.path.exists(outf) else {}
for fr in frames:
    k=os.path.basename(fr)
    if k in res: continue
    P4=np.fromfile(fr+'.bin',dtype=np.float32).reshape(-1,4).astype(np.float64); P=P4[:,:3]
    sem=np.fromfile(fr+'.label',dtype=np.uint32)&0xFFFF; gt=np.isin(sem,list(GROUND))
    w=(np.abs(P[:,0])<HALF)&(np.abs(P[:,1])<HALF)&(sem>1); nv=w&(sem!=70); r=np.hypot(P[:,0],P[:,1])
    n=int(2*HALF/D); ix=np.clip(((P[:,0]+HALF)/D).astype(int),0,n-1); iy=np.clip(((P[:,1]+HALF)/D).astype(int),0,n-1)
    Rm=np.zeros((n,n),bool); Sm=np.zeros((n,n),bool); rr=np.isin(sem,list(ROADS))&w; ss=np.isin(sem,list(SIDES))&w
    Rm[ix[rr],iy[rr]]=True; Sm[ix[ss],iy[ss]]=True; st=np.ones((5,5),bool); cz=w&(ndimage.binary_dilation(Rm,st)&ndimage.binary_dilation(Sm,st))[ix,iy]
    pw=pypatchworkpp.patchworkpp(pypatchworkpp.Parameters()); pw.estimateGround(P4); gpw=np.zeros(len(P),bool); gpw[pw.getGroundIndices()]=True
    preds={'PW++':gpw}
    for name,a,eps,mult in [('primary',None,0.0,4),('floor',0.6,0.1,2)]:
        U,cnt,m,cell,nn=F.grid_unary(P,labels,D,HALF,kappa=0.02,a_mcp=a,eps=eps); rho=(cnt>0).mean()
        lab,_=F.alpha_expansion(labels,U,rho*0.151*mult,D,F.make_psiJ('TV'),cycles=4); uu=labels[lab]
        band=lambda s_: (s_>=-0.10)&(s_<=0.12+0.001*r[m]); ok=band(P[m,2]-uu.reshape(-1)[cell]); ci,cj=cell//nn,cell%nn
        for di,dj in [(1,0),(-1,0),(0,1),(0,-1)]: ok|=band(P[m,2]-uu[np.clip(ci+di,0,nn-1),np.clip(cj+dj,0,nn-1)])
        g=np.zeros(len(P),bool); g[np.where(m)[0]]=ok; preds[name]=g
    res[k]={nm:(*prf(g[w],gt[w]),prf(g[nv],gt[nv])[2],prf(g[cz],gt[cz])[2]) for nm,g in preds.items()}
    pickle.dump(res,open(outf,'wb'))
