import sys, pathlib as _pl
_r = next(p for p in _pl.Path(__file__).resolve().parents if (p / 'groundseg').is_dir()); sys.path.insert(0, str(_r / 'groundseg'))
from paths import SEMKITTI_ROOT, NUSCENES_ROOT, FIG_DIR, velo, label
import numpy as np, json, pickle, pypatchworkpp
exec(open(_pl.Path(__file__).with_name('eval_nus.py')).read().split("items.sort()")[0]+"items.sort()")
out={}
for idx,(scene,ts,pf,lf) in enumerate(items):
    P5=np.fromfile(R+pf,dtype=np.float32).reshape(-1,5).astype(np.float64); P=P5[:,:3]
    sem=np.fromfile(R+lf,dtype=np.uint8).astype(int); gt=np.isin(sem,list(GROUND))
    w=(np.abs(P[:,0])<HALF)&(np.abs(P[:,1])<HALF)&(sem!=0)&(sem!=31); nv=w&(sem!=30)
    n=int(2*HALF/D); ix=np.clip(((P[:,0]+HALF)/D).astype(int),0,n-1); iy=np.clip(((P[:,1]+HALF)/D).astype(int),0,n-1)
    Rm=np.zeros((n,n),bool); Sm=np.zeros((n,n),bool); rr=np.isin(sem,list(ROADS))&w; ss=np.isin(sem,list(SIDES))&w
    Rm[ix[rr],iy[rr]]=True; Sm[ix[ss],iy[ss]]=True; st=np.ones((5,5),bool); cz=w&(ndimage.binary_dilation(Rm,st)&ndimage.binary_dilation(Sm,st))[ix,iy]
    pr=pypatchworkpp.Parameters(); pr.sensor_height=1.84
    pw=pypatchworkpp.patchworkpp(pr); pw.estimateGround(np.c_[P,P5[:,3]/255.0]); g=np.zeros(len(P),bool); g[pw.getGroundIndices()]=True
    out[idx]=(*prf(g[w],gt[w]),prf(g[nv],gt[nv])[2],prf(g[cz],gt[cz])[2])
pickle.dump(out,open('nus_pwh.pkl','wb'))
