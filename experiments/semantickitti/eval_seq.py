import sys, pathlib as _pl
_r = next(p for p in _pl.Path(__file__).resolve().parents if (p / 'groundseg').is_dir()); sys.path.insert(0, str(_r / 'groundseg'))
from paths import SEMKITTI_ROOT, NUSCENES_ROOT, FIG_DIR, velo, label
import numpy as np, pypatchworkpp, fastae as F
from scipy import ndimage
import sys,glob,os
LAB=sys.argv[1]; VEL=sys.argv[2]; FRAMES=sorted(int(os.path.basename(f)[:6]) for f in glob.glob(LAB+'/*.label'))
FRAMES=[f for f in FRAMES if f%20==0][int(sys.argv[4]):int(sys.argv[5])]
D=0.4; HALF=40.0; labels=np.round(np.arange(-2.6,0.62,0.04),3)
GROUND={40,44,48,49,60,72}; ROADS={40,44,60}; SIDES={48,49,72}
def prf(p,t):
    tp=(p&t).sum(); fp=(p&~t).sum(); fn=(~p&t).sum()
    return tp/max(tp+fp,1),tp/max(tp+fn,1),2*tp/max(2*tp+fp+fn,1)
cfg=[('TV','TV',0.151),('L-PASSO','LP',0.448),('Hybrid','HY',0.218)]
rows=[]
for fid in FRAMES:
    P4=np.fromfile(f'{VEL}/{fid:06d}.bin',dtype=np.float32).reshape(-1,4).astype(float); P=P4[:,:3]
    sem=np.fromfile(f'{LAB}/{fid:06d}.label',dtype=np.uint32)&0xFFFF
    gt=np.isin(sem,list(GROUND)); valid=(sem>1)                       # drop unlabeled/outlier
    w=(np.abs(P[:,0])<HALF)&(np.abs(P[:,1])<HALF)&valid; noveg=w&(sem!=70)
    # curb zone: points within ~1 m of a grid boundary between road-type and sidewalk/terrain-type cells
    n=int(2*HALF/D); ix=np.clip(((P[:,0]+HALF)/D).astype(int),0,n-1); iy=np.clip(((P[:,1]+HALF)/D).astype(int),0,n-1)
    R=np.zeros((n,n),bool); S=np.zeros((n,n),bool)
    R[ix[np.isin(sem,list(ROADS))&w],iy[np.isin(sem,list(ROADS))&w]]=True; S[ix[np.isin(sem,list(SIDES))&w],iy[np.isin(sem,list(SIDES))&w]]=True
    st=np.ones((5,5),bool); zone=ndimage.binary_dilation(R,st)&ndimage.binary_dilation(S,st)
    cz=w&zone[ix,iy]
    r=np.hypot(P[:,0],P[:,1])
    pw=pypatchworkpp.patchworkpp(pypatchworkpp.Parameters()); pw.estimateGround(P4); gpw=np.zeros(len(P),bool); gpw[pw.getGroundIndices()]=True
    preds={'Patchwork++':gpw}
    U,cnt,m,cell,nn=F.grid_unary(P,labels,D,HALF); rho=(cnt>0).mean()
    for name,kind,lam0 in cfg:
        for mult in ([1,2] if kind=='LP' else [2]):
            lab,_=F.alpha_expansion(labels,U,rho*lam0*mult,D,F.make_psiJ(kind),cycles=4); uu=labels[lab]
            band=lambda s_: (s_>=-0.10)&(s_<=0.12+0.001*r[m]); ok=band(P[m,2]-uu.reshape(-1)[cell]); ci,cj=cell//nn,cell%nn
            for di,dj in [(1,0),(-1,0),(0,1),(0,-1)]: ok|=band(P[m,2]-uu[np.clip(ci+di,0,nn-1),np.clip(cj+dj,0,nn-1)])
            g=np.zeros(len(P),bool); g[np.where(m)[0]]=ok; preds[f'{name} x{mult}']=g
    for k,g in preds.items():
        p,rc,f=prf(g[w],gt[w]); _,_,fnv=prf(g[noveg],gt[noveg]); _,_,fc=prf(g[cz],gt[cz])
        rows.append((fid,k,p,rc,f,fnv,fc,cz.sum()))
    if fid%100==0: print(f"scan {fid}: curb-zone points {cz.sum()}, "+" | ".join(f"{k} F1 {f:.3f}" for (_,k,_,_,f,_,_,_) in rows[-5:]),flush=True)
import pickle; old=pickle.load(open(sys.argv[3],'rb')) if os.path.exists(sys.argv[3]) else []
pickle.dump(old+rows,open(sys.argv[3],'wb'))
print(f"\n{'method':14s} {'P':>6} {'R':>6} {'F1':>6} {'F1 no-veg':>9} {'curb F1':>8}")
for k in ['Patchwork++','TV x2','L-PASSO x1','L-PASSO x2','Hybrid x2']:
    a=np.array([r[2:7] for r in rows if r[1]==k]); print(f"{k:14s} {a[:,0].mean():6.3f} {a[:,1].mean():6.3f} {a[:,2].mean():6.3f} {a[:,3].mean():9.3f} {a[:,4].mean():8.3f}")
