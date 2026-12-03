import sys, pathlib as _pl
_r = next(p for p in _pl.Path(__file__).resolve().parents if (p / 'groundseg').is_dir()); sys.path.insert(0, str(_r / 'groundseg'))
from paths import SEMKITTI_ROOT, NUSCENES_ROOT, FIG_DIR, velo, label
import numpy as np, glob, os, sys, pickle, json
from scipy import ndimage
from csf_tune import csf
res,thr,rig=float(sys.argv[3]),float(sys.argv[4]),int(sys.argv[5]); which=sys.argv[6]
w_,nw=int(sys.argv[1]),int(sys.argv[2]); D=0.4; HALF=40.0
def prf(p,t):
    tp=(p&t).sum(); fp=(p&~t).sum(); fn=(~p&t).sum(); return tp/max(tp+fp,1),tp/max(tp+fn,1),2*tp/max(2*tp+fp+fn,1)
def metrics(P,sem,G,ROADS,SIDES,excl,veg,g):
    gt=np.isin(sem,list(G)); w=(np.abs(P[:,0])<HALF)&(np.abs(P[:,1])<HALF)&~np.isin(sem,list(excl)); nv=w&(sem!=veg)
    n=int(2*HALF/D); ix=np.clip(((P[:,0]+HALF)/D).astype(int),0,n-1); iy=np.clip(((P[:,1]+HALF)/D).astype(int),0,n-1)
    Rm=np.zeros((n,n),bool); Sm=np.zeros((n,n),bool); rr=np.isin(sem,list(ROADS))&w; ss=np.isin(sem,list(SIDES))&w
    Rm[ix[rr],iy[rr]]=True; Sm[ix[ss],iy[ss]]=True; st=np.ones((5,5),bool); cz=w&(ndimage.binary_dilation(Rm,st)&ndimage.binary_dilation(Sm,st))[ix,iy]
    return (*prf(g[w],gt[w]),prf(g[nv],gt[nv])[2],prf(g[cz],gt[cz])[2])
outf=f'csfeval_{which}_{w_}.pkl'; out=pickle.load(open(outf,'rb')) if os.path.exists(outf) else {}
if which=='seq08':
    for fid in sorted(int(os.path.basename(f)[:6]) for f in glob.glob('seq08/velodyne/*.bin'))[w_::nw]:
        if fid in out: continue
        P=np.fromfile(f'seq08/velodyne/{fid:06d}.bin',dtype=np.float32).reshape(-1,4)[:,:3].astype(float)
        sem=(np.fromfile(f'seq08/labels/{fid:06d}.label',dtype=np.uint32)&0xFFFF).astype(int)
        out[fid]=metrics(P,sem,{40,44,48,49,60,72},{40,44,60},{48,49,72},{0,1},70,csf(P,res,thr,rig)); pickle.dump(out,open(outf,'wb'))
else:
    R=NUSCENES_ROOT
    sd={x['token']:x for x in json.load(open(R+'v1.0-mini/sample_data.json'))}; smp={x['token']:x for x in json.load(open(R+'v1.0-mini/sample.json'))}
    scn={x['token']:x['name'] for x in json.load(open(R+'v1.0-mini/scene.json'))}
    items=sorted((scn[smp[sd[l['sample_data_token']]['sample_token']]['scene_token']],sd[l['sample_data_token']]['timestamp'],sd[l['sample_data_token']]['filename'],l['filename']) for l in json.load(open(R+'v1.0-mini/lidarseg.json')))
    for idx,(scene,ts,pf,lf) in enumerate(items):
        if idx%nw!=w_ or idx in out: continue
        P=np.fromfile(R+pf,dtype=np.float32).reshape(-1,5)[:,:3].astype(np.float64); sem=np.fromfile(R+lf,dtype=np.uint8).astype(int)
        out[idx]=metrics(P,sem,{24,25,26,27},{24},{25,26,27},{0,31},30,csf(P,res,thr,rig)); pickle.dump(out,open(outf,'wb'))
