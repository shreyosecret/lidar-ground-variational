import sys, pathlib as _pl
_r = next(p for p in _pl.Path(__file__).resolve().parents if (p / 'groundseg').is_dir()); sys.path.insert(0, str(_r / 'groundseg'))
from paths import SEMKITTI_ROOT, NUSCENES_ROOT, FIG_DIR, velo, label
import numpy as np, glob, os, sys, pickle, CSF, itertools
GROUND={40,44,48,49,60,72}; HALF=40.0
def f1(p,t): tp=(p&t).sum(); return 2*tp/max(2*tp+(p&~t).sum()+(~p&t).sum(),1)
def csf(P,res,thr,rig):
    c=CSF.CSF(); c.params.bSloopSmooth=True; c.params.cloth_resolution=res; c.params.class_threshold=thr; c.params.rigidness=rig
    c.setPointCloud(P); g=CSF.VecInt(); ng=CSF.VecInt(); c.do_filtering(g,ng,exportCloth=False)
    p=np.zeros(len(P),bool); p[np.array(list(g),int)]=True; return p
if __name__=='__main__':
    w_,nw=int(sys.argv[1]),int(sys.argv[2]); outf=f'csftune_{w_}.pkl'
    frames=sorted(f[:-4] for f in glob.glob('train/*.bin'))[::2][w_::nw]
    res_=pickle.load(open(outf,'rb')) if os.path.exists(outf) else {}
    grid=list(itertools.product([1.0,1.5,2.0,3.0],[0.1,0.15,0.2,0.3],[1,2]))
    for fr in frames:
        k=os.path.basename(fr)
        if k in res_: continue
        P=np.fromfile(fr+'.bin',dtype=np.float32).reshape(-1,4)[:,:3].astype(np.float64); sem=np.fromfile(fr+'.label',dtype=np.uint32)&0xFFFF
        gt=np.isin(sem,list(GROUND)); w=(np.abs(P[:,0])<HALF)&(np.abs(P[:,1])<HALF)&(sem>1)
        res_[k]={g:f1(csf(P,*g)[w],gt[w]) for g in grid}; pickle.dump(res_,open(outf,'wb'))
