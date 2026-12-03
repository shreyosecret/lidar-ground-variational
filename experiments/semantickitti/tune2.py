import sys, pathlib as _pl
_r = next(p for p in _pl.Path(__file__).resolve().parents if (p / 'groundseg').is_dir()); sys.path.insert(0, str(_r / 'groundseg'))
from paths import SEMKITTI_ROOT, NUSCENES_ROOT, FIG_DIR, velo, label
import numpy as np, glob, os, sys, pickle
from tune import run
w,nw=int(sys.argv[1]),int(sys.argv[2]); outf=f'tune2_{w}.pkl'
allf=sorted(f[:-4] for f in glob.glob('train/*.bin'))[::2][w::nw]
res=pickle.load(open(outf,'rb')) if os.path.exists(outf) else {}
for fr in allf:
    k=os.path.basename(fr)
    if k in res: continue
    P=np.fromfile(fr+'.bin',dtype=np.float32).reshape(-1,4)[:,:3].astype(float); sem=np.fromfile(fr+'.label',dtype=np.uint32)&0xFFFF
    d=run(P,sem,[('TV',6),('TV',8),('HY0.75',6),('HY0.75',8)],0.02)
    d.update(run(P,sem,[('TV',4)],0.01)); d.update(run(P,sem,[('TV',4)],0.05))
    res[k]=d; pickle.dump(res,open(outf,'wb'))
