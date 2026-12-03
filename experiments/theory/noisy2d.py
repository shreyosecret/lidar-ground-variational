import sys, pathlib as _pl
_r = next(p for p in _pl.Path(__file__).resolve().parents if (p / 'groundseg').is_dir()); sys.path.insert(0, str(_r / 'groundseg'))
from paths import SEMKITTI_ROOT, NUSCENES_ROOT, FIG_DIR, velo, label
import numpy as np, time, sys
from multilevel import *
labels=np.r_[np.round(np.arange(-0.08,0.33,0.02),3),np.round(np.arange(1.40,1.61,0.02),3)]
if __name__=="__main__":
    cfgs=[('TV',psiJ_factory('TV'),0.151),('L-PASSO 10cm',psiJ_factory('LP'),0.448),('Hybrid 0.5',psiJ_factory('HY'),0.218)]
    res={n:[] for n,_,_ in cfgs}
    seeds=int(sys.argv[1]) if len(sys.argv)>1 else 4
    for seed in range(seeds):
        z,obs,truth=scene(noise=0.02,seed=seed); E=edges(*z.shape); U=unary(z,obs,labels)
        isground=(truth<1)&obs; iscar=(truth>1)&obs
        for name,kind,lam in cfgs:
            lab,e=alpha_expansion(labels,U,E,lam,kind,max_cycles=5); u=labels[lab]
            eps=0.06; pred=(np.abs(z-u)<=eps)&obs
            tp=(pred&isground).sum(); fp=(pred&iscar).sum(); fn=(~pred&isground).sum()
            prec=tp/(tp+fp); rec=tp/(tp+fn); f1=2*prec*rec/(prec+rec)
            band=u[:,23:27]; ramp=((band>0.03)&(band<0.12)).sum()/u.shape[0]   # ramp cells per column at curb
            curb=np.median(u[:,26:30])-np.median(u[:,18:23])
            road=u[25:,0:6]; spur=(np.abs(np.diff(road,axis=0))>0).sum()+(np.abs(np.diff(road,axis=1))>0).sum()
            carcells=(u[10:21,8:13]>0.5).mean()
            res[name].append((f1,ramp,curb,spur,carcells))
    for name in res:
        a=np.array(res[name]); m=a.mean(0)
        print(f"{name:13s} ground F1 {m[0]:.4f} | ramp cells/column at curb {m[1]:.2f} | curb height {100*m[2]:.1f} cm (true 15) | spurious jumps in a 15x6 flat road patch {m[3]:.1f} | car cells climbed {100*m[4]:.0f}%")
