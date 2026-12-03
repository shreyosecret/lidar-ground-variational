import sys, pathlib as _pl
_r = next(p for p in _pl.Path(__file__).resolve().parents if (p / 'groundseg').is_dir()); sys.path.insert(0, str(_r / 'groundseg'))
from paths import SEMKITTI_ROOT, NUSCENES_ROOT, FIG_DIR, velo, label
import numpy as np
from multilevel import *
from noisy2d import labels
cfgs=[('TV',psiJ_factory('TV'),0.151),('L-PASSO 10cm',psiJ_factory('LP'),0.448),('Hybrid 0.5',psiJ_factory('HY'),0.218)]
rows=[]
for name,kind,lam0 in cfgs:
    for mult in [0.5,1,2]:
        lam=lam0*mult; acc=[]
        for seed in range(3):
            z,obs,truth=scene(noise=0.02,seed=seed); E=edges(*z.shape); U=unary(z,obs,labels)
            lab,e=alpha_expansion(labels,U,E,lam,kind,max_cycles=5); u=labels[lab]
            s=z-u; pred=(s>=-0.06)&(s<=0.10)&obs
            g=(truth<1)&obs; c=(truth>1)&obs
            tp=(pred&g).sum(); fp=(pred&c).sum(); fn=(~pred&g).sum(); f1=2*tp/(2*tp+fp+fn)
            band=u[:,23:27]; ramp=((band>0.03)&(band<0.10)).sum()/u.shape[0]
            jmp=np.abs(u[:,25]-u[:,24])            # single-edge curb jump per column
            road=u[25:,0:6]; spur=(np.abs(np.diff(road,axis=0))>0).sum()+(np.abs(np.diff(road,axis=1))>0).sum()
            acc.append((f1,ramp,np.mean(jmp),spur,(u[10:21,8:13]>0.5).mean()))
        m=np.mean(acc,0); rows.append((name,mult,lam,*m))
        print(f"{name:13s} lam x{mult:<3} F1 {m[0]:.4f} ramp/col {m[1]:.2f} single-edge curb jump {100*m[2]:.1f} cm spurious {m[3]:.1f} car climbed {100*m[4]:.0f}%",flush=True)
np.save('sweep.npy',np.array([r[1:] for r in rows]))
