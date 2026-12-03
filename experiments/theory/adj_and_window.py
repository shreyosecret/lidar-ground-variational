import sys, pathlib as _pl
_r = next(p for p in _pl.Path(__file__).resolve().parents if (p / 'groundseg').is_dir()); sys.path.insert(0, str(_r / 'groundseg'))
from paths import SEMKITTI_ROOT, NUSCENES_ROOT, FIG_DIR, velo, label
import numpy as np
from multilevel import *
from nested import nested_LB
from twod import mincut, grid_edges
# 1) car parked against the curb (touching the sidewalk), shadow behind
def scene_adj():
    GX,GY=40,30; truth=np.zeros((GX,GY)); obs=np.ones((GX,GY),bool)
    truth[:,25:]=0.15; truth[10:21,20:25]=1.5; obs[21:31,20:25]=False
    return truth.copy(),obs,truth
z,obs,truth=scene_adj(); levels=np.array([0.0,0.15,1.5]); E=edges(*z.shape); ground=np.where(truth>1,0.0,truth)
for name,kind,lam in [('L-PASSO 10cm',psiJ_factory('LP'),0.45),('TV',psiJ_factory('TV'),0.15),('Hybrid 0.5',psiJ_factory('HY'),0.30)]:
    U=unary(z,obs,levels); Eg=energy(np.searchsorted(levels,ground),levels,U,E,lam,kind)
    lab,Eae=alpha_expansion(levels,U,E,lam,kind); LB,u=nested_LB(z,obs,levels,lam,kind,True)
    print(f"[car at curb] {name:13s} E(target)={Eg:.6f} E(alpha)={Eae:.6f} LB={LB:.6f} certified={abs(Eg-LB)<1e-9} alpha==target={np.allclose(levels[lab],ground)}")
# 2) hybrid window with the two-level scenes
from scenes import sidewalk_scene, car_scene, bisect
def reduce_gen(low,high,cells,Eg,h,psiJ,lam):
    wS={x:BE*float(psiB(h))*low[x] for x in low}; wT={x:AL*float(psiA(h))*high[x] for x in high}
    return mincut(cells,Eg,wS,wT,lam*D*float(psiJ(h)))
hy=psiJ_factory('HY')
def kept(l):
    c,Eg,lo,hi,R=sidewalk_scene(5); S,_=reduce_gen(lo,hi,c,Eg,0.15,hy,l); return S==R
def under(l):
    c,Eg,lo,hi=car_scene(); S,_=reduce_gen(lo,hi,c,Eg,1.5,hy,l); return len(S)==0
ls=bisect(kept,1e-4,1e3,True); lc=bisect(lambda l: not under(l),1e-4,1e3,True)
print(f"hybrid window: keep sidewalk if lam<{ls:.3f}, pass under car if lam>{lc:.3f}, ratio {ls/lc:.2f}, geometric-mean lam {np.sqrt(ls*lc):.3f}")
