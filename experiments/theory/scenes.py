import sys, pathlib as _pl
_r = next(p for p in _pl.Path(__file__).resolve().parents if (p / 'groundseg').is_dir()); sys.path.insert(0, str(_r / 'groundseg'))
from paths import SEMKITTI_ROOT, NUSCENES_ROOT, FIG_DIR, velo, label
import numpy as np
from twod import grid_edges, reduce
D=0.4; w=D*D
def sidewalk_scene(W,L=60,H=30):
    cells=[(i,j) for i in range(L) for j in range(H)]; E=grid_edges(L,H)
    high={x:w for x in cells if x[1]>=H-W}; low={x:w for x in cells if x[1]<H-W}
    return cells,E,low,high,set(high)
def car_scene(Lx=11,Ly=5,shadow=10,GX=50,GY=40):
    cells=[(i,j) for i in range(GX) for j in range(GY)]; E=grid_edges(GX,GY)
    x0,y0=20,(GY-Ly)//2
    car={(i,j) for i in range(x0,x0+Lx) for j in range(y0,y0+Ly)}
    sh={(i,j) for i in range(x0+Lx,x0+Lx+shadow) for j in range(y0,y0+Ly)}
    high={x:w for x in car}; low={x:w for x in cells if x not in car and x not in sh}
    return cells,E,low,high
def kept(W,P,lam):
    c,E,lo,hi,R=sidewalk_scene(W); S,_=reduce(lo,hi,c,E,0.15,lam=lam,D=D,**P); return S==R
def under(P,lam,**kw):
    c,E,lo,hi=car_scene(**kw); S,_=reduce(lo,hi,c,E,1.5,lam=lam,D=D,**P); return len(S)==0
def bisect(f,lo,hi,want_true_at_low,it=40):
    for _ in range(it):
        m=np.sqrt(lo*hi)
        if f(m)==want_true_at_low: lo=m
        else: hi=m
    return np.sqrt(lo*hi)
configs={'TV jumps, linear data':dict(tJ=None,tA=None,tB=None),
         'L-PASSO 10cm, linear data':dict(tJ=0.10,tA=None,tB=None),
         'L-PASSO 10cm, log data 2cm':dict(tJ=0.10,tA=0.02,tB=0.05),
         'TV jumps, log data 2cm':dict(tJ=None,tA=0.02,tB=0.05)}
for name,p in configs.items():
    P=dict(al=1.0,be=9.0,**p)
    lam_sw=bisect(lambda l:kept(5,P,l),1e-4,1e3,True)      # largest lambda keeping 2 m sidewalk
    lam_car=bisect(lambda l:not under(P,l),1e-4,1e3,True)  # smallest lambda passing under car
    print(f"{name:28s} keep 2m sidewalk if lam<{lam_sw:.4f}; pass under car if lam>{lam_car:.4f}; window ratio {lam_sw/lam_car:.2f}")
