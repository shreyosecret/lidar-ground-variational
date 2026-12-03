import sys, pathlib as _pl
_r = next(p for p in _pl.Path(__file__).resolve().parents if (p / 'groundseg').is_dir()); sys.path.insert(0, str(_r / 'groundseg'))
from paths import SEMKITTI_ROOT, NUSCENES_ROOT, FIG_DIR, velo, label
import numpy as np
def rays(n_az=2048):
    el=np.deg2rad(np.linspace(-24.8,2.0,64)); az=np.linspace(-np.pi,np.pi,n_az,endpoint=False)
    E,A=np.meshgrid(el,az,indexing='ij')
    return np.stack([np.cos(E)*np.cos(A),np.cos(E)*np.sin(A),np.sin(E)],-1).reshape(-1,3)
def hit_plane(o,d,slope,offset):
    # plane z = slope*x + offset ; returns t (inf if none)
    den=d[:,2]-slope*d[:,0]; num=slope*o[0]+offset-o[2]
    with np.errstate(divide='ignore',invalid='ignore'): t=num/den
    t[(t<=1e-6)|~np.isfinite(t)]=np.inf; return t
def hit_box(o,d,lo,hi):
    with np.errstate(divide='ignore',invalid='ignore'):
        t1=(lo-o)/d; t2=(hi-o)/d
    tmin=np.nanmax(np.minimum(t1,t2),1); tmax=np.nanmin(np.maximum(t1,t2),1)
    t=np.where((tmax>=np.maximum(tmin,1e-6)),np.where(tmin>1e-6,tmin,tmax),np.inf); return t
def scene(seed,slope=0.04,curb=0.15,bus=False):
    rng=np.random.default_rng(seed); boxes=[]   # (lo,hi,label) label 0 nonground
    road_half=6.0; side_w=3.0
    def gz(x): return slope*x
    # parked cars both sides
    for side in (-1,1):
        x=-35+rng.uniform(0,6)
        while x<35:
            if rng.random()<0.6:
                L,W,H=4.5,1.8,1.5; yc=side*(road_half-1.2)
                boxes.append((np.array([x,yc-W/2,gz(x+L/2)]),np.array([x+L,yc+W/2,gz(x+L/2)+H])))
            x+=rng.uniform(6,10)
    # moving cars in lanes
    for k in range(rng.integers(2,5)):
        x=rng.uniform(-35,35); 
        if abs(x)<6: continue
        yc=rng.choice([-1.8,1.8]); boxes.append((np.array([x,yc-0.9,gz(x+2.25)]),np.array([x+4.5,yc+0.9,gz(x+2.25)+1.5])))
    if bus:
        x=rng.choice([8.0,-20.0]); yc=-1.8
        boxes.append((np.array([x,yc-1.25,gz(x+6)]),np.array([x+12,yc+1.25,gz(x+6)+3.2])))
    # poles on sidewalks
    for side in (-1,1):
        for x in np.arange(-35,35,rng.uniform(12,18)):
            yc=side*(road_half+0.6); boxes.append((np.array([x,yc-0.15,gz(x)+curb]),np.array([x+0.3,yc+0.15,gz(x)+curb+4.0])))
    # building walls with gaps
    walls=[]
    for side in (-1,1):
        x=-60
        while x<60:
            L=rng.uniform(8,25); yw=side*(road_half+side_w)
            walls.append((np.array([x,min(yw,yw+side*0.5),-5]),np.array([x+L,max(yw,yw+side*0.5),12])))
            x+=L+rng.uniform(3,8)
    return dict(slope=slope,curb=curb,boxes=boxes,walls=walls,road_half=road_half,side_w=side_w)
def scan(sc,seed,sensor_h=1.73,noise=0.02,drop=0.05,maxr=80.0):
    rng=np.random.default_rng(seed+1000); d=rays(); o=np.array([0.0,0.0,sensor_h])
    s,c,rh=sc['slope'],sc['curb'],sc['road_half']
    T=np.full(len(d),np.inf); lab=np.zeros(len(d),np.int8)  # 1 ground
    t=hit_plane(o,d,s,0.0); y=o[1]+t*d[:,1]; t[np.abs(y)>=rh]=np.inf
    upd=t<T; T[upd]=t[upd]; lab[upd]=1
    t=hit_plane(o,d,s,c); y=o[1]+t*d[:,1]; t[np.abs(y)<rh]=np.inf
    upd=t<T; T[upd]=t[upd]; lab[upd]=1
    for sgn in (-1,1):    # curb faces y=sgn*rh between road and sidewalk heights
        with np.errstate(divide='ignore',invalid='ignore'): t=(sgn*rh-o[1])/d[:,1]
        t[(t<=1e-6)|~np.isfinite(t)]=np.inf; x=o[0]+t*d[:,0]; z=o[2]+t*d[:,2]
        ok=(z>=s*x)&(z<=s*x+c); t[~ok]=np.inf; upd=t<T; T[upd]=t[upd]; lab[upd]=1
    for lo,hi in sc['boxes']+sc['walls']:
        t=hit_box(o,d,lo,hi); upd=t<T; T[upd]=t[upd]; lab[upd]=0
    keep=np.isfinite(T)&(T<maxr)&(rng.random(len(d))>drop)
    T=T[keep]+noise*rng.standard_normal(keep.sum()); P=o+T[:,None]*d[keep]
    P[:,2]-=sensor_h                      # sensor frame (KITTI-like)
    return P,lab[keep].astype(bool)
