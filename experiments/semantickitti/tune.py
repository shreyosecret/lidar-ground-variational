import sys, pathlib as _pl
_r = next(p for p in _pl.Path(__file__).resolve().parents if (p / 'groundseg').is_dir()); sys.path.insert(0, str(_r / 'groundseg'))
from paths import SEMKITTI_ROOT, NUSCENES_ROOT, FIG_DIR, velo, label
import numpy as np, glob, os, sys, pickle, fastae as F
D=0.4; HALF=40.0; labels=np.round(np.arange(-2.6,0.62,0.04),3)
GROUND={40,44,48,49,60,72}
def f1(p,t): tp=(p&t).sum(); return 2*tp/max(2*tp+(p&~t).sum()+(~p&t).sum(),1)
def hy(theta,tau=0.10): return lambda t: theta*np.asarray(t,float)+(1-theta)*tau*np.log1p(np.asarray(t,float)/tau)
LAM0={'TV':0.151,'LP':0.448,'HY0.25':0.287,'HY0.5':0.218,'HY0.75':0.178}
PEN={'TV':F.make_psiJ('TV'),'LP':F.make_psiJ('LP'),'HY0.25':hy(0.25),'HY0.5':hy(0.5),'HY0.75':hy(0.75)}
def run(P,sem,configs,kappa=0.02):
    gt=np.isin(sem,list(GROUND)); w=(np.abs(P[:,0])<HALF)&(np.abs(P[:,1])<HALF)&(sem>1); r=np.hypot(P[:,0],P[:,1])
    U,cnt,m,cell,nn=F.grid_unary(P,labels,D,HALF,kappa=kappa); rho=(cnt>0).mean(); out={}
    for pen,mult in configs:
        lab,_=F.alpha_expansion(labels,U,rho*LAM0[pen]*mult,D,PEN[pen],cycles=4); uu=labels[lab]
        band=lambda s_: (s_>=-0.10)&(s_<=0.12+0.001*r[m]); ok=band(P[m,2]-uu.reshape(-1)[cell]); ci,cj=cell//nn,cell%nn
        for di,dj in [(1,0),(-1,0),(0,1),(0,-1)]: ok|=band(P[m,2]-uu[np.clip(ci+di,0,nn-1),np.clip(cj+dj,0,nn-1)])
        g=np.zeros(len(P),bool); g[np.where(m)[0]]=ok; out[(pen,mult,kappa)]=f1(g[w],gt[w])
    return out
if __name__=="__main__":
    stage=sys.argv[1]; a,b=int(sys.argv[2]),int(sys.argv[3]); outf=f'tune_{stage}_{a}.pkl'
    allf=sorted(f[:-4] for f in glob.glob('train/*.bin'))[::2]
    frames=allf[a::b]   # worker a of b, interleaved over the tuning set
    if stage=='grid': configs=[(p,m) for p in ['TV','HY0.25','HY0.5','HY0.75','LP'] for m in [1,2,4]]; kap=[0.02]
    else: configs=[tuple(x) for x in eval(sys.argv[4])]; kap=[0.01,0.05]
    res=pickle.load(open(outf,'rb')) if os.path.exists(outf) else {}
    done=set()
    for g in glob.glob(f'tune_{stage}_*.pkl'): done|=set(pickle.load(open(g,'rb')).keys())
    for fr in frames:
        if os.path.basename(fr) in done: continue
        P=np.fromfile(fr+'.bin',dtype=np.float32).reshape(-1,4)[:,:3].astype(float); sem=np.fromfile(fr+'.label',dtype=np.uint32)&0xFFFF
        for k in kap: res.setdefault(os.path.basename(fr),{}).update(run(P,sem,configs,k))
        pickle.dump(res,open(outf,'wb'))
    print(len(res),'frames done')
