import sys, pathlib as _pl
_r = next(p for p in _pl.Path(__file__).resolve().parents if (p / 'groundseg').is_dir()); sys.path.insert(0, str(_r / 'groundseg'))
from paths import SEMKITTI_ROOT, NUSCENES_ROOT, FIG_DIR, velo, label
import numpy as np, networkx as nx
from multilevel import *
from layered import interp_slopes
INF=1e9
def nested_LB(z,obs,levels,lam,psiJ,return_u=False):
    levels=np.array(sorted(levels)); Dset={abs(a-b) for a in levels for b in levels if a!=b}
    K=[0.0]+sorted(Dset); gA,gB,gJ=interp_slopes(psiA,K),interp_slopes(psiB,K),interp_slopes(psiJ,K)
    lo,hi=levels[0],levels[-1]; bps={lo,hi}|{lo+k for k in K}
    for zz in levels:
        for k in K: bps|={zz+k,zz-k}
    bps=[b for b in sorted(bps) if lo<=b<=hi]
    ivs=[(a,b) for a,b in zip(bps[:-1],bps[1:]) if b-a>1e-12]
    GX,GY=z.shape; E=edges(GX,GY); G=nx.DiGraph(); G.add_node('s'); G.add_node('t')
    for li,(a,b) in enumerate(ivs):
        t=0.5*(a+b); L=b-a; c=lam*D*float(gJ(t-lo))*L
        for i in range(GX):
            for j in range(GY):
                n=(i,j,li); G.add_node(n)
                if obs[i,j]:
                    zz=z[i,j]
                    if zz<=t: G.add_edge(n,'t',capacity=BE*W*float(gB(t-zz))*L)
                    else:     G.add_edge('s',n,capacity=AL*W*float(gA(zz-t))*L)
                if li>0: G.add_edge(n,(i,j,li-1),capacity=INF)   # nesting: above t' implies above t<t'
        for (p,q,r,s_) in E:
            G.add_edge((p,q,li),(r,s_,li),capacity=c); G.add_edge((r,s_,li),(p,q,li),capacity=c)
    val,(S,_)=nx.minimum_cut(G,'s','t')
    if not return_u: return val
    u=np.full((GX,GY),lo)
    for n in S:
        if n!='s': u[n[0],n[1]]=max(u[n[0],n[1]],ivs[n[2]][1])
    return val,u
if __name__=="__main__":
    import time
    z,obs,truth=scene(); levels=np.array([0.0,0.15,1.5]); E=edges(*z.shape)
    ground=np.where(truth>1,0.0,truth)
    for name,kind,lam in [('L-PASSO 10cm',psiJ_factory('LP'),0.45),('TV',psiJ_factory('TV'),0.15),('Hybrid 0.5',psiJ_factory('HY'),0.30)]:
        U=unary(z,obs,levels); Eg=energy(np.searchsorted(levels,ground),levels,U,E,lam,kind)
        t0=time.time(); LB,u=nested_LB(z,obs,levels,lam,kind,True)
        print(f"{name:13s} E(target)={Eg:.6f} nested LB={LB:.6f} gap={Eg-LB:.1e} relaxation minimizer==target: {np.allclose(u,ground)} ({time.time()-t0:.0f}s)")
