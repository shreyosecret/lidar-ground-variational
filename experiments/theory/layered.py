import sys, pathlib as _pl
_r = next(p for p in _pl.Path(__file__).resolve().parents if (p / 'groundseg').is_dir()); sys.path.insert(0, str(_r / 'groundseg'))
from paths import SEMKITTI_ROOT, NUSCENES_ROOT, FIG_DIR, velo, label
import numpy as np, networkx as nx
from multilevel import *
def interp_slopes(psi,K):
    K=np.array(sorted(set(K))); v=psi(K)
    sl=np.diff(v)/np.diff(K)
    def gprime(x):
        x=np.asarray(x,float); idx=np.clip(np.searchsorted(K,x,side='right')-1,0,len(sl)-1)
        return np.where(x<K[-1],sl[idx],0.0)
    return gprime
def layered_LB(z,obs,levels,lam,psiJ):
    levels=np.array(sorted(levels)); Dset={abs(a-b) for a in levels for b in levels if a!=b}
    K=[0.0]+sorted(Dset)
    gA,gB,gJ=interp_slopes(psiA,K),interp_slopes(psiB,K),interp_slopes(psiJ,K)
    lo,hi=levels[0],levels[-1]
    bps={lo,hi}|{float(k)+lo for k in K}
    for zz in levels:
        for k in K: bps|={zz+k,zz-k}
    bps=sorted(b for b in bps if lo<=b<=hi)
    GX,GY=z.shape; E=edges(GX,GY); total=0.0; parts=[]
    for a,b in zip(bps[:-1],bps[1:]):
        if b-a<1e-12: continue
        t=0.5*(a+b); G=nx.DiGraph(); G.add_node('s'); G.add_node('t')
        for i in range(GX):
            for j in range(GY):
                G.add_node((i,j))
                if not obs[i,j]: continue
                zz=z[i,j]
                if zz<=t:  G.add_edge((i,j),'t',capacity=BE*W*float(gB(t-zz)))   # cost if cell in S (above t)
                else:      G.add_edge('s',(i,j),capacity=AL*W*float(gA(zz-t)))   # cost if cell not in S
        c=lam*D*float(gJ(t-lo))
        for (p,q,r,s_) in E:
            G.add_edge((p,q),(r,s_),capacity=c); G.add_edge((r,s_),(p,q),capacity=c)
        val,_=nx.minimum_cut(G,'s','t'); total+=val*(b-a); parts.append((a,b,val))
    return total,parts
if __name__=="__main__":
    z,obs,truth=scene()
    levels=np.array([0.0,0.15,1.5]); E=edges(*z.shape)
    for name,kind,lam in [('L-PASSO 10cm',psiJ_factory('LP'),0.45),('TV',psiJ_factory('TV'),0.15),('Hybrid 0.5',psiJ_factory('HY'),0.30)]:
        U=unary(z,obs,levels)
        tl=np.searchsorted(levels,truth)
        Etrue=energy(tl,levels,U,E,lam,kind)
        lab,Eae=alpha_expansion(levels,U,E,lam,kind)
        LB,_=layered_LB(z,obs,levels,lam,kind)
        match=(levels[lab]==truth)[obs].mean()
        print(f"{name:14s} lam={lam}: E(truth)={Etrue:.5f}  E(alpha-exp)={Eae:.5f}  layered LB={LB:.5f}  certified={'yes' if abs(Etrue-LB)<1e-9 else 'no'}  alpha-exp matches truth on {100*match:.1f}% of observed cells")
