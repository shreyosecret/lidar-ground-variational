import sys, pathlib as _pl
_r = next(p for p in _pl.Path(__file__).resolve().parents if (p / 'groundseg').is_dir()); sys.path.insert(0, str(_r / 'groundseg'))
from paths import SEMKITTI_ROOT, NUSCENES_ROOT, FIG_DIR, velo, label
import numpy as np, networkx as nx, time
D=0.4; W=D*D
def psiJ_factory(kind,tau=0.10,theta=0.5):
    if kind=='TV': return lambda t: np.asarray(t,float)
    if kind=='LP': return lambda t: tau*np.log1p(np.asarray(t,float)/tau)
    if kind=='HY': return lambda t: theta*np.asarray(t,float)+(1-theta)*tau*np.log1p(np.asarray(t,float)/tau)
psiA=lambda t: 0.02*np.log1p(np.asarray(t,float)/0.02)
psiB=lambda t: 0.05*np.log1p(np.asarray(t,float)/0.05)
AL,BE=1.0,9.0
def scene(GX=40,GY=30,noise=0.0,seed=0,h=0.15,H=1.5):
    rng=np.random.default_rng(seed)
    z=np.zeros((GX,GY)); obs=np.ones((GX,GY),bool); truth=np.zeros((GX,GY))
    truth[:,25:]=h                      # 2 m sidewalk strip
    truth[10:21,8:13]=H                 # 4.4 x 2.0 m car on the road
    obs[21:31,8:13]=False               # 4 m shadow
    z=truth+noise*rng.standard_normal(truth.shape)
    return z,obs,truth
def unary(z,obs,labels):
    # U[x,y,k] = data cost of label k at cell
    d=z[...,None]-labels[None,None,:]   # point above surface if d>0
    U=np.where(d>=0,AL*psiA(np.maximum(d,0)),BE*psiB(np.maximum(-d,0)))*W
    U[~obs]=0.0
    return U
def edges(GX,GY):
    E=[]
    for i in range(GX):
        for j in range(GY):
            if i+1<GX: E.append((i,j,i+1,j))
            if j+1<GY: E.append((i,j,i,j+1))
    return E
def energy(lab,labels,U,E,lam,psiJ):
    v=labels[lab]; e=U[np.arange(U.shape[0])[:,None],np.arange(U.shape[1])[None,:],lab].sum()
    for (a,b,c,d) in E: e+=lam*D*psiJ(abs(v[a,b]-v[c,d]))
    return float(e)
def expand(lab,k,labels,U,E,lam,psiJ):
    GX,GY=lab.shape; G=nx.DiGraph(); s,t='s','t'; G.add_node(s); G.add_node(t)
    def addU(p,a):  # cost a*x_p, x_p=1 means switch to k (sink side)
        if a>0: G.add_edge(s,p,capacity=G.get_edge_data(s,p,{'capacity':0})['capacity']+a)
        elif a<0: G.add_edge(p,t,capacity=G.get_edge_data(p,t,{'capacity':0})['capacity']-a)
    const=0.0
    for i in range(GX):
        for j in range(GY):
            G.add_node((i,j))
            if lab[i,j]!=k: addU((i,j),U[i,j,k]-U[i,j,lab[i,j]])
    V=lambda a,b: lam*D*float(psiJ(abs(labels[a]-labels[b])))
    for (a,b,c,d) in E:
        p,q=(a,b),(c,d); lp,lq=lab[a,b],lab[c,d]
        B00=V(lp,lq); B01=V(lp,k); B10=V(k,lq); B11=0.0
        pk=lp==k; qk=lq==k
        if pk and qk: continue
        if pk:   # x_p fixed effectively (switching does nothing); treat p as label k regardless
            addU(q,V(k,k)-V(k,lq)) ; continue
        if qk:
            addU(p,V(k,k)-V(lp,k)); continue
        # E = B00 + (B10-B00) x_p + (B11-B10) x_q + (B01+B10-B00-B11)(1-x_p) x_q
        addU(p,B10-B00); addU(q,B11-B10); C=B01+B10-B00-B11
        if C>1e-15: G.add_edge(p,q,capacity=G.get_edge_data(p,q,{'capacity':0})['capacity']+C)
    _, (S,T)=nx.minimum_cut(G,s,t)
    new=lab.copy()
    for node in T:
        if node!=t: new[node]=k
    return new
def alpha_expansion(labels,U,E,lam,psiJ,init=None,max_cycles=6):
    GX,GY,_=U.shape
    lab=np.argmin(U,2) if init is None else init.copy()
    e=energy(lab,labels,U,E,lam,psiJ)
    for cyc in range(max_cycles):
        improved=False
        for k in range(len(labels)):
            new=expand(lab,k,labels,U,E,lam,psiJ); en=energy(new,labels,U,E,lam,psiJ)
            if en<e-1e-12: lab,e,improved=new,en,True
        if not improved: break
    return lab,e
