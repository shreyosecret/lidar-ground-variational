import numpy as np, maxflow, time
AL,BE=1.0,9.0
def psi(t,tau): return t if tau is None else tau*np.log1p(t/tau)
def make_psiJ(kind,tau=0.10,theta=0.5):
    if kind=='TV': return lambda t: np.asarray(t,float)
    if kind=='LP': return lambda t: tau*np.log1p(np.asarray(t,float)/tau)
    if kind=='LS':   # slope-tolerant L-PASSO: linear up to c, log beyond
        c=0.04
        return lambda t: np.minimum(np.asarray(t,float),c)+tau*np.log1p(np.maximum(np.asarray(t,float)-c,0)/tau)
    if kind=='HY': return lambda t: theta*np.asarray(t,float)+(1-theta)*tau*np.log1p(np.asarray(t,float)/tau)
def lmcp(t,tau,a):
    t=np.minimum(np.asarray(t,float),a); return tau*np.log1p(t/tau)*(1+tau/a)-tau*t/a
def grid_unary(pts,labels,D=0.4,half=40.0,kappa=0.02,tauc=0.05,a_mcp=None,eps=0.0):
    x,y,z=pts[:,0],pts[:,1],pts[:,2]
    m=(np.abs(x)<half)&(np.abs(y)<half)
    n=int(round(2*half/D)); ix=((x[m]+half)/D).astype(int); iy=((y[m]+half)/D).astype(int)
    cell=ix*n+iy; cnt=np.bincount(cell,minlength=n*n).astype(float)
    w=(D*D)/cnt[cell]
    U=np.zeros((n*n,len(labels)))
    for k,l in enumerate(labels):
        d=z[m]-l; up=psi(np.maximum(d,0),kappa) if a_mcp is None else lmcp(np.maximum(d,0),kappa,a_mcp)+eps*psi(np.maximum(d,0),kappa)
        c=np.where(d>=0,AL*up,BE*psi(np.maximum(-d,0),tauc))*w
        U[:,k]=np.bincount(cell,weights=c,minlength=n*n)
    return U.reshape(n,n,len(labels)),cnt.reshape(n,n),m,cell,n
def energy(lab,labels,U,lam,D,psiJ):
    v=labels[lab]
    e=np.take_along_axis(U,lab[...,None],2).sum()
    e+=lam*D*(psiJ(np.abs(v[1:,:]-v[:-1,:])).sum()+psiJ(np.abs(v[:,1:]-v[:,:-1])).sum())
    return float(e)
def expand(lab,k,labels,U,lam,D,psiJ):
    sh=lab.shape; v=labels[lab]; lk=labels[k]
    V=lambda a,b: lam*D*psiJ(np.abs(a-b))
    src=np.zeros(sh); snk=np.zeros(sh)
    def addU(mask,a):   # cost a*x (x=1: switch to k)
        a=np.where(mask,a,0.0); src[...]+=np.maximum(a,0); snk[...]+=np.maximum(-a,0)
    isk=lab==k
    addU(~isk,np.take_along_axis(U,np.full_like(lab,k)[...,None],2)[...,0]-np.take_along_axis(U,lab[...,None],2)[...,0])
    g=maxflow.Graph[float](); ids=g.add_grid_nodes(sh); nx_,ny_=sh
    for axis in (0,1):
        if axis==0: P=(slice(0,nx_-1),slice(None)); Q=(slice(1,nx_),slice(None))
        else: P=(slice(None),slice(0,ny_-1)); Q=(slice(None),slice(1,ny_))
        vp,vq=v[P],v[Q]; pk,qk=isk[P],isk[Q]
        B00=V(vp,vq); B01=V(vp,lk); B10=V(lk,vq)
        both=pk&qk; onlyp=pk&~qk; onlyq=qk&~pk; neither=~pk&~qk
        # onlyp: unary on q: -V(k,lq);  onlyq: unary on p: -V(lp,k)
        aq=np.zeros(sh); ap=np.zeros(sh)
        aq[Q]+=np.where(onlyp,-B10,0.0); ap[P]+=np.where(onlyq,-B01,0.0)
        ap[P]+=np.where(neither,B10-B00,0.0); aq[Q]+=np.where(neither,-B10,0.0)
        addU(np.ones(sh,bool),ap); addU(np.ones(sh,bool),aq)
        C=np.where(neither,np.maximum(B01+B10-B00,0.0),0.0)
        Wfull=np.zeros(sh); Wfull[P]=C
        struct=np.zeros((3,3)); 
        if axis==0: struct[2,1]=1
        else: struct[1,2]=1
        g.add_grid_edges(ids,weights=Wfull,structure=struct,symmetric=False)
    g.add_grid_tedges(ids,src,snk); g.maxflow()
    sw=g.get_grid_segments(ids)          # True = sink side = switch to k
    new=lab.copy(); new[sw&~isk]=k; return new
def alpha_expansion(labels,U,lam,D,psiJ,cycles=4):
    lab=np.argmin(U,2); e=energy(lab,labels,U,lam,D,psiJ)
    for c in range(cycles):
        imp=False
        for k in range(len(labels)):
            new=expand(lab,k,labels,U,lam,D,psiJ); en=energy(new,labels,U,lam,D,psiJ)
            if en<e-1e-12: lab,e,imp=new,en,True
        if not imp: break
    return lab,e
