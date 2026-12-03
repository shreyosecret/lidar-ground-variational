import sys, pathlib as _pl
_r = next(p for p in _pl.Path(__file__).resolve().parents if (p / 'groundseg').is_dir()); sys.path.insert(0, str(_r / 'groundseg'))
from paths import SEMKITTI_ROOT, NUSCENES_ROOT, FIG_DIR, velo, label
import pickle,glob,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R={}
for f in glob.glob('tune_grid_*.pkl')+glob.glob('tune2_*.pkl')+glob.glob('tune3_*.pkl')+glob.glob('tune4_*.pkl')+glob.glob('tune5_*.pkl'):
    for fr,d in pickle.load(open(f,'rb')).items():
        for k,v in d.items(): R.setdefault(k,{})[fr]=v
_tun=sorted(f.split('/')[-1][:-4] for f in glob.glob('train/*.bin'))[::2]
C=set(_tun).intersection(*[set(v) for v in R.values() if len(v)>=45])
R={k:{f:v for f,v in d.items() if f in C} for k,d in R.items()}
def curve(fn,mults):
    xs,ys=[],[]
    for m in mults:
        k=fn(m)
        if k in R: xs.append(m); ys.append(np.mean(list(R[k].values())))
    return xs,ys
fig,ax=plt.subplots(1,2,figsize=(10,3.6))
c={'log':'#2a6fdb','a06':'#d9822b','a10':'#7a52c7','a03':'#3d9a5b'}
x,y=curve(lambda m:('TV',m,0.02),[1,2,4,6,8]); ax[0].plot(x,y,'o-',color=c['log'],lw=2,label='log tail (L-PASSO), selected')
for a,cc in [(0.3,c['a03']),(0.6,c['a06']),(1.0,c['a10'])]:
    x,y=curve(lambda m:('TV+LMCP',a,m),[0.5,1,2,4,8]); ax[0].plot(x,y,'s--',color=cc,lw=2,label=f'L-MCP tail, a={int(a*100)} cm')
x,y=curve(lambda m:('TV+LMCPfloor',0.6,0.1,m),[1,2,4]); ax[0].plot(x,y,'D-',color='#c23b6b',lw=2,label=r'L-MCP a=60 cm + 0.1 log floor')
ax[0].set_xscale('log',base=2); ax[0].set_xticks([0.5,1,2,4,8]); ax[0].set_xticklabels(['0.5','1','2','4','8'])
ax[0].set_xlabel(r'$\lambda$ multiplier'); ax[0].set_ylabel('Mean training F1 (50 scans)'); ax[0].set_ylim(0.25,1.0)
ax[0].grid(alpha=.3); ax[0].legend(fontsize=8,loc='lower left'); ax[0].set_title('TV jumps, data tail chosen jointly with $\\lambda$',fontsize=10)
# per-frame minima: collapse
k=('TV+LMCP',0.6,2); fr=sorted(R[k]); base=('TV',4,0.02)
d=np.array([R[k][f]-R[base][f] for f in fr if f in R[base]])
kf=('TV+LMCPfloor',0.6,0.1,2); d1=np.array([R[kf][f]-R[base][f] for f in R[kf] if f in R[base]])
ax[1].hist(d1,bins=np.linspace(-0.9,0.1,41),color=c['a06'],alpha=.85,label=r'L-MCP + floor, $\lambda\times2$ (chosen)')
ax[1].hist(d,bins=np.linspace(-0.9,0.1,41),histtype='step',color='k',lw=1.5,label=r'L-MCP, no floor, $\lambda\times2$')
ax[1].set_yscale('log'); ax[1].set_xlabel('Per-scan F1 minus selected (TV, log tail, $\\lambda\\times4$)'); ax[1].set_ylabel('Scans')
ax[1].legend(fontsize=8,loc='upper left'); ax[1].grid(alpha=.3); ax[1].set_title('Per-scan change vs. selected log tail',fontsize=10)
plt.tight_layout(); plt.savefig(FIG_DIR+'/fig_joint.png',dpi=200)
print(len(d),d.min(),d1.min())
