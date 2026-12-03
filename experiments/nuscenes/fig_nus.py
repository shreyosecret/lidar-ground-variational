import sys, pathlib as _pl
_r = next(p for p in _pl.Path(__file__).resolve().parents if (p / 'groundseg').is_dir()); sys.path.insert(0, str(_r / 'groundseg'))
from paths import SEMKITTI_ROOT, NUSCENES_ROOT, FIG_DIR, velo, label
import pickle,glob,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
d={}
for f in glob.glob('nus_[01].pkl'): d.update(pickle.load(open(f,'rb')))
k=sorted(d); sc=sorted(set(d[i]['scene'] for i in k))
cols={'PW++':'#8a8a8a','primary':'#2a6fdb','floor':'#c23b6b'}; names={'PW++':'Patchwork++','primary':'Primary (TV, log tail)','floor':'Joint (TV, L-MCP + floor)'}
fig,ax=plt.subplots(1,2,figsize=(10.5,3.6),gridspec_kw={'width_ratios':[1.6,1]})
x=np.arange(len(sc))
for j,m in enumerate(['PW++','primary','floor']):
    y=[np.mean([d[i][m][2] for i in k if d[i]['scene']==s]) for s in sc]
    ax[0].plot(x+(j-1)*0.22,y,'o',color=cols[m],ms=7,label=names[m])
ax[0].set_xticks(x); ax[0].set_xticklabels([s.replace('scene-','') for s in sc],fontsize=8); ax[0].set_xlabel('nuScenes scene')
ax[0].set_ylabel('Mean F1 over keyframes'); ax[0].grid(alpha=.3,axis='y'); ax[0].legend(fontsize=8,loc='lower right'); ax[0].set_title('Per scene (10 scenes, 404 keyframes)',fontsize=10)
P=np.array([d[i]['PW++'][2] for i in k]); Fl=np.array([d[i]['floor'][2] for i in k])
ax[1].plot([0.75,1],[0.75,1],'k--',lw=1); ax[1].scatter(P,Fl,s=9,color=cols['floor'],alpha=.7)
ax[1].set_xlim(0.75,1); ax[1].set_ylim(0.75,1); ax[1].set_xlabel('Patchwork++ F1'); ax[1].set_ylabel('Joint selector F1')
ax[1].set_title(f'Per keyframe: joint better on {100*(Fl>P).mean():.0f}%',fontsize=10); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig(FIG_DIR+'/fig_nus.png',dpi=200)
print(((Fl<0.75)|(P<0.75)).sum())
