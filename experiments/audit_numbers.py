import sys, pathlib as _pl
_r = next(p for p in _pl.Path(__file__).resolve().parents if (p / 'groundseg').is_dir()); sys.path.insert(0, str(_r / 'groundseg'))
from paths import SEMKITTI_ROOT, NUSCENES_ROOT, FIG_DIR, velo, label
import pickle,glob,numpy as np,json
def L(p):
  d={}
  for f in glob.glob(p): d.update(pickle.load(open(f,'rb')))
  return d
def ci(e,bl=10,B=10000,iid=False):
  rng=np.random.default_rng(0); e=np.asarray(e,float)
  if iid: b=[e[rng.integers(0,len(e),len(e))].mean() for _ in range(B)]
  else:
    nb=len(e)//bl; b=[np.concatenate([e[j:j+bl] for j in rng.integers(0,len(e)-bl+1,nb)]).mean() for _ in range(B)]
  return f"{e.mean():+.3f} [{np.percentile(b,2.5):+.3f}, {np.percentile(b,97.5):+.3f}] wins {(e>0).mean():.2f}"
K=''
r=pickle.load(open(K+'seq08_rows.pkl','rb')); pw={x[0]:np.array(x[2:7],float) for x in r if x[1]=='Patchwork++'}
S={'PW++':pw,'primary':L(K+'final_[01].pkl'),'floor':L(K+'finalfloor_*.pkl'),'mcp':L(K+'finalmcp_*.pkl'),'CSF':pickle.load(open(K+'csfeval_seq08_0.pkl','rb'))}
k=sorted(pw)
print('== seq08 (n=%d)'%len(k))
for nm,d in S.items(): print(nm,np.array([d[i] for i in k]).mean(0).round(4))
for a,b in [('primary','PW++'),('floor','PW++'),('floor','primary'),('mcp','primary'),('primary','CSF'),('floor','CSF')]:
  for c,cn in [(2,'F1'),(3,'nv'),(4,'cz')]: print(f'{a}-{b} {cn}',ci([S[a][i][c]-S[b][i][c] for i in k]))
# untuned train
u=L(K+'untuned_*.pkl'); ku=sorted(u); print('== untuned (n=%d)'%len(ku))
for m in ['PW++','primary','floor']: print(m,np.array([u[i][m] for i in ku]).mean(0).round(4))
for a,b in [('primary','PW++'),('floor','PW++'),('floor','primary')]:
  for c,cn in [(2,'F1'),(3,'nv'),(4,'cz')]: print(f'{a}-{b} {cn}',ci([u[i][a][c]-u[i][b][c] for i in ku],iid=True))
# nuScenes
n=L('nus_[01].pkl'); h=pickle.load(open('nus_pwh.pkl','rb')); cs=pickle.load(open(K+'csfeval_nus_0.pkl','rb'))
kn=sorted(n); print('== nuScenes (n=%d)'%len(kn))
N={'PW++':{i:n[i]['PW++'] for i in kn},'primary':{i:n[i]['primary'] for i in kn},'floor':{i:n[i]['floor'] for i in kn},'PWh':h,'CSF':cs}
for nm,d in N.items(): print(nm,np.array([d[i] for i in kn]).mean(0).round(4))
for a,b in [('primary','PW++'),('floor','PW++'),('floor','primary'),('floor','CSF'),('primary','CSF')]:
  for c,cn in [(2,'F1'),(3,'nv'),(4,'cz')]: print(f'{a}-{b} {cn}',ci([N[a][i][c]-N[b][i][c] for i in kn]))
sc=sorted(set(n[i]['scene'] for i in kn))
for m in ['primary','floor']:
  for b in ['PW++','CSF']:
    w=sum(np.mean([N[m][i][2] for i in kn if n[i]['scene']==s])>np.mean([N[b][i][2] for i in kn if n[i]['scene']==s]) for s in sc); print('scene wins',m,'>',b,w)
ex=[i for i in kn if n[i]['scene']!='scene-0553']
for m in ['primary','floor']: print('excl 0553',m,np.mean([N[m][i][2]-N['PW++'][i][2] for i in ex]).round(4))
print('worst floor',min(N['floor'][i][2] for i in kn).round(3),'floor>PW frac',np.mean([N['floor'][i][2]>N['PW++'][i][2] for i in kn]).round(3))
