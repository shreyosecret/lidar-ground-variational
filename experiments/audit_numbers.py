"""Recompute every number and confidence interval reported in the paper from the released
per-scan results in results/.  Needs only numpy; no data download.  Run from anywhere:

    python experiments/audit_numbers.py

Confidence intervals: block bootstrap over runs of 10 consecutive evaluated scans (scan-level
bootstrap for the 50 untuned and the 50 tuning scans), 10,000 resamples, seed 0.
"""
import csv, pathlib
from collections import defaultdict
import numpy as np

RES = pathlib.Path(__file__).resolve().parents[1] / 'results'
COLS = ['precision', 'recall', 'F1', 'F1_no_vegetation', 'F1_curb_zone']


def ci(e, bl=10, B=10000, iid=False):
    rng = np.random.default_rng(0); e = np.asarray(e, float)
    if iid:
        b = [e[rng.integers(0, len(e), len(e))].mean() for _ in range(B)]
    else:
        nb = len(e) // bl
        b = [np.concatenate([e[j:j + bl] for j in rng.integers(0, len(e) - bl + 1, nb)]).mean() for _ in range(B)]
    return f"{e.mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}] wins {(e > 0).mean():.2f}"


def per_frame(fn, key='frame', method=None, mcol='method', filt=None):
    d = {}
    for r in csv.DictReader(open(RES / fn)):
        if filt and not filt(r): continue
        if method is not None and r[mcol] != method: continue
        d[int(r[key]) if r[key].isdigit() else r[key]] = np.array([float(r[c]) for c in COLS])
    return d


def table(title, S, keys, pairs, iid=False):
    print(f'== {title} (n={len(keys)})')
    for nm, d in S.items():
        print(f'{nm:10s} P R F1 noveg curb', np.array([d[i] for i in keys]).mean(0).round(4))
    for a, b in pairs:
        for c, cn in [(2, 'F1'), (3, 'noveg'), (4, 'curb')]:
            print(f'{a}-{b} {cn}', ci([S[a][i][c] - S[b][i][c] for i in keys], iid=iid))


# SemanticKITTI sequence 08, every 20th scan (Table 5, Appendix B)
S = {'PW++': per_frame('semantickitti_seq08_results.csv', method='Patchwork++'),
     'primary': per_frame('semantickitti_seq08_tuned_TVx4.csv'),
     'floor': per_frame('seq08_joint_TV_LMCPfloor_x2.csv'),
     'mcp': per_frame('seq08_joint_TV_LMCP_a60_x1.csv'),
     'CSF': per_frame('csf_heldout_results.csv', filt=lambda r: r['dataset'] == 'seq08')}
table('SemanticKITTI seq08', S, sorted(S['PW++']),
      [('primary', 'PW++'), ('floor', 'PW++'), ('floor', 'primary'), ('mcp', 'primary'), ('primary', 'CSF'), ('floor', 'CSF')])

# 50 training scans not used for tuning (Appendix B)
U = {m: per_frame('untuned_training_scans_results.csv', key='scan', method=m) for m in ['PW++', 'primary', 'floor']}
table('untuned training scans', U, sorted(U['PW++']), [('primary', 'PW++'), ('floor', 'PW++'), ('floor', 'primary')], iid=True)

# nuScenes-lidarseg mini (Table 6, Fig. 10)
N = {m: per_frame('nuscenes_mini_results.csv', key='keyframe', method=m) for m in ['PW++', 'primary', 'floor', 'PW++_h1.84']}
N['CSF'] = per_frame('csf_heldout_results.csv', filt=lambda r: r['dataset'] == 'nus')
kn = sorted(N['PW++'])
table('nuScenes-lidarseg mini', N, kn,
      [('primary', 'PW++'), ('floor', 'PW++'), ('floor', 'primary'), ('floor', 'CSF'), ('primary', 'CSF')])
scene = {int(r['keyframe']): r['scene'] for r in csv.DictReader(open(RES / 'nuscenes_mini_results.csv'))}
scenes = sorted(set(scene.values()))
smean = lambda m, s: np.mean([N[m][i][2] for i in kn if scene[i] == s])
for m in ['primary', 'floor']:
    for b in ['PW++', 'CSF']:
        print(f'scenes where {m} > {b}:', sum(smean(m, s) > smean(b, s) for s in scenes), 'of', len(scenes))
ex = [i for i in kn if scene[i] != 'scene-0553']
for m in ['primary', 'floor']:
    print(f'F1 gain over PW++ without scene-0553, {m}: {np.mean([N[m][i][2] - N["PW++"][i][2] for i in ex]):.4f}')
print('worst joint-selector keyframe F1:', round(min(N['floor'][i][2] for i in kn), 3))

# Training scans: parameter selection (Table 4), joint selector (Fig. 9), CSF tuning
T = defaultdict(dict)
for r in csv.DictReader(open(RES / 'training_per_scan_F1.csv')):
    T[r['setting']][r['scan']] = float(r['F1'])
scans = sorted(T['TV|4|0.02'])
mean = {k: np.mean([v[s] for s in scans]) for k, v in T.items()}
print(f'== training scans (n={len(scans)})')
for k, v in sorted(mean.items(), key=lambda x: -x[1])[:12]:
    print(f'{k:28s} {v:.4f}')
csf_best = max((k for k in mean if k.startswith('CSF')), key=mean.get); print('best CSF setting', csf_best, round(mean[csf_best], 4))
base = T['TV|4|0.02']
for k in ['TV+LMCPfloor|0.6|0.1|2', 'TV+LMCP|0.6|1']:
    d = np.array([T[k][s] - base[s] for s in scans])
    print(f'{k} minus selected:', ci(d, iid=True), f'median {np.median(d):+.4f} worst {d.min():+.3f}')
for k in ['TV+LMCPfloor|0.6|0.1|4', 'TV+LMCP|0.6|2']:
    print(f'{k}: worst scan change {min(T[k][s] - base[s] for s in scans):+.3f}')
