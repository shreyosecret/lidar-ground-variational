"""Build the working directory used by every SemanticKITTI, baseline and audit script.

Creates, in the current directory:
  train/SS_FFFFFF.bin|.label   every 200th scan of training sequences 00-07, 09, 10
                               (tuning uses every other one of these, i.e. every 400th scan;
                                the rest are the untuned check scans)
  seq08/velodyne, seq08/labels every 20th scan of validation sequence 08 (204 scans)
Files are symlinked, not copied.  Usage:
  export SEMKITTI_ROOT=/path/to/dataset/sequences
  mkdir work && cd work && python /path/to/repo/experiments/semantickitti/prepare_semantickitti.py
"""
import sys, pathlib as _pl
_r = next(p for p in _pl.Path(__file__).resolve().parents if (p / 'groundseg').is_dir()); sys.path.insert(0, str(_r / 'groundseg'))
import os, glob
from paths import SEMKITTI_ROOT, velo, label
def link(src, dst):
    if not os.path.exists(dst): os.symlink(os.path.abspath(src), dst)
os.makedirs('train', exist_ok=True)
for seq in [0, 1, 2, 3, 4, 5, 6, 7, 9, 10]:
    n = len(glob.glob(os.path.join(SEMKITTI_ROOT, f'{seq:02d}', 'velodyne', '*.bin')))
    for fid in range(0, n, 200):
        link(velo(seq, fid), f'train/{seq:02d}_{fid:06d}.bin'); link(label(seq, fid), f'train/{seq:02d}_{fid:06d}.label')
os.makedirs('seq08/velodyne', exist_ok=True); os.makedirs('seq08/labels', exist_ok=True)
n = len(glob.glob(os.path.join(SEMKITTI_ROOT, '08', 'velodyne', '*.bin')))
for fid in range(0, n, 20):
    link(velo(8, fid), f'seq08/velodyne/{fid:06d}.bin'); link(label(8, fid), f'seq08/labels/{fid:06d}.label')
print(len(glob.glob('train/*.bin')), 'training scans;', len(glob.glob('seq08/velodyne/*.bin')), 'validation scans')
