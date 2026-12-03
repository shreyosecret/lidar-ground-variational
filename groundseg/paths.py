"""Data locations, set by environment variables.

SEMKITTI_ROOT  folder holding SemanticKITTI `sequences/` (velodyne + labels), e.g. .../dataset/sequences
NUSCENES_ROOT  folder holding nuScenes v1.0-mini with lidarseg (contains v1.0-mini/, samples/, lidarseg/)
FIG_DIR        where figures are written (default: figures_out)

Experiment scripts read and write their intermediate results (*.pkl) in the current
working directory; run them all from one working directory prepared by
experiments/semantickitti/prepare_semantickitti.py.
"""
import os
SEMKITTI_ROOT = os.environ.get('SEMKITTI_ROOT', 'data/semantickitti/dataset/sequences')
NUSCENES_ROOT = os.path.join(os.environ.get('NUSCENES_ROOT', 'data/nuscenes'), '')
FIG_DIR = os.environ.get('FIG_DIR', 'figures_out')
os.makedirs(FIG_DIR, exist_ok=True)
def velo(seq, fid): return os.path.join(SEMKITTI_ROOT, f'{seq:02d}', 'velodyne', f'{fid:06d}.bin')
def label(seq, fid): return os.path.join(SEMKITTI_ROOT, f'{seq:02d}', 'labels', f'{fid:06d}.label')
