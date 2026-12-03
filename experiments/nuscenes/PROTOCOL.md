# nuScenes-lidarseg v1.0-mini evaluation protocol (fixed before data access)

Written 2026-12-03, before any nuScenes point cloud or label was loaded.

Data: all lidarseg-labeled LIDAR_TOP keyframes in v1.0-mini (10 scenes). Every keyframe is used.

Methods, all parameters frozen from SemanticKITTI (no retuning of any kind):
- Primary: TV jumps, log (L-PASSO) data tail, lambda = rho * 0.151 * 4, kappa = 2 cm, tau_c = 5 cm,
  grid 0.4 m, +-40 m window, label range -2.6..0.62 m step 0.04, neighborhood band -10 cm .. +12 cm + 1 mm/m.
- Floored joint selector: TV jumps, L-MCP tail a = 60 cm + 0.1 * log tail, lambda = rho * 0.151 * 2, rest identical.
- Patchwork++ default parameters, intensity divided by 255 (nuScenes intensity is 0..255, KITTI 0..1).

Points: x, y, z from LIDAR_TOP frame. Evaluated points: |x|,|y| < 40 m, label not in {0 noise, 31 ego vehicle}.

Ground classes: 24 driveable_surface, 25 flat.other, 26 sidewalk, 27 terrain.
No-vegetation metric: additionally exclude class 30 (vegetation).
Curb zone: points whose 0.4 m cell is within 2 cells (5x5 dilation) of both a road cell (24) and a side cell (25, 26, 27).

Metrics: precision, recall, F1 per scan; mean over scans. Differences with 95% CIs from a block bootstrap
(blocks of 10 consecutive keyframes within the scene order), 4000 resamples.

Reporting: all three methods reported regardless of outcome. This dataset is used once.
Note: v1.0-mini scenes are a subset of trainval; none were used by us before.
