# Variational LiDAR Ground Segmentation

Code and per-scan results for the paper *Variational LiDAR Ground Segmentation: Exact Recovery, Optimality Certificates, and the Design of the Data Penalty* (Shreyo Ghosh, 2026).

The ground is a height surface on a 0.4 m grid that minimizes a robust, asymmetric data term plus a penalty on height jumps between neighboring cells. The solver is α-expansion with exact max-flow moves. The recommended setting uses TV jumps, an L-MCP upper data tail with a small log floor, and a regularization weight scaled by the occupied fraction of the grid.

## Install

Python 3.11 or later.

```
pip install -r requirements.txt
```

## Layout

| Path | Contents |
| --- | --- |
| `groundseg/fastae.py` | Data term (log, L-MCP, L-MCP with log floor), jump penalties (TV, L-PASSO, hybrids) and the vectorized α-expansion solver |
| `groundseg/paths.py` | Data locations, read from environment variables |
| `experiments/theory/` | Checks of the theory: 1D exact minimizers and bias (`sim_bias.py`, `sim_full.py`), min-cut reduction (`twod.py`, `check2d.py`), λ windows (`scenes.py`, `adj_and_window.py`), multi-level scenes and certificates (`multilevel.py`, `layered.py`, `nested.py`), noisy 2D scenes (`noisy2d*.py`), sloped ground (`slope_recovery.py`) |
| `experiments/simulation/` | Ray-cast 64-beam simulator (`lidarsim.py`), 18-scene benchmark (`bench.py`), λ sweep (`lamsweep.py`), data-term ablation (`dataablate.py`) |
| `experiments/semantickitti/` | Data preparation, parameter selection on training scans (`tune*.py`), held-out runs on sequence 08 (`eval_final*.py`, `eval_seq.py`), untuned-scan check (`eval_untuned.py`); `pilot/` holds the first sequence 00 runs |
| `experiments/nuscenes/` | Pre-registered protocol (`PROTOCOL.md`), evaluation (`eval_nus.py`), Patchwork++ sensor-height check (`pw_h.py`), figure (`fig_nus.py`) |
| `experiments/baselines/` | Cloth simulation filter: tuning on training scans and held-out evaluation |
| `experiments/audit_numbers.py` | Recomputes every number and confidence interval reported in the paper from the released per-scan results in `results/`; no data download needed |
| `results/` | Per-scan results for every method and split (full precision), including per-scan F1 for every training setting, plus summary CSVs |

## Data

* **SemanticKITTI**: KITTI odometry velodyne scans plus SemanticKITTI labels, from semantic-kitti.org (non-commercial license). Set `SEMKITTI_ROOT` to the `dataset/sequences` folder.
* **nuScenes-lidarseg**: v1.0-mini and the lidarseg mini labels, from nuscenes.org (free account, non-commercial terms). Extract both into one folder and set `NUSCENES_ROOT` to it.

## Reproducing the paper

All SemanticKITTI, baseline, nuScenes and audit scripts read and write their intermediate results (`*.pkl`) in the current working directory, so run them all from one prepared working directory. Most scripts take `worker n_workers` arguments so they can run in parallel; `0 1` runs everything in one process.

```
export SEMKITTI_ROOT=/path/to/dataset/sequences
export NUSCENES_ROOT=/path/to/nuscenes_mini
export FIG_DIR=$PWD/figures_out
REPO=/path/to/lidar-ground-variational
mkdir work && cd work
python $REPO/experiments/semantickitti/prepare_semantickitti.py     # links scans into train/ and seq08/
```

| Paper item | Command (from `work/`) |
| --- | --- |
| Parameter selection, Table 4 | `python $REPO/experiments/semantickitti/tune.py grid 0 1` then `python $REPO/experiments/semantickitti/tune2.py 0 1` |
| Joint selector on training scans, Fig. 9 | `python $REPO/experiments/semantickitti/tune3.py 0 1`, likewise `tune4.py`, `tune5.py`, then `fig_joint.py` |
| Sequence 08, Table 5 | `python $REPO/experiments/semantickitti/eval_seq.py seq08/labels seq08/velodyne seq08_rows.pkl 0 204` (Patchwork++), `eval_final.py 0 1` (primary), `eval_final_floor.py 0 1` (joint selector), `eval_final_mcp.py 0 1` (unfloored variant, Appendix B) |
| Untuned training scans, Appendix B | `python $REPO/experiments/semantickitti/eval_untuned.py 0 1` |
| CSF baseline | `python $REPO/experiments/baselines/csf_tune.py 0 1`, then `csf_eval.py 0 1 1.5 0.15 1 seq08` and `csf_eval.py 0 1 1.5 0.15 1 nus` |
| nuScenes, Table 6 and Fig. 10 | `python $REPO/experiments/nuscenes/eval_nus.py 0 1`, `pw_h.py`, `fig_nus.py` |
| All reported numbers and intervals | `python $REPO/experiments/audit_numbers.py` (reads only `results/`, needs no data, runs in about a minute) |

The theory and simulation scripts need no data and run from their own folders, for example `cd experiments/theory && python check2d.py`.

Confidence intervals use a block bootstrap over runs of 10 consecutive evaluated scans (a scan-level bootstrap for the 50 untuned training scans), with 10,000 resamples and a fixed seed.

One of the 51 intended tuning scans (every 400th training scan) was lost in a failed run; every training figure in the paper is over the same 50 scans, and the audit script reproduces them.

Timing: the solver is vectorized Python and takes 3 to 5 s per scan, so the full sequence 08 run takes about an hour per setting on two cores.

## Citation

```
@article{ghosh2026variational,
  author  = {Ghosh, Shreyo},
  title   = {Variational {LiDAR} Ground Segmentation: Exact Recovery, Optimality Certificates, and the Design of the Data Penalty},
  year    = {2026},
  note    = {Submitted}
}
```

## License

Code: MIT (see `LICENSE`). The datasets keep their own licenses and are not redistributed here.
