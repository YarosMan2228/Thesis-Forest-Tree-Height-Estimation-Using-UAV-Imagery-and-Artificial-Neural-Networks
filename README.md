# Forest Tree Height Estimation Using UAV Imagery and Artificial Neural Networks

Core algorithm, training/evaluation scripts, and interactive web application for the bachelor thesis of **Yaroslav Bilianivskyi** (Riga Technical University, 2027; supervisor Arturs Ardavs).

The system estimates the height of **individual trees from overlapping RGB aerial / UAV image pairs** without requiring lidar at inference time (airborne lidar heights from NEON and LĢIA are used only for training and evaluation).

```text
frame A ─┐   Stage 1: Crown localisation (DeepForest / crown CSV)
frame B ─┤   Stage 2: Hybrid network — shared RAFT stereo branch + ResNet-50 appearance branch + learned gate
         └─► Stage 3: Disparity → metric height map → h = z₁ (99th pct in crown box) − z₀ (ground plane)
```

---

## Repository Structure

| Path | Description |
|---|---|
| `treeheight/geometry/` | Camera calibration (`ScaleCalibration`) and disparity-to-height geometry (Ch. 3) |
| `treeheight/models/` | `JointFlowDisparityNet` (RAFT + 1D correlation), `SingleImageHeightNet`, gated `HybridHeightNet` (Ch. 4) |
| `treeheight/losses/` | BerHu height loss, SSIM + L1 photometric warp loss, `JointLoss` (Ch. 4.7.5) |
| `treeheight/localization/` | Stage-1 crown detection (`DeepForestLocalizer`, `CsvLocalizer`) |
| `treeheight/inference/` | `TreeHeightPipeline`, UAV SIFT ground-plane homography and pair geometry (`drone.py`, `scale.py`) |
| `treeheight/data/` | NEON / LĢIA dataset builders, true-parallax renderer (`render.py`), synthetic generator, `.pt` instances |
| `treeheight/training/` | AMP training loop, metrics, evaluation reports, UAV protocol |
| `treeheight/cli/` | Unified CLI (`python -m treeheight --help`) |
| `site/` | Multilingual project showcase (EN / LV / RU) + local FastAPI web app (`Orthophoto` and `Drone photos` modes) |
| `configs/` | Final YAML configurations for NEON training, rendered-pair training, synthetic smoke test, and UAV fine-tuning |
| `scripts/` | Reproducible dataset build, UAV fine-tuning (`FT`/`FT4`), OFO, LĢIA, OpenDroneMap, and Chapter 7 evaluation scripts |
| `examples/` | `minimal_pipeline.py` — standalone minimal end-to-end walkthrough of the method |
| `tests/` & `site/tests/` | Automated unit tests for core modules, evaluation scripts, and FastAPI web server (46 test modules) |

---

## Installation

Python **3.10–3.12** is recommended (for CUDA-enabled PyTorch wheels).

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip

# 1. Install PyTorch matching your GPU (or CPU-only from PyPI)
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 2. Install the package with the web app, detector, and test extras
.venv\Scripts\python -m pip install -e ".[app,detect,dev]"
```

*(On Linux/macOS replace `.venv\Scripts\python` with `.venv/bin/python`.)*

---

## Quick Start 1: Run the Interactive Web App (`site/`)

### 1. Download the pre-trained model checkpoints (~721 MB, SHA-256 verified)

Pre-trained weights are hosted in GitHub Releases (`v1.0-weights`) so the repository stays lightweight:

```powershell
.venv\Scripts\python download_weights.py          # 4 models used by the web app (Orthophoto + FT4/FT/T2-R)
# Optional: include the 5-site NEON benchmark model as well:
.venv\Scripts\python download_weights.py --all
```

### 2. Launch the web app

- **Windows:** double-click `run_app.cmd` (opens `http://127.0.0.1:8765/app` automatically).
- **Any OS:**

```powershell
cd site
../.venv/Scripts/python -m server --open
```

The server provides:
- **`/`** — interactive thesis showcase and parallax explainer (EN / LV / RU);
- **`/app`** — upload a georeferenced orthophoto (GeoTIFF / JPG / PNG) or a series of 2–20 nadir drone photos (DJI XMP/EXIF supported), choose a verified model (`FT4`, `FT`, `T2-R`), and export results as CSV / GeoJSON / preview images;
- **`/help`** — multilingual FAQ and built-in help assistant.

All inference runs locally; uploaded photos are deleted once the job completes.

---

## Quick Start 2: Synthetic End-to-End Smoke Test (No Downloads)

Generate synthetic canopy pairs matching NEON geometry (1 000 m AGL, 0.10 m GSD, 370 m baseline), train, and evaluate on a 6 GB GPU (or CPU):

```powershell
.venv\Scripts\python -m treeheight synthetic --root data/synthetic --scenes 60
.venv\Scripts\python -m treeheight train --config configs/synthetic_smoke.yaml
.venv\Scripts\python -m treeheight evaluate --checkpoint runs/synthetic_smoke/best.pt --split test
```

---

## Training & Thesis Evaluation Scripts

| Task | Command / Script | Thesis Section |
|---|---|---|
| Build 5-site NEON dataset | `scripts/build_multi5.sh`, `scripts/make_clean_index.py` | 5.3, App. 3 |
| Render true-parallax NEON pairs (`T1`/`T2`/`T2-R`) & low-altitude check | `scripts/build_render.sh`, `scripts/merge_render_index.py`, `scripts/build_lowalt.sh`, `scripts/diagnostics/lowalt_accept.py` | 5.3.6, 7.9, App. 6 |
| Train NEON 5-site hybrid | `python -m treeheight train --config configs/hybrid_multi5_final.yaml` | 6.3 |
| Train rendered stereo / hybrid (`T1`, `T2`) | `python -m treeheight train --config configs/render_stereo.yaml` / `configs/render_hybrid.yaml` | 6.3, 7.9 |
| Weight-interpolated tall-forest mix (`K2`) | `scripts/diagnostics/interpolate_checkpoints.py` | 7.11 |
| Own UAV pairs & fine-tuning (`FT`, `FT4`) | `scripts/drone/own_flight.py`, `scripts/drone/own_flight_finetune.py` (`configs/drone_finetune_t2r.yaml`) | 5.4, 7.8.2 |
| Camera heading correction & unfiltered retraining (`FT-Y`, `FT4-Y`) | `scripts/drone/relabel_yaw_643.py`, `scripts/drone/retrain_yaw_644.py` | 7.8.2, App. 5 |
| Final UAV tests & drone-measured side heights | `scripts/drone/final_drone_test.py`, `scripts/drone/lgia_drone_test.py`, `scripts/drone/side_view_height.py`, `scripts/drone/drone_heights/` (`own_heights.py`, `analysis5.py`, `recount_707.py`) | 5.4.5, 7.8.2–7.8.4 |
| UAV fine-tuning seeds, height-loss variants, Riga+OFO & neighbour analysis | `scripts/drone/ft_seeds_687.py`, `scripts/drone/height_loss_681.py`, `scripts/drone/riga_ofo_672.py`, `scripts/diagnostics/low_trees_675.py` | 7.8.4–7.8.5, App. 5 |
| OpenDroneMap photogrammetry comparison & fusion | `scripts/drone/odm_compare_690.py`, `scripts/drone/odm_combine_700.py` | 7.8.6, App. 5 |
| Open Forest Observatory external UAV check | `scripts/ofo/` (`select_plots.py`, `prepare_mission.py`, `run_split.py`, `compare.py`, `finetune_cv.py`) | 5.5, 7.8.1, App. 5 |
| Latvian-like forest checks (Krkonoše / LĢIA) | `scripts/latvia_like/` (`krkonose_render.py`, `lgia_render.py`, `report.py`) | 7.10, App. 6 |
| Chapter 7 ablations, statistical checks & figures | `scripts/diagnostics/` (`five_site_baselines.py`, `paired_tree_compare.py`, `second_frame_ablation.py`, `parallax_response.py`, `tile_bootstrap.py`, `triple_collocation.py`, `accuracy_norms_696.py`); `scripts/make_figures.py`, `scripts/make_dataset_figures.py`, `scripts/make_own_photos_figure.py`, `scripts/thesis_edits/` (`figures_v15.py`, `numbers_v15.py`) | 5.3, 6.3, 7, App. 1 |

---

## Summary of Main Results

| Model | Description | Main Evaluation Metric (RMSE) |
|---|---|---|
| **Final hybrid (3 seeds)** | RAFT stereo + ResNet-50 appearance + gate on 5 NEON sites | **2.21 m** per instance / **2.12 m** per tree (MAE 1.67 m; allometry baseline 4.39 m per instance); transfer site NIWO **2.24 m** |
| **T2-R** *(frozen zero-shot)* | Hybrid trained on true-parallax rendered NEON pairs + texture coarsening | **~1.65 m** on rendered 5-site test; zero-shot base for UAV tests |
| **K2** *(frozen composite)* | T2-R below 15 m, linear transition to WiSE-FT (`T2-R` + `T2-H`) at 20 m+ | **6.16 m** Uzvaras park; **9.21 m** LĢIA forest |
| **FT** | T2-R fine-tuned on 194 trees across 3 Riga DJI Neo 2 sites | **4.05 m** on held-out Uzvaras park (306 trees; OpenDroneMap 5.90 m) |
| **FT4** | Same fine-tuning recipe across all 4 Riga sites | **7.29 m** on unseen LĢIA 2023 forest (352 trees; OpenDroneMap 8.14 m; constant 9.62 m) |
| **Network + Photogrammetry (R2)** | Exploratory mean of fine-tuned network and OpenDroneMap | **3.54 m** Uzvaras park; **5.81 m** LĢIA forest |

---

## Running Unit Tests

```powershell
# Core package & evaluation script tests (41 modules)
.venv\Scripts\python -m pytest tests

# Web site & FastAPI server tests (5 modules)
.venv\Scripts\python -m pytest site/tests
```

## License

MIT License. Data credits: NEON (Battelle), Open Forest Observatory (CC BY 4.0), LĢIA (CC BY 4.0).
