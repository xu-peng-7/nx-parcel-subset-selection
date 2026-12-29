# n–x: Training Subset Selection for Parcel Instance Segmentation Using Instance-Level Mask Quality Gaps

[![Journal](https://img.shields.io/badge/MDPI%20AI-Accepted%202026-2563eb.svg)](https://www.mdpi.com/journal/ai)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](https://www.python.org/)
[![PyTorch 2.9+](https://img.shields.io/badge/PyTorch-2.9%2B-ee4c2c.svg)](https://pytorch.org/)
[![Ultralytics 8.4.197+](https://img.shields.io/badge/Ultralytics-8.4.197%2B-111827.svg)](https://github.com/ultralytics/ultralytics)

Official implementation, fixed benchmark split manifests, cached instance-level score records, and pretrained checkpoints for the accepted **MDPI *AI*** paper:

> **Training Subset Selection for Parcel Instance Segmentation Using Instance-Level Mask Quality Gaps**  
> Jingwen Qu, Peng Xu, and Jing Luo\*  
> *AI* (MDPI), 2026 (Accepted)

---

## Overview

Automated parcel sorting lines frequently retrain lightweight edge instance segmenters (e.g., 3.05M-parameter `YOLO26n-seg`) under fixed per-cycle image budgets. Existing data selection methods either ignore image pixels (geometry-only ranking such as TFDP) or collapse dense multi-object scenes into a single image-level scalar loss.

**`n–x`** is an offline, instance-level subset selection framework built around three design choices:

1. **Pixel-grounded instance-level quality gap**: Two frozen prior models—a compact small scorer $f_n$ (`YOLO26n-seg`, 3.05M) and a larger reference scorer $f_x$ (`YOLO26x-seg`, 70.48M)—are matched against every ground-truth parcel mask via two-tier lexicographic Hungarian matching ($\tau_{\text{IoU}} = 0.10$), yielding per-parcel mask quality gaps $g(i) = q_x(i) - q_n(i)$.
2. **Pool-wide midrank percentiles & bounded Top-3/3 aggregation**: Gaps are normalized into pool-wide midrank percentiles $r(i) \in [0, 1]$ and aggregated per image using the sum of at most the top three percentiles divided by three, focusing selection on localized boundary difficulty while curbing high-density bias.
3. **Reusable score caching & layout-shift monitoring**: Caching per-parcel $(q_n, q_x)$ records restricts GPU scoring to newly added images on stable layouts while tracking incoming mean reference IoU $\bar{q}_x$ to flag unseen warehouse layout shifts (drop $\ge 0.10$)—adding **zero parameters or inference steps** to the deployed edge student.

---

## Main Results (Five Paired Seeds, B = 839 Images/Benchmark, 640 px YOLO26n-seg)

| Method | LSCD AP50 | OSCD AP50 | STRIPES v1.1 AP50 | Macro AP50 | Macro COCO AP |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Random | 93.05 ± 0.49 | 89.40 ± 0.40 | 69.71 ± 0.81 | 84.05 ± 0.45 | 65.33 ± 0.57 |
| TFDP | 93.31 ± 0.09 | 89.13 ± 0.49 | 73.05 ± 0.38 | 85.17 ± 0.27 | 65.28 ± 0.42 |
| CCS+AUM | 93.44 ± 0.33 | 90.04 ± 0.23 | 72.96 ± 0.49 | 85.48 ± 0.22 | 66.65 ± 0.32 |
| RHO-LOSS (Online) | 93.91 ± 0.46 | 90.19 ± 0.59 | 70.43 ± 0.68 | 84.84 ± 0.44 | 66.25 ± 0.57 |
| **n–x (Ours)** | **94.39 ± 0.40** | **90.71 ± 0.33** | **74.29 ± 0.64** | **86.46 ± 0.15** | **67.66 ± 0.15** |

*All four macro-average AP50 comparisons remain statistically significant after Holm–Bonferroni correction (`p_Holm < 0.002`; paired seeds 42, 7, 2026, 101, and 2027).*

> **Recording-precision note (`results/five_seed_summary.json`)**: The initial three paired seeds (`42`, `7`, `2026`) were exported from raw IEEE-754 `float64` JSON evaluation receipts (14–16 decimal places), whereas the two additional seeds (`101`, `2027`) run during major revision were exported by the revision runner with `round(val, 4)` (up to 4 decimal places). All reported two-decimal means, sample SDs, 95% CIs, and Holm-adjusted *p*-values in Table 4 and Appendix B are unaffected by this export precision difference ($< 5 \times 10^{-5}$).

---

## Repository Layout

```text
nx-parcel-subset-selection/
├── configs/
│   ├── yolo26n-seg.yaml           # Single-class (nc=1, end2end=true) YOLO26n-seg architecture
│   ├── yolo26x-seg.yaml           # Single-class YOLO26x-seg reference scorer architecture
│   └── protocol.yaml              # Exact training, scoring, selection, and eval protocol
├── src/nx_select/
│   ├── matching.py                # 512px common mask canvas, mask IoU, lexicographic Hungarian matching
│   ├── selection.py               # Midrank percentiles, Top-3/3 aggregation, incremental update & drift monitor
│   ├── scoring.py                 # Frozen (f_n, f_x) candidate pool scoring
│   ├── data.py                    # Portable split manifest loader, SHA-256 verification, YOLO materialization
│   └── yolo_runner.py             # Deterministic YOLO26-seg training, 640px evaluation, and inference
├── scripts/
│   ├── verify_reproducibility.py  # Zero-GPU verification of manifests, caches -> Top-839, and Table 4 stats
│   ├── prepare_coco_to_yolo.py    # Convert COCO JSON (polygons or RLE masks) to single-class YOLO-seg .txt
│   ├── score_pool.py              # Score candidate pool or incremental batch with frozen (f_n, f_x)
│   ├── select_subset.py           # Select Top-B subset on CPU (supports incremental merge + shift warning)
│   ├── train_scorer.py            # Train frozen f_n or f_x scorer on the 1,258-image base split (512px, 60ep)
│   ├── train_student.py           # Train fresh YOLO26n-seg student on a selected subset (640px, 100ep)
│   ├── eval_student.py            # Evaluate a trained student checkpoint on the fixed test split (640px)
│   └── infer.py                   # Standalone parcel segmentation inference with PNG overlays & JSON output
├── manifests/
│   ├── lscd_splits.csv.gz         # Fixed LSCD splits: base (1,258) / pool (5,450) / test (800) + SHA-256
│   ├── oscd_splits.csv.gz         # Fixed OSCD splits: base (1,258) / pool (5,314) / test (771) + SHA-256
│   ├── stripes_splits.csv.gz      # Fixed STRIPES v1.1 splits: base (1,258) / pool (9,020) / test (800) + layout
│   ├── voc2012_2fold_splits.json  # PASCAL VOC 2012 2-fold cross-scoring splits (732 / 731) & Top-732 IDs
│   └── selections/                # Pre-computed B=839 image IDs for n–x, TFDP, and CCS+AUM
├── caches/
│   ├── lscd_quality.csv.gz        # 57,786 cached instance-level (q_n, q_x, gap, rank) records
│   ├── oscd_quality.csv.gz        # 107,929 cached instance-level records
│   ├── stripes_quality.csv.gz     # 296,786 cached instance-level records
│   └── voc2012_nx_scores.json.gz  # 1,463 VOC 2012 two-fold n–x score records
├── results/
│   ├── five_seed_summary.json     # Per-seed & macro 640px AP50 / COCO AP stats (Tables 4, A2, A3)
│   ├── pruning_curve_36runs.csv   # Six-rate pruning sweep across all three parcel benchmarks (Fig. 3, Table A4)
│   └── frozen_scorers_eval.json   # Held-out test metrics of frozen (f_n, f_x) scorer pairs (Table A1)
├── tests/
│   └── test_nx_core.py            # Fast CPU unit tests for matching, selection, caching, and shift detection
├── pyproject.toml                 # Editable package metadata (`pip install -e .`)
├── requirements.txt               # Tested Python dependencies
├── CITATION.bib                   # BibTeX entry
└── LICENSE                        # MIT License
```

> Raw benchmark images are **not redistributed** in this repository due to dataset licensing and size. Pretrained checkpoints are hosted separately in [GitHub Releases (`v1.0.0`)](https://github.com/xu-peng-7/nx-parcel-subset-selection/releases/tag/v1.0.0) so `git clone` stays lightweight (~25 MB, no Git LFS required).

---

## Installation

Tested with Python 3.10+, PyTorch 2.9.1 (CUDA 12.8), Ultralytics 8.4.197, NumPy 2.1.2, and SciPy 1.15.3.

```bash
git clone https://github.com/xu-peng-7/nx-parcel-subset-selection.git
cd nx-parcel-subset-selection
pip install -r requirements.txt
pip install -e . --no-deps   # optional: installs `nx_select` as an importable package
```

---

## Quick Verification (Zero GPU, < 5 Seconds)

Verify that all split manifests are leakage-free, recompute the exact Top-839 `n–x` subsets directly from `caches/*.csv.gz`, and verify the Table 4 five-seed statistics:

```bash
python scripts/verify_reproducibility.py
pytest -q
```

---

## Pretrained Checkpoints & Standalone Inference

Download the optimizer-stripped, checksum-verified checkpoints from [GitHub Releases (`v1.0.0`)](https://github.com/xu-peng-7/nx-parcel-subset-selection/releases/tag/v1.0.0) into `weights/` and verify integrity (`cd weights && sha256sum -c SHA256SUMS.txt`):

- **Deployed edge students (`YOLO26n-seg`, 3.05M, 6.53 MB each, seed 42, B = 839):**
  - `lscd_nx_student_s42.pt` — 640 px test Mask AP50: **94.75**, COCO Mask AP: **81.47**
  - `oscd_nx_student_s42.pt` — 640 px test Mask AP50: **90.22**, COCO Mask AP: **70.99**
  - `stripes_nx_student_s42.pt` — 640 px test Mask AP50: **75.21**, COCO Mask AP: **51.10**
- **Frozen scoring pairs (f_n: 6.52 MB, f_x: 141.73 MB; trained 60 epochs on each 1,258-image base split):**
  - `{lscd,oscd,stripes}_fn_scorer.pt` and `{lscd,oscd,stripes}_fx_scorer.pt`

### Run Inference on Parcel Images

```bash
python scripts/infer.py \
  --weights weights/lscd_nx_student_s42.pt \
  --source /path/to/parcel_images \
  --out-dir inference_out \
  --imgsz 640 --conf 0.25 --device 0
```

Outputs annotated PNG mask overlays under `inference_out/vis/` and structured polygon detections in `inference_out/predictions.json`.

---

## Datasets & Fixed Splits

Download the public benchmarks directly from their official sources:

1. **Stacked Carton Dataset (LSCD & OSCD)**: Yang et al. (2022), *Sensors* 22(10), 3617, DOI [`10.3390/s22103617`](https://doi.org/10.3390/s22103617).
2. **STRIPES v1.1**: Ani et al. (2026), Zenodo DOI [`10.5281/zenodo.22799027`](https://doi.org/10.5281/zenodo.22799027) (`ground/`, `shelf/`, and `trailer/` layouts).
3. **PASCAL VOC 2012**: Everingham et al. (2010), standard `train` (1,463) and `val` (1,444) instance segmentation splits.

Each portable manifest (`manifests/{lscd,oscd,stripes}_splits.csv.gz`) records `image_id`, `role` (`base` / `pool` / `test`), `source_relpath`, `layout`, `instance_count`, `image_sha256`, `label_sha256`, and `duplicate_group`. Convert raw COCO JSON annotations (polygons or RLE masks) into single-class (`0`) YOLO-seg `.txt` labels using `scripts/prepare_coco_to_yolo.py`:

```bash
# LSCD / OSCD (convert both train and val COCO JSON files)
python scripts/prepare_coco_to_yolo.py \
  --coco-json /path/to/LSCD/annotations/instance_train.json \
  --out-labels /path/to/LSCD/labels/train2017
python scripts/prepare_coco_to_yolo.py \
  --coco-json /path/to/LSCD/annotations/instance_val.json \
  --out-labels /path/to/LSCD/labels/val2017

# STRIPES v1.1 (convert each layout's instances.json into <layout>/labels/)
for layout in ground shelf trailer; do
  python scripts/prepare_coco_to_yolo.py \
    --coco-json /path/to/STRIPES/$layout/instances.json \
    --out-labels /path/to/STRIPES/$layout/labels
done
```

*(For the uniform Random baseline across seeds 42, 7, 2026, 101, and 2027, draw 839 sorted pool IDs via `random.Random(f"paper54-uniform-v1/{ds}/{seed}").sample(sorted(pool_ids), 839)`.)*

---

## Reproducing the Full Pipeline

*Typical runtimes on a single RTX 3090 (24 GB): zero-GPU verification < 5 s; CPU subset selection < 1 s; 800-image test evaluation ~18 s; 839-image student training (100 epochs, 640 px) ~17–20 min.*

### 1. Select Top-B Subset from Cached Scores (CPU, < 1 s)

```bash
python scripts/select_subset.py \
  --cache caches/stripes_quality.csv.gz \
  --budget 839 \
  --aggregation top3 \
  --out outputs/stripes_nx_839.txt
```

Illustrative incremental archive expansion with automatic reference-IoU ($\bar{q}_x$) layout-shift monitoring (replace with your Cycle-1 and newly scored Cycle-2 caches):

```bash
python scripts/select_subset.py \
  --cache outputs/cycle1_quality.csv.gz \
  --new-cache outputs/cycle2_new_batch.csv.gz \
  --budget 839 \
  --drift-threshold 0.10 \
  --out outputs/cycle2_nx_839.txt \
  --out-merged-cache outputs/cycle2_merged.csv.gz
```

### 2. Evaluate Released Student Checkpoint on Fixed Test Split

```bash
python scripts/eval_student.py \
  --weights weights/lscd_nx_student_s42.pt \
  --manifest manifests/lscd_splits.csv.gz \
  --data-root /path/to/LSCD \
  --verify-sha256 --device 0
```

### 3. Train Student From Scratch on Selected Subset (640 px, 100 Epochs)

```bash
python scripts/train_student.py \
  --manifest manifests/lscd_splits.csv.gz \
  --data-root /path/to/LSCD \
  --subset-ids manifests/selections/lscd_nx_839.txt \
  --seed 42 --out-dir runs/lscd_nx_s42 --device 0
```

### 4. Cold-Start Scorer Training & Candidate Pool Scoring (Optional)

To rebuild the cached scores from scratch (or apply `n–x` to your own warehouse dataset):

```bash
# Train frozen f_n (3.05M) and f_x (70.48M) on the base split (512px, 60 epochs)
python scripts/train_scorer.py --manifest manifests/lscd_splits.csv.gz --data-root /path/to/LSCD --capacity n --out-dir runs/lscd_scorers --device 0
python scripts/train_scorer.py --manifest manifests/lscd_splits.csv.gz --data-root /path/to/LSCD --capacity x --out-dir runs/lscd_scorers --device 0

# Score candidate pool (640px inference, 512px mask canvas, tau_IoU=0.10)
python scripts/score_pool.py \
  --manifest manifests/lscd_splits.csv.gz \
  --data-root /path/to/LSCD \
  --fn-weights runs/lscd_scorers/runs/scorer_fn_s1103/weights/last.pt \
  --fx-weights runs/lscd_scorers/runs/scorer_fx_s1103/weights/last.pt \
  --out caches/lscd_quality_rebuilt.csv.gz --device 0
```

### Using n–x on Your Own Dataset

Create a minimal CSV manifest with three columns (`image_id,role,source_relpath`, where `role` is `base`, `pool`, or `test`) alongside standard YOLO-seg `.txt` polygon labels under `<data_root>/labels/`, then run Steps 4 → 1 → 3 above with your custom manifest and desired `--budget`.

---

## Citation

If you find this code, split manifests, or cached score tables useful in your research, please cite:

```bibtex
@article{qu2026nxparcel,
  author    = {Qu, Jingwen and Xu, Peng and Luo, Jing},
  title     = {Training Subset Selection for Parcel Instance Segmentation Using Instance-Level Mask Quality Gaps},
  journal   = {AI},
  year      = {2026},
  publisher = {MDPI}
}
```

## License

This codebase is released under the [MIT License](LICENSE). Benchmark datasets remain subject to their respective original licenses.
