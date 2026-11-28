# Kepler Exoplanet Hunter

End-to-end machine learning pipeline for classifying NASA Kepler Objects of Interest (KOI) into **Confirmed Exoplanets** vs. **False Positives** using official NASA Exoplanet Archive data and raw MAST transit light curves.

## Pipeline Overview

1. **Leakage-Free Tabular Ingestion (`fetch_koi.py`)** — Queries physical transit and stellar parameters directly from the NASA Exoplanet Archive TAP API while explicitly excluding post-hoc NASA vetting flags (`koi_score`, `koi_pdisposition`, `koi_fpflag_*`).
2. **Tabular Baseline (`baseline_lgbm.py`)** — 5-fold `StratifiedGroupKFold` LightGBM grouped by host star (`kepid`) so multi-planet systems never leak across train/validation splits.
3. **Light Curve Signal Processing (`preprocess.py`, `fetch_lc.py`)** — Downloads Kepler long-cadence light curves via `lightkurve`, clips upper-only stellar flares (`sigma_upper=5`), masks transits prior to Savitzky-Golay detrending (`flatten`), phase-folds on `koi_period`/`koi_time0bk`, and generates dual fixed-length binned views:
   - **Global View (2001 bins):** Full orbit to catch secondary eclipses from eclipsing binaries.
   - **Local View (201 bins):** Zoomed transit window (`±2.5 × duration`) to distinguish U-shaped planetary dips from V-shaped binary eclipses.
4. **Dual-Branch 1D-CNN (`astronet_1d.py`, `train.py`)** — PyTorch AstroNet-inspired model trained with `bfloat16` AMP, `GroupNorm`, and symmetric phase-flip augmentation.

## Results

### 1. Full Tabular Benchmark (5-Fold `StratifiedGroupKFold` by `kepid`)
Evaluated on all 7,587 labeled KOIs (2,748 `CONFIRMED`, 4,839 `FALSE POSITIVE`; 1,977 `CANDIDATE` held out):

| Model | PR-AUC | ROC-AUC | F1 @ 0.50 |
| :--- | :---: | :---: | :---: |
| LightGBM (8 physical features) | **0.9508** | 0.9745 | 0.8957 |

Top gain features: `koi_prad`, `koi_period`, `koi_model_snr`, `koi_duration`.

### 2. Matched Validation Comparison (Raw Light Curves vs. Tabular)
Evaluated on the exact same 76 held-out validation targets (from 379 successfully processed light curves out of 500 sampled, grouped by `kepid`):

| Model | Input Modality | PR-AUC | ROC-AUC | F1 @ 0.50 |
| :--- | :--- | :---: | :---: | :---: |
| LightGBM | 8 Tabular Features | 0.8988 | **0.9410** | **0.8919** |
| AstroNet-1D | Global + Local Light Curves | **0.9219** | 0.9316 | 0.8333 |

AstroNet-1D confusion matrix at `threshold=0.50`: `[[34 TN, 6 FP], [6 FN, 30 TP]]`.

![Precision-Recall Curve](reports/pr_curve.png)

### Error Analysis
Highest-confidence False Positives and False Negatives from AstroNet-1D on the validation split:

![Error Analysis](reports/error_analysis.png)

Inspecting the highest-confidence errors reveals two concrete failure modes:

1. **SNR-to-Noise Shortcut from Min-Scaling (`K00217.01`, `K00201.01` — FN):** Normalizing each curve to a minimum of `-1.0` compresses baseline scatter on very deep, high-SNR transits. Because eclipsing binaries dominate the deep-transit tail of the catalog, the 1D-CNN associates razor-flat baselines with `FALSE POSITIVE` and misclassifies clean, U-shaped deep planetary transits. Similarly, `K00072.01` (FN) shows an unusually wide transit relative to its orbital period in the global view (~10% of phase), resembling a close binary.
2. **Modality Ceiling on Diluted Signals (`K02207.01`, `K02151.01`, `K02618.01` — FP):** All three show noisy baselines, narrow primary dips, and no visible secondary eclipse—visually indistinguishable from small planets in 1D flux alone (e.g., background eclipsing binaries require centroid offsets or stellar radius context to rule out).

**Actionable improvement for v2:** Fuse the 1D-CNN visual embedding with scalar physical metadata (raw transit depth, stellar radius, and SNR) in a multimodal head so the model does not have to infer transit depth indirectly from normalized baseline noise.

## Setup & Reproduction

Requires Python 3.12 and [`uv`](https://docs.astral.sh/uv/). Tested on WSL2 Ubuntu with an NVIDIA RTX 4060 Laptop GPU (`torch 2.14.1+cu126`).

```bash
# Install dependencies
uv sync

# Run unit tests (schema, leakage guards, synthetic transit recovery, model gradients)
uv run pytest

# 1. Fetch NASA KOI table
uv run python -m kepler_exoplanet_hunter.data.fetch_koi

# 2. Run full 5-fold tabular baseline
uv run python -m kepler_exoplanet_hunter.models.baseline_lgbm

# 3. Fetch and preprocess light curves (resumable per-target cache)
uv run python -m kepler_exoplanet_hunter.data.fetch_lc --limit 500 --timeout 60

# 4. Train Dual-Branch 1D-CNN
uv run python -m kepler_exoplanet_hunter.train --epochs 30 --batch-size 64

# 5. Evaluate and generate plots in reports/
uv run python -m kepler_exoplanet_hunter.evaluate