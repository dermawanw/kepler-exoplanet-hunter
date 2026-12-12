# Kepler Exoplanet Hunter

Classifies NASA Kepler Objects of Interest (KOI) as confirmed exoplanets or false positives using NASA Exoplanet Archive tabular data and raw MAST transit light curves.

## Pipeline

1. **Tabular ingestion (`fetch_koi.py`):** queries physical transit and stellar parameters from the NASA Exoplanet Archive TAP API and drops post-hoc NASA vetting flags (`koi_score`, `koi_pdisposition`, `koi_fpflag_*`).
2. **Tabular baseline (`baseline_lgbm.py`):** trains a 5-fold `StratifiedGroupKFold` LightGBM grouped by host star (`kepid`) so multi-planet systems do not leak across train and validation splits.
3. **Light curve processing (`fetch_lc.py`, `preprocess.py`):** downloads Kepler long-cadence light curves via `lightkurve`, clips upper-only stellar flares (`sigma_upper=5`), masks transits before Savitzky-Golay detrending (`flatten`), phase-folds on `koi_period` and `koi_time0bk`, and builds two fixed-length binned views:
   - Global view (2001 bins): full orbit to catch secondary eclipses from eclipsing binaries.
   - Local view (201 bins): zoomed transit window (`±2.5 × duration`) to separate U-shaped planetary dips from V-shaped binary eclipses.
4. **Dual-branch 1D-CNN (`astronet_1d.py`, `train.py`):** trains a PyTorch AstroNet-style model with `bfloat16` AMP, `GroupNorm`, and symmetric phase-flip augmentation.

## Results

### 1. Full tabular benchmark (5-fold `StratifiedGroupKFold` by `kepid`)

Evaluated on all 7,587 labeled KOIs (2,748 `CONFIRMED`, 4,839 `FALSE POSITIVE`; 1,977 `CANDIDATE` held out):

| Model | PR-AUC | ROC-AUC | F1 @ 0.50 |
| :--- | :---: | :---: | :---: |
| LightGBM (8 physical features) | 0.9508 | 0.9745 | 0.8957 |

Top gain features: `koi_prad`, `koi_period`, `koi_model_snr`, `koi_duration`.

### 2. Matched validation comparison (raw light curves vs. tabular)

Evaluated on the same 76 held-out validation targets (from 379 processed light curves out of 500 sampled, grouped by `kepid`):

| Model | Input Modality | PR-AUC | ROC-AUC | F1 @ 0.50 |
| :--- | :--- | :---: | :---: | :---: |
| LightGBM | 8 Tabular Features | 0.8988 | **0.9410** | **0.8919** |
| AstroNet-1D | Global + Local Light Curves | **0.9219** | 0.9316 | 0.8333 |

AstroNet-1D confusion matrix at `threshold=0.50`: `[[34 TN, 6 FP], [6 FN, 30 TP]]`.

![Precision-Recall Curve](reports/pr_curve.png)

### Error analysis

Highest-confidence false positives and false negatives from AstroNet-1D on the validation split:

![Error Analysis](reports/error_analysis.png)

The top errors fall into two failure modes:

1. **Min-scaling shortcut (`K00217.01`, `K00201.01`, FN):** normalizing each curve to a minimum of `-1.0` compresses baseline scatter on deep, high-SNR transits. Because eclipsing binaries dominate the deep-transit tail of the catalog, the 1D-CNN associates flat baselines with `FALSE POSITIVE` and misclassifies clean, U-shaped deep planetary transits. `K00072.01` (FN) also shows an unusually wide transit relative to its orbital period in the global view (~10% of phase), so it looks like a close binary.
2. **1D flux ambiguity on diluted signals (`K02207.01`, `K02151.01`, `K02618.01`, FP):** all three have noisy baselines, narrow primary dips, and no visible secondary eclipse. In 1D flux alone, they look like small planets; ruling out background eclipsing binaries requires centroid offsets or stellar radius context.

**Next step (v2):** fuse the 1D-CNN embedding with scalar metadata (raw transit depth, stellar radius, and SNR) in a multimodal head so the model does not infer transit depth indirectly from normalized baseline noise.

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
