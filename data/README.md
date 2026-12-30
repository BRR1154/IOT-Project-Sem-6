# Datasets Guide (Team-14-AIM-B)

All ready-to-use datasets, splits, audit reports, and diagnostic plots are committed directly in this repository:

## 1. Track A — Synthetic Physics-Coupled Multimodal Dataset
Location: [`track_a_synthetic/artifacts/`](../track_a_synthetic/artifacts/)

Generated with **NVIDIA Sionna RT (`sionna-rt 2.2.1`)** + **NVIDIA NeMo Data Designer (`data-designer 1.2.0`)**:
- `dataset_full.parquet` / `dataset_full.csv` — **36,000** synchronized 10 Hz rows (200 multi-state & compound scenarios × 18.0 s, 3.0 s quiet lead-in)
- `dataset_train.parquet` / `dataset_train.csv` — **25,020** rows (70%, grouped by `scenario_id`)
- `dataset_val.parquet` / `dataset_val.csv` — **5,220** rows (15%, grouped by `scenario_id`)
- `dataset_test.parquet` / `dataset_test.csv` — **5,760** rows (15%, grouped by `scenario_id`)
- `dataset_audit.md`, `dataset_stats.json`, `ndd_config_summary.json`
- Plots: `class_distribution.png`, `feature_correlation.png`, `sample_scenarios.png`

## 2. Track B — Harmonized Room-Invariant RF Dataset
Location: [`track_b_decision_based/artifacts/`](../track_b_decision_based/artifacts/)

- `public_rf_full.parquet` / `public_rf_full.csv` — **9,600** RF-only rows (`4,800` Benign / `4,800` Jamming)
- `public_rf_train.parquet` / `public_rf_train.csv` — **6,720** rows (70%, grouped by `scenario_id`)
- `public_rf_val.parquet` / `public_rf_val.csv` — **1,440** rows (15%, grouped by `scenario_id`)
- `public_rf_test.parquet` / `public_rf_test.csv` — **1,440** rows (15%, grouped by `scenario_id`)
- `dataset_audit.md`, `public_rf_stats.json`, `rf_distribution.png`

> **Note:** Out of the box, Track B uses a clearly tagged `offline_rf_benchmark` fallback (zero synthetic IMU/PIR stitching) so everything runs reproducibly offline.

## 3. Plugging In External Public RF Datasets (`data/raw/`)
Place downloaded CSV/NPY exports into these gitignored folders and re-run `python -m track_b_decision_based.prepare_public_rf`:

| Adapter Folder | Source Dataset | Notes |
|---|---|---|
| `data/raw/hanegraaf_2026/` | Hanegraaf et al. (2026), *Weak-Jamming Detection in IEEE 802.11 Networks* ([arXiv:2505.19633](https://arxiv.org/abs/2505.19633)) | Place exported CSV feature tables |
| `data/raw/alhazbi_zenodo/` | Alhazbi et al. (2022), *A Dataset of IQ samples in Indoor Jamming Scenarios* ([Zenodo 10.5281/zenodo.7119040](https://zenodo.org/records/7119040)) | Place summary CSVs or windowed `.npy` IQ shards (full Zenodo archive is 118.5 GB) |
| `data/raw/wifispectraljam/` | *WiFiSpectralJam* ([arXiv:2608.15728](https://arxiv.org/abs/2608.15728), [Kaggle](https://www.kaggle.com/datasets/daniaherzalla/radio-frequency-jamming)) | Place derived spectral-summary CSVs |
| `data/raw/generic_rf/` | Any standard RF jamming CSV benchmark | Auto-maps common RSSI/noise/SNR/retry/PDR/jitter/label column aliases |
