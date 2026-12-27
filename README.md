# Context-Aware Wi-Fi Jamming & RF Interference Detection on Raspberry Pi 3

**Team-14-AIM-B** · 6th-Semester IoT Project  
Standalone **Raspberry Pi 3 (Embedded Linux, Python 3)** edge node performing multimodal sensor fusion to distinguish true RF jamming from benign indoor Wi-Fi signal drops caused by device mobility or human-body shadowing.

> **Legal & Safety Statement:** This repository contains **100% legal offline simulation, dataset harmonization, read-only Wi-Fi telemetry queries, and defensive channel-hopping logic only**. No over-the-air jamming, packet injection, or deauthentication scripts exist anywhere in this codebase.

---

## Hardware Architecture (Standalone Raspberry Pi 3 Only)

| Subsystem | Interface / Bus | Address / Pin | Role |
|---|---|---|---|
| Built-in 2.4 GHz Wi-Fi | `wlan0` | Ch 1 (`2412 MHz`) → Ch 11 (`2462 MHz`) | Read-only RF telemetry & defensive channel hop |
| MPU6050 6-Axis IMU | I2C Bus 1 | `0x69` (`AD0` pulled HIGH) | Motion detection (avoids collision with DS3231 at `0x68`) |
| HC-SR501 PIR Sensor | Digital GPIO (BCM) | `GPIO 17` | Human-presence / body-shadowing trigger (`2–4 s` hold) |
| DS3231 RTC | I2C Bus 1 | `0x68` | Battery-backed UTC timestamps for offline forensics |
| AT24C32 EEPROM | I2C Bus 1 | `0x57` | 4 KB ring buffer storing 16-byte CRC-8 forensic records |

### Exact 4 Operational Classes
| Label | Class Name | Edge Action |
|---:|---|---|
| `0` | `Normal_Static` | Idle |
| `1` | `Device_Mobility` | Suppress Alert |
| `2` | `Human_Shadowing` | Suppress Alert |
| `3` | `Confirmed_Jamming` | Defensive `wlan0` hop (`Ch 1 → Ch 11`) + 16-byte AT24C32 EEPROM forensic log |

---

## Unified 10 Hz Multimodal Feature Schema

Synchronized `100 ms` (`10 Hz`) sliding-window records (`1 s` window = `10` samples):
- **RF Features (8):** `rssi_dbm`, `delta_rssi_db`, `rssi_rolling_std`, `noise_floor_dbm`, `snr_db`, `packet_retry_rate`, `pdr`, `jitter_ms`
- **Physical Context Features (5):** `imu_accel_mag_g`, `imu_accel_var`, `imu_gyro_rms_dps`, `pir_state` (`0/1`), `pir_active_duration_s`
- **Metadata & Label (5):** `timestamp_s`, `scenario_id`, `jammer_type` (`none`, `constant`, `periodic`, `reactive`, `sweeping`), `jsr_db`, `label` (`0–3`)

---

## Dual Ready-to-Run Pipelines

### Track A — Synthetic Physics + Structured Data (`track_a_synthetic/`)
1. **`sionna_rf_sim.py`**: 2.412 GHz indoor room ray-tracing anchor via **NVIDIA Sionna RT (`sionna-rt`)** on CPU/GPU (with automatic pure-NumPy 7-ray image-method fallback). Couples RX kinematics directly to `MPU6050` acceleration/gyroscope traces (`λ/2 ≈ 6.22 cm` multipath fading), dielectric human-body LoS shadowing (`6–15 dB` dip) to `HC-SR501` `2–4 s` PIR pulses, and four legal mathematical jamming models (**Constant AWGN**, **Periodic 30–60%**, **Reactive**, **Sweeping**) across JSR `-5 dB` to `+15 dB`.
2. **`nemo_dd_pipeline.py`**: **NVIDIA NeMo Data Designer (`data-designer`)** `DataDesignerConfigBuilder` with `SamplerColumnConfig` diversity (room geometry, wall materials, baseline RSSI `-72` to `-45 dBm`), `@dd.custom_column_generator`, and `ValidationColumnConfig` (`LocalCallableValidatorParams`) physics QA gates. Exports balanced `12,000+` row Parquet + CSV files with leak-free `scenario_id`-grouped `70/15/15` splits, `dataset_audit.md`, and diagnostic plots.
3. **`train_track_a.py`**: Trains and benchmarks **Random Forest**, **LightGBM**, and compact **PyTorch MLP** (exported to `.pt` and `.onnx` for Raspberry Pi 3).

### Track B — Decision-Based / Two-Stage Hybrid (`track_b_decision_based/`)
1. **`prepare_public_rf.py`**: Ingestion adapters and room-invariant RF harmonizer supporting:
   - **Hanegraaf et al. (2026)** IEEE 802.11 weak-jamming dataset (`data/raw/hanegraaf_2026/`)
   - **Alhazbi et al. (2022)** Zenodo `10.5281/zenodo.7119040` (`data/raw/alhazbi_zenodo/`)
   - **WiFiSpectralJam (2026)** `arXiv:2608.15728` (`data/raw/wifispectraljam/`)
   - Generic RF jamming CSV benchmarks (`data/raw/generic_rf/`)
   - Clearly tagged offline RF-only fallback benchmark when `data/raw/` is empty.
2. **`train_stage1_rf.py`**: Calibrated Stage-1 RF-only anomaly detectors (**Random Forest**, **LightGBM**, **PyTorch 1D-MLP**, and **PyTorch Benign-Only Autoencoder**).
3. **`context_gate.py`**: Deterministic Stage-2 physical-context state machine:
   - `rf_anomaly_prob < T_rf` → `Normal_Static`
   - `imu_moving` → `Device_Mobility` (Suppress)
   - `pir_active` AND `anomaly_duration_s ≤ 4.5 s` → `Human_Shadowing` (Suppress)
   - Quiet for `≥ 1.5 s`, OR anomaly persists **`> 4.5 s`** (anti-evasion PIR timeout override) → `Confirmed_Jamming` → `channel_hop(1 → 11)` + 16-byte CRC-8 `AT24C32 EEPROM` record.

---

## Repository Layout

```text
IOT-Project-Sem-6/
├── common/                 # Unified schema, Pi 3 HAL/pinmap/16B EEPROM, features, metrics
├── track_a_synthetic/      # Sionna RT + NeMo Data Designer + RF/LightGBM/PyTorch MLP
├── track_b_decision_based/ # Public RF adapters + Stage-1 ML + Stage-2 Context Gate
├── evaluation/             # Shared 3-tier ablation, confusion matrices & latency benchmarks
├── edge/                   # Standalone Raspberry Pi 3 runtime (mock & real I2C/GPIO)
├── scripts/run_all.sh      # One-command reproducible end-to-end pipeline runner
└── tests/                  # Pytest unit, physics, anti-evasion, and schema verification
```

---

## Quickstart

```bash
# Desktop / Research Workstation (using uv)
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch
uv pip install --python .venv/bin/python -r requirements.txt

# Run the complete pipeline (Track A + Track B + 3-Tier Ablation + Tests)
bash scripts/run_all.sh

# Raspberry Pi 3 Edge Deployment (lightweight dependencies only)
pip install -r requirements-pi3.txt
python3 -m edge.pi3_runtime --mode pi3 --print-pinmap
```

## Verified 3-Tier Benchmark Summary

Evaluated on **2,351** held-out 10 Hz windows across **24** unseen scenarios (strict `scenario_id` group split, zero leakage):

| System | Accuracy | Macro-F1 | Jamming Recall | FPR (Mobility) | FPR (Shadowing) | FPR (Mob+Shad) | Mean Latency (CPU) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tier 1: RSSI Threshold (`≤ -48.00 dBm`) | 0.145 | 0.066 | 0.704 | 0.887 | 0.993 | 0.927 | 0.000 ms |
| Tier 2: RF-Only ML (`random_forest`) | 0.419 | 0.299 | 0.571 | 0.050 | 0.028 | 0.042 | 10.640 ms |
| Tier 3A: Track A Multimodal (`lightgbm`) | **0.949** | **0.945** | **0.769** | **0.000** | **0.000** | **0.000** | **1.250 ms** |
| Tier 3B: Track B Hybrid (RF+Gate) | 0.419 | 0.324 | 0.473 | **0.000** | **0.000** | **0.000** | 10.450 ms |

- **Anti-Evasion PIR Timeout Test (`> 4.5 s`):** **PASS** (suppressed at `3.0 s` as `Human_Shadowing`, confirmed after `4.5 s`, hopped `wlan0` `Ch 1 → Ch 11`, wrote 16-byte CRC-8 `AT24C32` record).
- Reproduce anytime with `python -m evaluation.run_ablation` (or `bash scripts/run_all.sh`). Generated artifacts live in `evaluation/results/` (`ablation_summary.md`, `ablation_results.json`, `confusion_matrices.png`, `latency_comparison.png`).