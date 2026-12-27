# Context-Aware Wi-Fi Jamming & RF Interference Detection

**Team-14-AIM-B** · 6th-Semester IoT Project  
Dual-mode edge node performing multimodal sensor fusion (Wi-Fi RF/CSI + 6-axis IMU + PIR) to distinguish true RF jamming from benign indoor signal drops, with **tamper-evident SHA-256 hash-chained AT24C32 forensic logging** and **adaptive Ch 1 / 6 / 11 failover**.

> **Legal & Safety Statement:** **100% legal & passive only.** Contains offline Sionna RT simulation, public RF dataset adapters, passive receive-only promiscuous/CSI counting, and defensive failover logic. Zero packet-injection, deauthentication, or RF-jamming transmission code exists anywhere in this repository.

---

## Dual-Mode Hardware Architecture

- **Mode 1 (Primary — Hybrid):** Standalone **Raspberry Pi 3** (Python 3, I2C sensors, ML fusion, `nmcli` / `iw` failover) + **ESP32** over USB serial (`/dev/ttyUSB0` or `/dev/ttyACM0`, `921600` baud) acting as a passive 2.4 GHz Wi-Fi CSI & promiscuous 802.11 sniffer and `Ch 1/6/11` channel-health probe (`firmware/esp32_probe/`).
- **Mode 2 (Fallback — Standalone ESP32):** Single ESP32 reading the same 4 sensors on 3.3 V I2C/GPIO (`Wire.begin(21, 22)`), running the exported pure-C99 LightGBM TinyML model (`firmware/esp32_standalone/model_lgbm.h`), and writing identical SHA-256 hash-chained records via `mbedtls/sha256.h` (`firmware/esp32_standalone/`).

### Fixed Pin & I2C Address Map
| Module | Raspberry Pi 3 (Mode 1) | ESP32 (Mode 2) | Address / Spec |
|---|---|---|---|
| MPU6050 6-Axis IMU | I2C Bus 1 (`GPIO 2/3`) | `GPIO 21` (SDA) / `GPIO 22` (SCL) | `0x69` (`AD0=HIGH`) |
| DS3231 RTC | I2C Bus 1 (`GPIO 2/3`) | `GPIO 21` (SDA) / `GPIO 22` (SCL) | `0x68` (UTC epoch) |
| AT24C32 EEPROM | I2C Bus 1 (`GPIO 2/3`) | `GPIO 21` (SDA) / `GPIO 22` (SCL) | `0x57` (32 B page, `6 ms` `t_WR`, 16-bit `[hi, lo]`) |
| HC-SR501 PIR | BCM `GPIO 17` | `GPIO 27` | `5 V` VCC, `3.3 V` logic OUT |
| Wi-Fi Telemetry | `wlan0` (+ ESP32 USB probe) | Built-in 2.4 GHz STA/promisc | Adaptive `Ch 1 / 6 / 11` failover |

### 16-Byte SHA-256 Hash-Chained Forensic Record (`<IBBBBBBBB4s`)
Identical byte-for-byte in Python (`common/hardware.py`) and C (`firmware/esp32_standalone/src/main.cpp`):
- `rtc_epoch` (`uint32`, 4 B) · `event_code` (`uint8`, `0=BOOT, 1=CONFIRMED_JAMMING, 2=CHANNEL_HOP, 3=SENSOR_FAULT`) · `jammer_type` (`uint8`, `0..4`) · `ch_before` (`uint8`) · `ch_after` (`uint8`) · `snr_drop_x2` (`uint8`, `0.5 dB` step) · `flags` (`uint8`: `PIR_TIMEOUT`, `MOBILITY_OVERRIDE`, `ESP32_CSI_ACTIVE`, `SENSOR_DEGRADED`, `PIR_ACTIVE`, `CHANNEL_HOP_OK`) · `seq_lo` (`uint8`) · `reserved` (`uint8`, `0x00`) · `chain_hash` (`4 B`: `SHA256(prev_chain_hash_4B || record_first_12B)[:4]`, genesis `00000000`).

---

## Verified Phase 1 & Phase 2 Evaluation Results

Evaluated on **2,351** held-out 10 Hz windows across **24** unseen scenarios (strict `scenario_id` group split, stratified by `(label, jammer_type)`). **Raw `rssi_dbm` is excluded**; all models use room-invariant EWMA deltas + strictly causal `3.0 s` (`30`-tick) temporal features.

| System | Accuracy | Macro-F1 | Jamming Recall | FPR (Mobility) | FPR (Shadowing) | FPR (Mob+Shad) | Mean CPU Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tier 1: RSSI Threshold | 0.205 | 0.089 | 1.000 | 0.887 | 0.993 | 0.927 | 0.000 ms |
| Tier 2: RF-Only ML (`pytorch_mlp_onnx`) | 0.510 | 0.389 | 1.000 | 0.001 | 0.000 | 0.001 | 0.578 ms |
| **Tier 3A: Track A Multimodal (`pytorch_mlp_onnx`)** | **1.000** | **1.000** | **1.000** | **0.000** | **0.000** | **0.000** | **0.502 ms** |
| **Tier 3B: Track B Hybrid (RF+Gate)** | 0.487 | 0.374 | **0.883** | **0.000** | **0.000** | **0.000** | **0.368 ms** |

- **Per-Jammer Detection Recall (Tier 3A):** `constant=1.000` · `periodic=1.000` · `reactive=1.000` · `sweeping=1.000`
- **Before → After Recall Gain:** Track A `0.769 → 1.000` · Track B `0.473 → 0.883`
- **Secondary Jammer-Type Classifier:** Accuracy `0.735`, Macro-F1 `0.645` (`constant=1.000`, `periodic=1.000`, `reactive=0.942`, `sweeping=0.000`)
- **TinyML C99 Export (`model_lgbm.h` via `m2cgen`):** **100.00% parity**, max probability diff **`4.70e-11`**, compiled `.o` size **`348.62 KB`**
- **Stress Tests:** PIR `> 4.5 s` anti-evasion timeout **PASS** · Physics-Aware Mobility Override **PASS** · AT24C32 1-bit tamper detection **PASS** · `pytest`: **28/28 passed**

---

## Setup Instructions

### Mode 1 — Hybrid Raspberry Pi 3 + ESP32 Probe
```bash
# 1. Desktop / Training Environment
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch
uv pip install --python .venv/bin/python -r requirements.txt

# 2. Flash ESP32 passive CSI probe (PlatformIO)
cd firmware/esp32_probe && pio run -e esp32dev -t upload

# 3. On Raspberry Pi 3 (connect ESP32 over USB -> /dev/ttyUSB0 or /dev/ttyACM0)
pip install -r requirements-pi3.txt
export BACKUP_PROFILES_JSON='{"1":"LabBackup-Ch1","6":"LabBackup-Ch6","11":"LabBackup-Ch11"}'
python3 -m edge.pi3_runtime --mode live --track hybrid

# Audit tamper-evident AT24C32 forensic ledger
python3 -m edge.verify_eeprom_ledger --live
```

### Mode 2 — Standalone ESP32 Fallback
```bash
# 1. (Re)export dependency-free C99 LightGBM header & verify gcc parity
python -m edge.export_tinyml_c
pytest tests/test_tinyml_parity.py -v -s

# 2. Flash Mode 2 Standalone ESP32 firmware (PlatformIO)
cd firmware/esp32_standalone && pio run -e esp32dev -t upload
pio device monitor -b 921600   # send DUMP\n to verify AT24C32 SHA-256 hash chain
```

### Reproducible Evaluation & Data Commands
```bash
python -m track_b_decision_based.download_public_rf   # Check/guide external datasets
python -m track_a_synthetic.train_track_a             # Retrain Track A + jammer-type model
python -m track_b_decision_based.train_stage1_rf      # Retrain Track B Stage-1 models
python -m evaluation.run_ablation                     # Regenerate 3-tier ablation & plots
pytest -v                                             # Run all 28 unit, parity & security tests
```

See [`data/README.md`](data/README.md) for included Track A & Track B CSV/Parquet datasets and external public dataset adapters.