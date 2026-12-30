# Context-Aware Wi-Fi Jamming & RF Interference Detection

**Team-14-AIM-B** · 6th-Semester IoT Project · **Hardware Bench Verified (`main`)**  
Dual-mode edge node fusing Wi-Fi RF/CSI + 6-axis IMU + PIR to distinguish true RF jamming from benign indoor signal drops, featuring **strictly causal room-invariant 3 s features**, **split-conformal uncertainty gating**, **3-class jammer fingerprinting + multi-channel sweep refinement**, **tamper-evident SHA-256 hash-chained AT24C32 forensic logging**, and **adaptive Ch 1 / 6 / 11 failover**.

> **Legal & Safety Statement:** **100% legal & passive only.** Contains offline Sionna RT simulation, public RF dataset adapters, passive receive-only promiscuous/CSI counting, `iperf3` co-channel load proxy instructions, and defensive failover logic. Zero packet-injection, deauthentication, or RF-jamming transmission code exists anywhere in this repository.

---

## Dual-Mode Hardware Architecture

- **Mode 1 (Primary — Hybrid):** Raspberry Pi 3 (Python 3, `I2C-1` sensors, ML + conformal fusion, `nmcli` / `iw` failover) + **ESP32** over USB serial (`/dev/ttyUSB0` or `/dev/ttyACM0`, `921600` baud) running passive 2.4 GHz Wi-Fi CSI & promiscuous counting ([`firmware/esp32_probe/`](firmware/esp32_probe/README.md)). **Software simulator:** `edge/virtual_esp32_probe.py`.
- **Mode 2 (Fallback — Verified Standalone ESP32 Bench):** Single **IETE CBE / JRM Tech ESP-WROOM-32** wired **4/4 PASS** on dual hardware I2C buses (`Wire` + `Wire1`, strictly avoiding `GPIO 12` `MTDI` boot-strap pin), running callback-safe Wi-Fi CSI + compact pure-C99 LightGBM (`model_lgbm.h`, `111.76 KB` `.o`, `huge_app.csv` partition) + split-conformal gate (`CONFORMAL_Q_HAT`) + `SensorWatchdog` parity + `mbedtls/sha256.h` ledger ([`firmware/esp32_standalone/`](firmware/esp32_standalone/README.md)).

### Fixed Pin & Dual-I2C Address Map
| Module | Mode 1: Raspberry Pi 3 (+ ESP32 USB Probe) | Mode 2: Verified Standalone ESP32 Bench | Address / Spec |
|---|---|---|---|
| **DS3231 RTC** (ZS-042) | `I2C-1` (`GPIO 2` SDA / `GPIO 3` SCL) | `Wire` (`GPIO 21` SDA / `GPIO 19` SCL) | `0x68` (UTC epoch; `SETTIME` sync if no CR2032) |
| **AT24C32 EEPROM** (ZS-042) | `I2C-1` (`GPIO 2` SDA / `GPIO 3` SCL) | `Wire` (`GPIO 21` SDA / `GPIO 19` SCL) | `0x57` (32 B page, `6 ms` `t_WR`, 16-bit `[hi, lo]`) |
| **MPU6050 IMU** (GY-521) | `I2C-1` (`GPIO 2` SDA / `GPIO 3` SCL) | `Wire1` (`GPIO 13` SDA / `GPIO 14` SCL)* | Pi 3: `0x69` · ESP32: `0x68` (fallback `0x69`) |
| **HC-SR501 PIR** | BCM `GPIO 17` | `GPIO 27` | `5 V` VCC, `3.3 V` logic OUT |
| **Wi-Fi Telemetry** | `wlan0` (+ ESP32 USB probe @ `921600`) | Built-in 2.4 GHz passive promisc + CSI | Adaptive `Ch 1 / 6 / 11` failover |

*\*Strictly avoids `GPIO 12` (`MTDI` flash-voltage boot-strap pin).*

---

## Verified Software Freeze Evaluation (`2,438` Held-Out Windows, `25` Unseen Scenarios)

All models consume **strictly causal** (`test_strict_causality_no_future_peeking`: zero future peeking), room-invariant `3.0 s` (`30`-tick) features (**raw `rssi_dbm` excluded**).

| System | Accuracy | Macro-F1 | Jamming Recall | FPR (Mobility) | FPR (Shadowing) | FPR (Mob+Shad) | Mean CPU Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tier 1: RSSI Threshold | 0.274 | 0.190 | 0.513 | 0.358 | 0.621 | 0.482 | 0.001 ms |
| Tier 2: RF-Only ML (`pytorch_mlp_onnx`) | 0.443 | 0.354 | 1.000 | 0.000 | 0.000 | 0.000 | 0.535 ms |
| **Tier 3A: Track A Multimodal (`pytorch_mlp_onnx`)** | **1.000** | **1.000** | **1.000** | **0.000** | **0.000** | **0.000** | **0.530 ms** |
| **Tier 3B: Track B Hybrid (RF+Gate, 4-Class)** | **0.971** | **0.972** | **0.883** | **0.000** | **0.000** | **0.000** | **0.443 ms** |

### Key Quantitative Highlights
- **3-Class Jammer Fingerprinting (`constant`, `intermittent_or_sweeping`, `reactive`, JSR-invariant 3 s shape features):** Accuracy **`0.993`**, Macro-F1 **`0.993`** (`constant=1.000`, `intermittent_or_sweeping=0.992`, `reactive=0.983`). Multi-channel probe refiner (`refine_sweeping_from_probe`) upgrades sequential drops across `≥ 2` of `{1, 6, 11}` to `sweeping`: **PASS**.
- **Room-Shift Invariance (`+15 dBm` / `-15 dBm` on `rssi_dbm`):** Max accuracy drift **`0.00000`** (**PASS** — zero room-baseline overfitting).
- **RF Noise Robustness Curve (`robustness_curve.png`):** `σ=0, 1 dB` → `Acc=1.000` · `σ=2 dB` → `Acc=0.999` · `σ=3 dB` → `Acc=0.998` · `σ=5 dB` → `Acc=0.895`, with `Jamming Recall=1.000` and `Mob+Shad FPR=0.000` across every noise level!
- **Split-Conformal Uncertainty Gate (`alpha=0.05`, [`common/conformal.py`](common/conformal.py)):** `q_hat=0.0008` (also emitted as `CONFORMAL_Q_HAT` into `model_lgbm.h`), empirical coverage **`1.0000`**, borderline ticks routed to `SUSPICIOUS_PROBE` (`SCAN` + 1 s hold).
- **Compact TinyML C99 Export (`model_lgbm.h`, `--compact`):** `n_estimators=25`, `max_depth=4`, `num_leaves=10` → **`100.00%` accuracy / `0.000` FPR**, `gcc -O2` **`100.00%` parity**, max prob diff **`4.97e-11`**, **`.o` size `111.76 KB`** (`< 180 KB` Flash budget, header `124.69 KB`).
- **Hardware Security Stress Tests:** PIR `> 4.5 s` timeout **PASS** · Physics-Aware Mobility Override **PASS** · AT24C32 1-bit SHA-256 tamper detection **PASS**.
- **Persisted Run Logs & CI:** Full end-to-end report saved in [`evaluation/results/full_run_report.md`](evaluation/results/full_run_report.md); GitHub Actions [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs `pytest -v` (**34/34 passed**) + `python -m edge.demo_review1` on every push to `main`.

---

## Quickstart

### 1st-Review Software-Only Live Demo (No Hardware Needed)
```bash
python -m edge.demo_review1
```

### Mode 1 — Hybrid Raspberry Pi 3 + ESP32 Probe
```bash
# Desktop / CI setup
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch
uv pip install --python .venv/bin/python -r requirements.txt

# Flash ESP32 passive CSI probe (PlatformIO or Arduino IDE — see firmware/esp32_probe/README.md)
cd firmware/esp32_probe && pio run -e esp32dev -t upload

# Run Raspberry Pi 3 daemon (auto-detects /dev/ttyUSB* or /dev/ttyACM* @ 921600 baud)
pip install -r requirements-pi3.txt
export BACKUP_PROFILES_JSON='{"1":"LabBackup-Ch1","6":"LabBackup-Ch6","11":"LabBackup-Ch11"}'
python3 -m edge.pi3_runtime --mode live --track hybrid

# Audit live or dumped AT24C32 forensic ledger
python3 -m edge.verify_eeprom_ledger --live
```

### Mode 2 — Verified Standalone ESP32 Bench
```bash
# Export compact Flash-safe C99 header (<180 KB .o + CONFORMAL_Q_HAT) & verify gcc parity
python -m edge.export_tinyml_c --compact
pytest tests/test_tinyml_parity.py -v -s

# Flash with huge_app.csv partition (PlatformIO or Arduino IDE — see firmware/esp32_standalone/README.md)
cd firmware/esp32_standalone && pio run -e esp32dev -t upload
pio device monitor -b 921600
```
**Standalone serial commands (`921600` baud):**
- `SETTIME <unix_epoch>\n` — sync DS3231 UTC registers (useful without a CR2032 coin cell)
- `DUMP\n` — read back & verify the entire 16-byte SHA-256 hash-chained AT24C32 ledger
- `SCAN\n` — trigger an immediate passive `Ch 1 / 6 / 11` noise-floor health check

### Direct Lab Capture & Sim-to-Real Evaluation
```bash
# Direct laptop -> standalone ESP32 capture (auto-sends SETTIME)
python -m edge.capture_lab_data --label Normal_Static --duration 180 --out data/lab/ \
  --mode esp32-standalone --port /dev/ttyUSB0 --baud 921600

# Pi 3 live capture or offline virtual dry-run
python -m edge.capture_lab_data --label Normal_Static --duration 180 --out data/lab/ --mode live
python -m evaluation.eval_lab_sim2real --lab-dir data/lab/
```

See [`data/README.md`](data/README.md) for included Track A & Track B CSV/Parquet datasets and [`evaluation/results/ablation_summary.md`](evaluation/results/ablation_summary.md) for full benchmark reports and plots.