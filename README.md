# Context-Aware Wi-Fi Jamming & RF Interference Detection

**Team-14-AIM-B** · 6th-Semester IoT Project · **Hardware Bench Verified + Anti-Shortcut Hardened (`main`)**  
Dual-mode edge node fusing Wi-Fi RF/CSI + 6-axis IMU + PIR to distinguish true RF jamming from benign indoor signal drops, featuring **realistic multi-state & compound scenarios (36,000 rows, zero trivial shortcuts)**, **strictly causal room-invariant 3 s features**, **split-conformal uncertainty gating (`4.11%` borderline routing)**, **3-class jammer fingerprinting + sequential multi-channel sweep refinement**, **tamper-evident SHA-256 hash-chained AT24C32 forensic logging**, and **adaptive Ch 1 / 6 / 11 failover**.

> **Legal & Safety Statement:** **100% legal & passive only.** Contains offline Sionna RT simulation, public RF dataset adapters, passive receive-only promiscuous/CSI counting, `iperf3` co-channel load proxy instructions, and defensive failover logic. Zero packet-injection, deauthentication, or RF-jamming transmission code exists anywhere in this repository.

---

## Verified Standalone ESP32 Dual-I2C Bench (`4/4 PASS`)

![Verified ESP-WROOM-32 Dual-I2C Hardware Bench](docs/assets/esp32_dual_i2c_bench.png)

- **Mode 1 (Primary — Hybrid):** Raspberry Pi 3 (Python 3, `I2C-1` sensors, ML + conformal fusion, `nmcli` / `iw` failover) + **ESP32** over USB serial (`/dev/ttyUSB0` or `/dev/ttyACM0`, `921600` baud) running passive 2.4 GHz Wi-Fi CSI & promiscuous counting ([`firmware/esp32_probe/`](firmware/esp32_probe/README.md)). **Software simulator:** `edge/virtual_esp32_probe.py`.
- **Mode 2 (Fallback — Verified Standalone ESP32 Bench):** Single **IETE CBE / JRM Tech ESP-WROOM-32** wired **4/4 PASS** on dual hardware I2C buses (`Wire` + `Wire1`, strictly avoiding `GPIO 12` `MTDI` boot-strap pin), running callback-safe Wi-Fi CSI + real passive beacon IAT jitter + compact pure-C99 LightGBM (`model_lgbm.h`, `165.41 KB` `.o`, `huge_app.csv` partition) + split-conformal gate (`CONFORMAL_Q_HAT`) + `SensorWatchdog` parity + `mbedtls/sha256.h` ledger ([`firmware/esp32_standalone/`](firmware/esp32_standalone/README.md)).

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

## Verified Hardened Evaluation (`5,760` Held-Out Windows, `32` Unseen Multi-State Scenarios)

Every scenario (`200 × 18.0 s = 36,000` 10 Hz rows) begins with a **mandatory `3.0 s` quiet lead-in**, includes **hard negatives** (benign PIR triggers + desk bumps/micro-vibrations), **compound attacks** (PIR evasion + simultaneous Mobility+Jamming), **low-JSR stealth jamming (`-3 to +4 dB`)**, and realistic `1–2 dB` ambient RF noise + PIR bounce.

| System | Accuracy | Macro-F1 | Jamming Recall | FPR (Mobility) | FPR (Shadowing) | FPR (Mob+Shad) | Mean CPU Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| Trivial 3-Line Rule Shortcut (`pir/gyro/burst`) | 0.761 | — | — | — | — | — | — |
| Tier 1: RSSI Threshold | 0.380 | 0.171 | 0.096 | 0.182 | 0.378 | 0.272 | 0.000 ms |
| Tier 2: RF-Only ML (`pytorch_mlp_onnx`) | 0.663 | 0.429 | 0.998 | 0.000 | 0.000 | 0.000 | 0.638 ms |
| **Tier 3A: Track A Multimodal (`lightgbm`)** | **0.982** | **0.980** | **1.000** | **0.000** | **0.000** | **0.000** | **1.246 ms** |
| **Tier 3B: Track B Hybrid (RF+Gate, 4-Class)** | **0.875** | **0.859** | **0.824** | **0.000** | **0.000** | **0.000** | **0.373 ms** |

### Anti-Shortcut, Robustness & Uncertainty Highlights
- **Anti-Shortcut Audit ([`tests/test_no_trivial_shortcuts.py`](tests/test_no_trivial_shortcuts.py)):**
  - Trivial 3-line rule accuracy **`0.7611`** (`< 0.85` ✅) — multimodal ML beats it by **`+0.221`** (`lightgbm`) / **`+0.199`** (`pytorch_mlp_onnx`) with **`0.000` Mob+Shad FPR**!
  - Positive fade sign after 3 s quiet lead-in: `Human_Shadowing = +4.27 dB`, `Device_Mobility = +1.33 dB` (both `> +1.0 dB` ✅).
  - Non-zero feature co-occurrence: `pir == 1` in `Normal_Static` (`154`) & `Confirmed_Jamming` (`380`); high `imu_accel_var` in `Device_Mobility` (`458`) & `Confirmed_Jamming` (`254`) ✅.
- **3-Class Jammer Fingerprinting (JSR-invariant 3 s shape features):** Accuracy **`0.970`**, Macro-F1 **`0.967`** (`constant=0.962`, `intermittent_or_sweeping=0.980`, `reactive=0.976`). Sequential-only `refine_sweeping_from_probe()` rejects simultaneous wideband collapses: **PASS**.
- **Room-Shift Invariance (`+15 dBm` / `-15 dBm` on `rssi_dbm`):** Max accuracy drift **`0.00000`** (**PASS**).
- **RF Noise Robustness Curve (`robustness_curve.png`):** `σ=0 dB` → `0.982` · `σ=1 dB` → `0.958` · `σ=2 dB` → `0.908` · `σ=3 dB` → `0.834` · `σ=5 dB` → `0.476` (`Jamming Recall=1.000` at every noise level).
- **Split-Conformal Uncertainty Gate (`alpha=0.05`, [`common/conformal.py`](common/conformal.py)):** `q_hat=0.0899` (`prob_threshold=0.9101`), empirical coverage **`0.9934`**, avg set size **`1.041`**, **`4.11%`** borderline ticks safely routed to **`SUSPICIOUS_PROBE`** (`SCAN` + 1 s hold)!
- **Compact TinyML C99 Export (`model_lgbm.h`, `--compact`):** `n_estimators=25`, `max_depth=4`, `num_leaves=10` → **`98.2%` accuracy / `1.000` JamRec / `0.000` FPR**, `gcc -O2` **`100.00%` parity**, max prob diff **`5.00e-11`**, **`.o` size `165.41 KB`** (`< 180 KB` Flash budget, header `127.11 KB`, embeds `CONFORMAL_Q_HAT`).
- **Hardware Security Stress Tests:** PIR `> 4.5 s` timeout **PASS** · Physics-Aware Mobility Override **PASS** · AT24C32 1-bit SHA-256 tamper detection **PASS**.
- **Persisted Run Logs & CI:** Full report in [`evaluation/results/full_run_report.md`](evaluation/results/full_run_report.md); GitHub Actions [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs `pytest -v` (**38/38 passed**) + `python -m edge.demo_review1` on every push to `main`.

---

## Quickstart

### 1st-Review Software-Only Live Demo (No Hardware Needed)
```bash
python -m edge.demo_review1
```

### Mode 1 — Hybrid Raspberry Pi 3 + ESP32 Probe
```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch
uv pip install --python .venv/bin/python -r requirements.txt

cd firmware/esp32_probe && pio run -e esp32dev -t upload

pip install -r requirements-pi3.txt
export BACKUP_PROFILES_JSON='{"1":"LabBackup-Ch1","6":"LabBackup-Ch6","11":"LabBackup-Ch11"}'
python3 -m edge.pi3_runtime --mode live --track hybrid
python3 -m edge.verify_eeprom_ledger --live
```

### Mode 2 — Verified Standalone ESP32 Bench
```bash
python -m edge.export_tinyml_c --compact
pytest tests/test_tinyml_parity.py -v -s
cd firmware/esp32_standalone && pio run -e esp32dev -t upload && pio device monitor -b 921600
```
**Standalone serial commands (`921600` baud):** `SETTIME <unix_epoch>\n` · `DUMP\n` · `SCAN\n`

### Direct Lab Capture & Sim-to-Real Evaluation
```bash
python -m edge.capture_lab_data --label Normal_Static --duration 180 --out data/lab/ \
  --mode esp32-standalone --port /dev/ttyUSB0 --baud 921600
python -m evaluation.eval_lab_sim2real --lab-dir data/lab/
```

See [`data/README.md`](data/README.md) for datasets and [`evaluation/results/ablation_summary.md`](evaluation/results/ablation_summary.md) for full benchmark reports and plots.