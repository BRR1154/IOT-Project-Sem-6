# Mode 2 — Standalone ESP32 Sensor Fusion & TinyML Fallback

![Verified ESP-WROOM-32 Dual-I2C Hardware Bench](../../docs/assets/esp32_dual_i2c_bench.png)

Single-ESP32 (**IETE CBE / JRM Tech ESP-WROOM-32**) deployment verified **4/4 PASS** on dual hardware I2C buses, reading all 4 sensors directly, running callback-safe Wi-Fi CSI + real passive beacon jitter + `model_lgbm.h` natively in C99, applying the **split-conformal 3-way uncertainty gate** (`CONFORMAL_Q_HAT`), running **SensorWatchdog** parity, performing adaptive `Ch 1 / 6 / 11` failover, and logging 16-byte SHA-256 hash-chained forensic records to AT24C32 EEPROM (`mbedtls/sha256.h`).

## Verified Dual-I2C Bench Wiring Map
| Module | Bus / Pin | Address / Spec |
|---|---|---|
| **DS3231 RTC** (ZS-042) | `Wire` — `GPIO 21` (SDA), `GPIO 19` (SCL) | I2C `0x68` (UTC epoch; synced via `SETTIME` when no CR2032 cell) |
| **AT24C32 EEPROM** (ZS-042) | `Wire` — `GPIO 21` (SDA), `GPIO 19` (SCL) | I2C `0x57` (32 B page, `6 ms` `t_WR`, 16-bit `[hi, lo]` addr) |
| **MPU6050 6-Axis IMU** (GY-521) | `Wire1` — `GPIO 13` (SDA), `GPIO 14` (SCL) | I2C `0x68` (auto-fallback to `0x69` on `Wire1`); **avoids `GPIO 12` (`MTDI` boot-strap pin)** |
| **HC-SR501 PIR** | `GPIO 27` (Digital IN) | `5 V` VCC, `3.3 V` logic OUT |

## Build & Flash

### PlatformIO (`huge_app.csv` partition included)
1. Export the Flash-safe compact TinyML header (`< 180 KB` `.o`, embeds `CONFORMAL_Q_HAT`):
   ```bash
   python -m edge.export_tinyml_c --compact
   ```
2. Flash and monitor at `921600` baud:
   ```bash
   # Classic ESP32 (ESP-WROOM-32)
   cd firmware/esp32_standalone && pio run -e esp32dev -t upload && pio device monitor -b 921600

   # ESP32-S3 DevKitC-1
   cd firmware/esp32_standalone && pio run -e esp32-s3-devkitc-1 -t upload && pio device monitor -b 921600
   ```

### Arduino IDE
1. Install **ESP32 by Espressif Systems** via Boards Manager.
2. Copy `firmware/esp32_standalone/src/main.cpp` into an Arduino sketch folder (e.g., `esp32_standalone.ino`) alongside `model_lgbm.h` (update `#include "../model_lgbm.h"` → `#include "model_lgbm.h"` if placed in the same folder).
3. Select **Board:** `ESP32 Dev Module`, **Partition Scheme:** `Huge APP (3MB No OTA/1MB SPIFFS)`, **Upload Speed:** `921600`.
4. Click **Upload**, then open Serial Monitor at **`921600` baud** with **Newline** line ending.

## Serial Protocol (`921600` baud)
- **Telemetry (10 Hz JSONL):** `t_ms`, `rtc_epoch`, `ch`, `rssi_dbm`, `noise_floor_dbm`, `retry_ratio`, `pdr`, `jitter_ms`, `csi_var`, `imu_accel_mag_g`, `imu_accel_var`, `imu_gyro_rms_dps`, `pir_state`, `pir_active_duration_s`, `state`, `conformal_decision`, `infer_us`, `free_heap`.
- **Host Commands:**
  - `SETTIME <unix_epoch>\n` — writes UTC BCD date/time registers (`0x00..0x06`) to DS3231.
  - `DUMP\n` — reads back and verifies all 16-byte SHA-256 hash-chained AT24C32 records.
  - `SCAN\n` — triggers an immediate passive `Ch 1 / 6 / 11` noise-floor health check.

## Direct Laptop Lab Capture (No Raspberry Pi Needed)
```bash
python -m edge.capture_lab_data --label Normal_Static --duration 180 --out data/lab/ \
  --mode esp32-standalone --port /dev/ttyUSB0 --baud 921600
```
Automatically sends `SETTIME <current_unix_epoch>\n` at session start and writes `UNIFIED_SCHEMA_COLUMNS` CSV rows into `data/lab/`.
