# Mode 1 — ESP32 Passive 2.4 GHz Wi-Fi CSI & Promiscuous Probe

Streams passive 10 Hz JSONL RF + CSI telemetry over USB serial (`921600` baud) to the **Raspberry Pi 3** (`edge/pi3_runtime.py --mode live`).

## Safety / Legality
100% passive receive-only (`esp_wifi_set_promiscuous` + `esp_wifi_set_csi_rx_cb`). Contains zero packet-injection or deauth-transmission logic. Wi-Fi callbacks use **integer-only math** with no `IRAM_ATTR` and task-level `portENTER_CRITICAL`/`portEXIT_CRITICAL`.

## Mode 1 Hardware Context
- **Raspberry Pi 3:** `I2C-1` (`GPIO 2` SDA / `GPIO 3` SCL) for MPU6050 (`0x69`), DS3231 (`0x68`), AT24C32 (`0x57`); BCM `GPIO 17` for HC-SR501 PIR.
- **ESP32 Probe:** Connected solely over USB serial (`/dev/ttyUSB0` or `/dev/ttyACM0`, `921600` baud) — no sensor wiring needed on the probe board.

## Build & Flash

### PlatformIO
```bash
# Classic ESP32 DevKit (ESP-WROOM-32)
cd firmware/esp32_probe && pio run -e esp32dev -t upload && pio device monitor -b 921600

# ESP32-S3 DevKitC-1
cd firmware/esp32_probe && pio run -e esp32-s3-devkitc-1 -t upload && pio device monitor -b 921600
```

### Arduino IDE
1. Install **ESP32 by Espressif Systems** via Boards Manager.
2. Open `firmware/esp32_probe/src/main.cpp` as `esp32_probe.ino`.
3. Select **Board:** `ESP32 Dev Module` (or `ESP32S3 Dev Module`), **Upload Speed:** `921600`, upload, and monitor at **`921600` baud**.

## Serial Protocol (`921600` baud)
- **Output (10 Hz JSONL):** `t_ms`, `ch`, `rssi_dbm`, `rssi_min`, `noise_floor_dbm`, `retry_ratio`, `deauth_cnt`, `jitter_ms`, `csi_var`, `ch_scores: {"1", "6", "11"}`.
- **Host Commands:**
  - `SCAN\n` — immediate passive `Ch 1 / 6 / 11` health sweep.
  - `CH 1\n` / `CH 6\n` / `CH 11\n` — set home monitoring channel.
