# Mode 1 — ESP32 Passive 2.4 GHz Wi-Fi CSI & Promiscuous Probe

Streams passive 10 Hz JSONL RF + CSI telemetry over USB serial (`921600` baud) to the **Raspberry Pi 3** (`edge/pi3_runtime.py --mode live`).

## Safety / Legality
100% passive receive-only (`esp_wifi_set_promiscuous` + `esp_wifi_set_csi_rx_cb`). Contains zero packet-injection or deauth-transmission logic.

## Build & Flash (PlatformIO)
```bash
# Classic ESP32 DevKit
pio run -e esp32dev -t upload && pio device monitor -b 921600

# ESP32-S3 DevKitC-1
pio run -e esp32-s3-devkitc-1 -t upload && pio device monitor -b 921600
```

## Serial Protocol (`921600` baud)
- Output (10 Hz JSONL): `rssi_dbm`, `rssi_min`, `noise_floor_dbm`, `retry_ratio`, `deauth_cnt`, `jitter_ms`, `csi_var`, `ch_scores: {"1", "6", "11"}`
- Host commands: `SCAN\n` (immediate Ch 1/6/11 passive health sweep), `CH 1\n` / `CH 6\n` / `CH 11\n` (set home channel)
