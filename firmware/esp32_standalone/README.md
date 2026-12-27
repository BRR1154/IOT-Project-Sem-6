# Mode 2 — Standalone ESP32 Sensor Fusion & TinyML Fallback

Single-ESP32 deployment reading all 4 sensors directly over 3.3 V I2C/GPIO, running `model_lgbm.h` natively in C99, performing adaptive `Ch 1 / 6 / 11` failover, and logging 16-byte SHA-256 hash-chained forensic records to AT24C32 EEPROM (`mbedtls/sha256.h`).

## Wiring Map (ESP32)
| Module | Bus / Pin | Address / Notes |
|---|---|---|
| MPU6050 IMU | `GPIO 21` (SDA), `GPIO 22` (SCL) | I2C `0x69` (`AD0` pulled HIGH) |
| DS3231 RTC | `GPIO 21` (SDA), `GPIO 22` (SCL) | I2C `0x68` |
| AT24C32 EEPROM | `GPIO 21` (SDA), `GPIO 22` (SCL) | I2C `0x57` (32 B page, `6 ms` `t_WR`) |
| HC-SR501 PIR | `GPIO 27` | `5 V` VCC, `3.3 V` logic OUT |

## Build & Flash (PlatformIO)
1. Ensure `model_lgbm.h` is freshly exported from Track A:
   ```bash
   python -m edge.export_tinyml_c
   ```
2. Flash and monitor at `921600` baud:
   ```bash
   pio run -e esp32dev -t upload && pio device monitor -b 921600
   ```
3. Send `DUMP\n` over serial to read back and verify the entire AT24C32 SHA-256 hash chain.
