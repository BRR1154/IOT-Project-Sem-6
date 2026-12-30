/*
 * Team-14-AIM-B — Mode 2 Standalone ESP32 Sensor Fusion + TinyML Fallback Firmware
 *
 * Verified Dual-I2C Hardware Bench Pinout (IETE CBE / JRM Tech ESP-WROOM-32, 4/4 PASS):
 *   - Bus 0 (Wire,  GPIO 21 SDA / GPIO 19 SCL):
 *       ZS-042 module — DS3231 RTC (0x68) + AT24C32 EEPROM (0x57, 32 B page, 6 ms t_WR)
 *   - Bus 1 (Wire1, GPIO 13 SDA / GPIO 14 SCL — strictly avoiding GPIO 12 MTDI boot-strap):
 *       GY-521 MPU6050 6-axis IMU (0x68, auto-fallback check to 0x69 on Wire1)
 *   - Digital Input (GPIO 27):
 *       HC-SR501 PIR (5 V VCC, 3.3 V logic OUT)
 *
 * On-Device Intelligence (full parity with Raspberry Pi 3 Mode 1):
 *   - Callback-safe passive Wi-Fi promiscuous + integer-only CSI rx callback (no IRAM_ATTR,
 *     no double, no sqrt in callbacks; float csi_var & beacon jitter computed in loop())
 *   - 30-tick (3.0 s @ 10 Hz) causal ring buffer & quiet-gated EWMA room auto-zeroing
 *   - Pure C99 LightGBM TinyML model (`../model_lgbm.h`, NO raw rssi_dbm)
 *   - Split-conformal 3-way uncertainty gate using CONFORMAL_Q_HAT from `model_lgbm.h`:
 *       NORMAL | SUSPICIOUS_PROBE (passive SCAN + 1 s hold) | CONFIRMED_JAMMING
 *   - SensorWatchdog parity (I2C NACK, frozen MPU6050 > 20 ticks, stuck-HIGH PIR > 30 s)
 *     -> logs EVENT_SENSOR_FAULT + FLAG_SENSOR_DEGRADED (30 s cooldown) -> RF-conservative mode
 *   - Physics-aware Mobility Override (noise_rise >= 12 dB && retry >= 0.45)
 *   - > 4.5 s PIR anti-evasion timeout override
 *   - Adaptive Ch 1 / 6 / 11 failover via esp_wifi_set_channel()
 *   - Identical 16-byte SHA-256 hash-chained AT24C32 ledger (`mbedtls/sha256.h`)
 *
 * Serial Commands (921600 baud):
 *   SETTIME <unix_epoch>\n  -> writes UTC BCD date/time (regs 0x00..0x06) to DS3231
 *   DUMP\n                  -> reads back all AT24C32 records & verifies SHA-256 hash chain
 *   SCAN\n                  -> runs an immediate passive Ch 1 / 6 / 11 health sweep
 *
 * Strictly passive / 100% legal: zero packet injection or RF transmission.
 */

#include <Arduino.h>
#include <Wire.h>
#include <WiFi.h>
#include "esp_wifi.h"
#include "esp_timer.h"
#include "mbedtls/sha256.h"
#include <math.h>
#include <string.h>
#include <stdint.h>
#include <stdlib.h>

#include "../model_lgbm.h"

#ifndef CONFORMAL_Q_HAT
#define CONFORMAL_Q_HAT 0.0008
#endif

static constexpr uint32_t SERIAL_BAUD = 921600;
static constexpr uint32_t TICK_MS = 100; // 10 Hz
static constexpr uint32_t SWEEP_DWELL_MS = 100;
static constexpr uint8_t SWEEP_CHANNELS[3] = {1, 6, 11};

// Verified Dual-I2C Bus Pinout (avoids GPIO 12 MTDI boot-strap pin)
static constexpr int WIRE0_SDA = 21; // ZS-042: DS3231 (0x68) + AT24C32 (0x57)
static constexpr int WIRE0_SCL = 19;
static constexpr int WIRE1_SDA = 13; // GY-521: MPU6050 (0x68, fallback 0x69)
static constexpr int WIRE1_SCL = 14;

static constexpr uint8_t DS3231_ADDR          = 0x68;
static constexpr uint8_t AT24C32_ADDR         = 0x57;
static constexpr uint8_t MPU6050_PRIMARY_ADDR = 0x68;
static constexpr uint8_t MPU6050_ALT_ADDR     = 0x69;
static constexpr int PIR_GPIO = 27;

static constexpr uint16_t AT24C32_BYTES = 4096;
static constexpr uint16_t AT24C32_PAGE_SIZE = 32;
static constexpr uint16_t AT24C32_WRITE_DELAY_MS = 6; // >= 5 ms t_WR
static constexpr uint16_t MAX_RECORDS = AT24C32_BYTES / 16; // 256

static constexpr int WIN_3S = 30;
static constexpr int WIN_1S = 10;
static constexpr int FROZEN_IMU_LIMIT = 20;
static constexpr float PIR_STUCK_HIGH_S = 30.0f;
static constexpr uint32_t FAULT_LOG_COOLDOWN_MS = 30000;
static constexpr uint32_t PROBE_HOLD_TICKS = 10; // 1.0 s confirmation hold @ 10 Hz

// Exact byte-for-byte match with Python `common/hardware.py` (`<IBBBBBBBB4s`)
typedef struct __attribute__((packed)) {
    uint32_t rtc_epoch;     // 0..3
    uint8_t  event_code;    // 4: 0=BOOT, 1=CONFIRMED_JAMMING, 2=CHANNEL_HOP, 3=SENSOR_FAULT
    uint8_t  jammer_type;   // 5: 0=NONE..4=SWEEPING
    uint8_t  ch_before;     // 6
    uint8_t  ch_after;      // 7
    uint8_t  snr_drop_x2;   // 8
    uint8_t  flags;         // 9
    uint8_t  seq_lo;        // 10
    uint8_t  reserved;      // 11 (always 0x00)
    uint8_t  chain_hash[4]; // 12..15: SHA256(prev[4] || raw[0..11])[0..3]
} ForensicRecord16B;

static_assert(sizeof(ForensicRecord16B) == 16, "ForensicRecord16B must be exactly 16 bytes");

static constexpr uint8_t EVENT_BOOT              = 0;
static constexpr uint8_t EVENT_CONFIRMED_JAMMING = 1;
static constexpr uint8_t EVENT_SENSOR_FAULT      = 3;

static constexpr uint8_t FLAG_PIR_TIMEOUT       = 1 << 0;
static constexpr uint8_t FLAG_MOBILITY_OVERRIDE = 1 << 1;
static constexpr uint8_t FLAG_ESP32_CSI_ACTIVE  = 1 << 2;
static constexpr uint8_t FLAG_SENSOR_DEGRADED   = 1 << 3;
static constexpr uint8_t FLAG_PIR_ACTIVE        = 1 << 4;
static constexpr uint8_t FLAG_CHANNEL_HOP_OK    = 1 << 5;

struct WindowStats {
    int32_t rssi_sum;
    int32_t noise_sum;
    uint32_t pkt_count;
    uint32_t retry_count;
    uint32_t deauth_count;
    uint32_t csi_frames;
    uint64_t csi_pwr_sum;
    uint64_t csi_pwr_sq_sum;
    uint32_t csi_subcarrier_cnt;
    int64_t last_beacon_us;
    uint64_t beacon_iat_sum_us;
    uint64_t beacon_iat_sq_us;
    uint32_t beacon_iat_cnt;
};

static portMUX_TYPE g_mux = portMUX_INITIALIZER_UNLOCKED;
static WindowStats g_stats;
static uint8_t g_mpu_addr = MPU6050_PRIMARY_ADDR;
static bool g_mpu_present = false;

// 30-tick causal ring buffers
static float g_rssi_1s[WIN_1S] = {0};
static float g_accel_1s[WIN_1S] = {0};
static float g_snr_drop_buf[WIN_3S] = {0};
static float g_noise_rise_buf[WIN_3S] = {0};
static float g_retry_buf[WIN_3S] = {0};
static float g_pdr_buf[WIN_3S] = {0};
static float g_jitter_buf[WIN_3S] = {0};
static float g_burst_buf[WIN_3S] = {0};
static int g_buf_count = 0;
static int g_buf_idx = 0;
static int g_1s_count = 0;
static int g_1s_idx = 0;

// EWMA room baseline (strictly causal, quiet-gated)
static bool g_base_init = false;
static float g_rssi_base = -58.0f;
static float g_noise_base = -92.0f;
static constexpr float EWMA_ALPHA = 0.01f;

// Gate, probe hold, watchdog & ledger state
static uint8_t g_cur_channel = 1;
static float g_ch_scores[3] = {90.0f, 90.0f, 90.0f};
static uint8_t g_prev_hash[4] = {0, 0, 0, 0};
static uint16_t g_write_slot = 0;
static uint8_t g_seq_lo = 0;
static float g_pir_dur_s = 0.0f;
static float g_anomaly_dur_s = 0.0f;
static float g_quiet_dur_s = 0.0f;
static uint32_t g_probe_hold_ticks = 0;
static uint32_t g_last_tick_ms = 0;
static uint32_t g_last_hop_ms = 0;
static uint32_t g_last_fault_log_ms = 0;
static bool g_has_fault_logged = false;
static bool g_has_last_imu = false;
static int16_t g_last_imu_raw[6] = {0, 0, 0, 0, 0, 0};
static int g_frozen_imu_count = 0;
static String g_cmd;

static void reset_window(WindowStats &w) {
    w.rssi_sum = 0;
    w.noise_sum = 0;
    w.pkt_count = 0;
    w.retry_count = 0;
    w.deauth_count = 0;
    w.csi_frames = 0;
    w.csi_pwr_sum = 0;
    w.csi_pwr_sq_sum = 0;
    w.csi_subcarrier_cnt = 0;
    w.last_beacon_us = 0;
    w.beacon_iat_sum_us = 0;
    w.beacon_iat_sq_us = 0;
    w.beacon_iat_cnt = 0;
}

// Callback-safe passive promiscuous RX callback (NO IRAM_ATTR, task-level spinlock)
static void promisc_rx_cb(void *buf, wifi_promiscuous_pkt_type_t type) {
    if (!buf) return;
    const wifi_promiscuous_pkt_t *ppkt = reinterpret_cast<const wifi_promiscuous_pkt_t *>(buf);
    const int8_t rssi = ppkt->rx_ctrl.rssi;
    const int8_t nf = ppkt->rx_ctrl.noise_floor;

    bool is_retry = false;
    bool is_deauth = false;
    bool is_beacon = false;

    if (ppkt->rx_ctrl.sig_len >= 2) {
        const uint8_t fc0 = ppkt->payload[0];
        const uint8_t fc1 = ppkt->payload[1];
        is_retry = (fc1 & 0x08) != 0;
        if (type == WIFI_PKT_MGMT) {
            const uint8_t subtype = (fc0 & 0xF0);
            if (subtype == 0xC0 || subtype == 0xA0) {
                is_deauth = true;
            } else if (subtype == 0x80) {
                is_beacon = true;
            }
        }
    }

    const int64_t now_us = esp_timer_get_time();

    portENTER_CRITICAL(&g_mux);
    g_stats.rssi_sum += rssi;
    g_stats.noise_sum += nf;
    g_stats.pkt_count++;
    if (is_retry) g_stats.retry_count++;
    if (is_deauth) g_stats.deauth_count++;
    if (is_beacon) {
        if (g_stats.last_beacon_us > 0 && now_us > g_stats.last_beacon_us) {
            const uint64_t iat_us_64 = (uint64_t)(now_us - g_stats.last_beacon_us);
            if (iat_us_64 > 5000ULL && iat_us_64 < 2000000ULL) {
                const uint32_t iat_us = (uint32_t)iat_us_64;
                const uint64_t iat_ms_int = iat_us / 1000U;
                g_stats.beacon_iat_sum_us += iat_us;
                g_stats.beacon_iat_sq_us += iat_ms_int * iat_ms_int;
                g_stats.beacon_iat_cnt++;
            }
        }
        g_stats.last_beacon_us = now_us;
    }
    portEXIT_CRITICAL(&g_mux);
}

// Callback-safe Wi-Fi CSI callback (NO IRAM_ATTR, strictly integer math: no double / no sqrt)
static void csi_rx_cb(void *ctx, wifi_csi_info_t *data) {
    (void)ctx;
    if (!data || !data->buf || data->len < 4) return;
    const int8_t *iq = data->buf;
    const int pairs = data->len / 2;
    uint64_t pwr_sum = 0;
    uint64_t pwr_sq_sum = 0;
    uint32_t used = 0;

    for (int i = 0; i < pairs; ++i) {
        const int32_t im = (int32_t)iq[2 * i];
        const int32_t re = (int32_t)iq[2 * i + 1];
        const uint32_t pwr = (uint32_t)(re * re + im * im);
        pwr_sum += pwr;
        pwr_sq_sum += (uint64_t)pwr * (uint64_t)pwr;
        used++;
    }
    if (used < 2) return;

    portENTER_CRITICAL(&g_mux);
    g_stats.csi_pwr_sum += pwr_sum;
    g_stats.csi_pwr_sq_sum += pwr_sq_sum;
    g_stats.csi_subcarrier_cnt += used;
    g_stats.csi_frames++;
    portEXIT_CRITICAL(&g_mux);
}

static void compute_chain_hash(const uint8_t prev[4], const uint8_t payload[12], uint8_t out[4]) {
    uint8_t msg[16];
    uint8_t digest[32];
    memcpy(msg, prev, 4);
    memcpy(msg + 4, payload, 12);
    mbedtls_sha256(msg, sizeof(msg), digest, 0);
    memcpy(out, digest, 4);
}

static uint8_t bcd_to_u8(uint8_t v) { return (uint8_t)(((v >> 4) * 10) + (v & 0x0F)); }
static uint8_t u8_to_bcd(uint8_t v) { return (uint8_t)(((v / 10) << 4) | (v % 10)); }

// Exact Howard Hinnant days_from_civil / civil_from_days UTC helpers (no tzdata overhead)
static int64_t days_from_civil(int y, unsigned m, unsigned d) {
    y -= (m <= 2);
    const int64_t era = (y >= 0 ? y : y - 399) / 400;
    const unsigned yoe = (unsigned)(y - era * 400);
    const unsigned doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
    const unsigned doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    return era * 146097 + (int64_t)doe - 719468;
}

static uint32_t read_ds3231_epoch() {
    Wire.beginTransmission(DS3231_ADDR);
    Wire.write(0x00);
    if (Wire.endTransmission(false) != 0) return (uint32_t)(millis() / 1000);
    if (Wire.requestFrom((int)DS3231_ADDR, 7) != 7) return (uint32_t)(millis() / 1000);
    uint8_t sec = bcd_to_u8(Wire.read() & 0x7F);
    uint8_t min = bcd_to_u8(Wire.read() & 0x7F);
    uint8_t hr  = bcd_to_u8(Wire.read() & 0x3F);
    (void)Wire.read(); // day-of-week
    uint8_t day = bcd_to_u8(Wire.read() & 0x3F);
    uint8_t mon = bcd_to_u8(Wire.read() & 0x1F);
    int yr = 2000 + bcd_to_u8(Wire.read());
    if (mon < 1 || mon > 12 || day < 1 || day > 31) return (uint32_t)(millis() / 1000);
    int64_t days = days_from_civil(yr, mon, day);
    if (days < 0) return (uint32_t)(millis() / 1000);
    return (uint32_t)(days * 86400LL + (int64_t)hr * 3600LL + (int64_t)min * 60LL + sec);
}

static bool write_ds3231_epoch(uint32_t epoch) {
    uint32_t sod = epoch % 86400U;
    uint8_t hr  = (uint8_t)(sod / 3600U);
    uint8_t min = (uint8_t)((sod % 3600U) / 60U);
    uint8_t sec = (uint8_t)(sod % 60U);

    int64_t z = (int64_t)(epoch / 86400U) + 719468;
    int64_t era = (z >= 0 ? z : z - 146096) / 146097;
    uint32_t doe = (uint32_t)(z - era * 146097);
    uint32_t yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    int64_t y = (int64_t)yoe + era * 400;
    uint32_t doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    uint32_t mp = (5 * doy + 2) / 153;
    uint8_t day = (uint8_t)(doy - (153 * mp + 2) / 5 + 1);
    uint8_t mon = (uint8_t)(mp < 10 ? mp + 3 : mp - 9);
    y += (mon <= 2);
    if (y < 2000 || y > 2099) return false;
    uint8_t yr = (uint8_t)(y - 2000);
    uint8_t dow = (uint8_t)(((epoch / 86400U) + 4U) % 7U) + 1U; // 1=Sun..7=Sat

    Wire.beginTransmission(DS3231_ADDR);
    Wire.write(0x00);
    Wire.write(u8_to_bcd(sec));
    Wire.write(u8_to_bcd(min));
    Wire.write(u8_to_bcd(hr)); // 24-hour mode
    Wire.write(u8_to_bcd(dow));
    Wire.write(u8_to_bcd(day));
    Wire.write(u8_to_bcd(mon));
    Wire.write(u8_to_bcd(yr));
    return Wire.endTransmission() == 0;
}

static bool probe_i2c_addr(TwoWire &bus, uint8_t addr) {
    bus.beginTransmission(addr);
    return bus.endTransmission() == 0;
}

static bool init_mpu6050_wire1() {
    if (probe_i2c_addr(Wire1, MPU6050_PRIMARY_ADDR)) {
        g_mpu_addr = MPU6050_PRIMARY_ADDR;
    } else if (probe_i2c_addr(Wire1, MPU6050_ALT_ADDR)) {
        g_mpu_addr = MPU6050_ALT_ADDR;
    } else {
        g_mpu_present = false;
        return false;
    }
    Wire1.beginTransmission(g_mpu_addr);
    Wire1.write(0x6B); // PWR_MGMT_1: wake
    Wire1.write(0x00);
    g_mpu_present = (Wire1.endTransmission() == 0);
    return g_mpu_present;
}

static bool read_mpu6050_wire1(float &accel_mag_g, float &gyro_rms_dps, int16_t raw_out[6]) {
    Wire1.beginTransmission(g_mpu_addr);
    Wire1.write(0x3B);
    if (Wire1.endTransmission(false) != 0) return false;
    if (Wire1.requestFrom((int)g_mpu_addr, 14) != 14) return false;
    auto rd16 = []() -> int16_t { return (int16_t)((Wire1.read() << 8) | Wire1.read()); };
    raw_out[0] = rd16();
    raw_out[1] = rd16();
    raw_out[2] = rd16();
    (void)rd16(); // temperature
    raw_out[3] = rd16();
    raw_out[4] = rd16();
    raw_out[5] = rd16();
    const float ax = raw_out[0] / 16384.0f;
    const float ay = raw_out[1] / 16384.0f;
    const float az = raw_out[2] / 16384.0f;
    const float gx = raw_out[3] / 131.0f;
    const float gy = raw_out[4] / 131.0f;
    const float gz = raw_out[5] / 131.0f;
    accel_mag_g = sqrtf(ax * ax + ay * ay + az * az);
    gyro_rms_dps = sqrtf((gx * gx + gy * gy + gz * gz) / 3.0f);
    return true;
}

static void eeprom_write_bytes(uint16_t offset, const uint8_t *data, size_t len) {
    size_t pos = 0;
    while (pos < len) {
        uint16_t cur = (uint16_t)(offset + pos);
        size_t page_rem = AT24C32_PAGE_SIZE - (cur % AT24C32_PAGE_SIZE);
        size_t take = (len - pos < page_rem) ? (len - pos) : page_rem;
        Wire.beginTransmission(AT24C32_ADDR);
        Wire.write((uint8_t)((cur >> 8) & 0xFF));
        Wire.write((uint8_t)(cur & 0xFF));
        for (size_t i = 0; i < take; ++i) Wire.write(data[pos + i]);
        Wire.endTransmission();
        delay(AT24C32_WRITE_DELAY_MS);
        pos += take;
    }
}

static bool eeprom_read_bytes(uint16_t offset, uint8_t *out, size_t len) {
    Wire.beginTransmission(AT24C32_ADDR);
    Wire.write((uint8_t)((offset >> 8) & 0xFF));
    Wire.write((uint8_t)(offset & 0xFF));
    if (Wire.endTransmission(false) != 0) return false;
    if (Wire.requestFrom((int)AT24C32_ADDR, (int)len) != (int)len) return false;
    for (size_t i = 0; i < len; ++i) out[i] = (uint8_t)Wire.read();
    return true;
}

static void append_forensic_record(uint8_t event_code, uint8_t jtype, uint8_t ch_b, uint8_t ch_a, float snr_drop_db, uint8_t flags) {
    ForensicRecord16B rec;
    rec.rtc_epoch = read_ds3231_epoch();
    rec.event_code = event_code;
    rec.jammer_type = jtype;
    rec.ch_before = ch_b;
    rec.ch_after = ch_a;
    float q = snr_drop_db * 2.0f;
    if (q < 0.0f) q = 0.0f;
    if (q > 255.0f) q = 255.0f;
    rec.snr_drop_x2 = (uint8_t)lroundf(q);
    rec.flags = flags;
    rec.seq_lo = g_seq_lo++;
    rec.reserved = 0x00;

    uint8_t raw[16];
    memcpy(raw, &rec, 12);
    compute_chain_hash(g_prev_hash, raw, rec.chain_hash);
    memcpy(g_prev_hash, rec.chain_hash, 4);

    uint16_t offset = (uint16_t)((g_write_slot % MAX_RECORDS) * 16);
    eeprom_write_bytes(offset, reinterpret_cast<const uint8_t *>(&rec), 16);
    g_write_slot++;
}

static void dump_and_verify_ledger() {
    uint8_t prev[4] = {0, 0, 0, 0};
    bool ok = true;
    int bad_idx = -1;
    int count = 0;
    for (uint16_t slot = 0; slot < MAX_RECORDS; ++slot) {
        uint8_t raw[16];
        if (!eeprom_read_bytes((uint16_t)(slot * 16), raw, 16)) break;
        bool erased = true;
        for (int i = 0; i < 16; ++i) if (raw[i] != 0xFF) { erased = false; break; }
        if (erased) break;
        ForensicRecord16B rec;
        memcpy(&rec, raw, 16);
        uint8_t expected[4];
        compute_chain_hash(prev, raw, expected);
        if (memcmp(expected, rec.chain_hash, 4) != 0 && ok) {
            ok = false;
            bad_idx = count;
        }
        memcpy(prev, rec.chain_hash, 4);
        Serial.printf("{\"idx\":%d,\"epoch\":%lu,\"ev\":%u,\"ch_before\":%u,\"ch_after\":%u,\"snr_drop\":%.1f,\"flags\":%u,\"hash\":\"%02x%02x%02x%02x\"}\n",
            count, (unsigned long)rec.rtc_epoch, rec.event_code, rec.ch_before, rec.ch_after,
            rec.snr_drop_x2 / 2.0f, rec.flags,
            rec.chain_hash[0], rec.chain_hash[1], rec.chain_hash[2], rec.chain_hash[3]);
        count++;
    }
    Serial.printf("{\"ledger_valid\":%s,\"count\":%d,\"bad_idx\":%d}\n", ok ? "true" : "false", count, bad_idx);
}

static float arr_percentile90(const float *buf, int n) {
    float tmp[WIN_3S];
    memcpy(tmp, buf, (size_t)n * sizeof(float));
    for (int i = 1; i < n; ++i) {
        float key = tmp[i];
        int j = i - 1;
        while (j >= 0 && tmp[j] > key) { tmp[j + 1] = tmp[j]; --j; }
        tmp[j + 1] = key;
    }
    int idx = (int)floorf(0.90f * (n - 1));
    return tmp[idx];
}

static float compute_channel_score(const WindowStats &snap) {
    const float avg_nf = snap.pkt_count > 0 ? (float)snap.noise_sum / snap.pkt_count : -95.0f;
    const float retry_ratio = snap.pkt_count > 0 ? (float)snap.retry_count / snap.pkt_count : 0.0f;
    const float nf_penalty = fminf(50.0f, fmaxf(0.0f, (avg_nf - (-95.0f)) * 2.5f));
    const float retry_penalty = fminf(35.0f, retry_ratio * 45.0f);
    const float deauth_penalty = fminf(20.0f, (float)snap.deauth_count * 5.0f);
    float score = 100.0f - nf_penalty - retry_penalty - deauth_penalty;
    if (score < 0.0f) score = 0.0f;
    if (score > 100.0f) score = 100.0f;
    return score;
}

static void run_passive_channel_sweep(bool emit_json) {
    for (int idx = 0; idx < 3; ++idx) {
        const uint8_t ch = SWEEP_CHANNELS[idx];
        esp_wifi_set_channel(ch, WIFI_SECOND_CHAN_NONE);
        portENTER_CRITICAL(&g_mux);
        reset_window(g_stats);
        portEXIT_CRITICAL(&g_mux);

        delay(SWEEP_DWELL_MS);

        WindowStats snap;
        portENTER_CRITICAL(&g_mux);
        snap = g_stats;
        reset_window(g_stats);
        portEXIT_CRITICAL(&g_mux);

        g_ch_scores[idx] = compute_channel_score(snap);
    }
    esp_wifi_set_channel(g_cur_channel, WIFI_SECOND_CHAN_NONE);
    if (emit_json) {
        Serial.printf("{\"scan_complete\":true,\"ch_scores\":{\"1\":%.1f,\"6\":%.1f,\"11\":%.1f}}\n",
            g_ch_scores[0], g_ch_scores[1], g_ch_scores[2]);
    }
}

static uint8_t select_best_ch(uint8_t cur) {
    run_passive_channel_sweep(false);
    uint8_t best = (cur == 11) ? 1 : 11;
    float best_score = -1.0f;
    for (int i = 0; i < 3; ++i) {
        if (SWEEP_CHANNELS[i] == cur) continue;
        if (g_ch_scores[i] > best_score) {
            best_score = g_ch_scores[i];
            best = SWEEP_CHANNELS[i];
        }
    }
    return best;
}

// 3-way split-conformal decision matching `common/conformal.py`
static const char *conformal_decide(const double scores[MODEL_NUM_CLASSES], int pred_cls) {
    (void)pred_cls;
    double thresh = 1.0 - (double)CONFORMAL_Q_HAT;
    if (thresh < 0.0) thresh = 0.0;
    if (thresh > 1.0) thresh = 1.0;

    bool in_set[MODEL_NUM_CLASSES] = {false, false, false, false};
    int count = 0;
    for (int i = 0; i < MODEL_NUM_CLASSES; ++i) {
        if (scores[i] >= thresh) { in_set[i] = true; count++; }
    }
    // Empty set (no class clears 1 - q_hat) or multi-class set -> high uncertainty -> SUSPICIOUS_PROBE
    if (count == 0 || count > 1) return "SUSPICIOUS_PROBE";

    const bool has_jam = in_set[3];
    const bool has_benign = in_set[0] || in_set[1] || in_set[2];
    if (has_jam && has_benign) return "SUSPICIOUS_PROBE";
    if (has_jam && !has_benign) return "CONFIRMED_JAMMING";
    return "NORMAL";
}

static const char *label_id_to_name(int label) {
    switch (label) {
        case 1: return "Device_Mobility";
        case 2: return "Human_Shadowing";
        case 3: return "Confirmed_Jamming";
        default: return "Normal_Static";
    }
}

void setup() {
    Serial.begin(SERIAL_BAUD);
    delay(200);
    reset_window(g_stats);

    // Bus 0 (Wire): ZS-042 (DS3231 0x68 + AT24C32 0x57)
    Wire.begin(WIRE0_SDA, WIRE0_SCL);
    // Bus 1 (Wire1): GY-521 MPU6050 (0x68, fallback 0x69) — avoids GPIO 12
    Wire1.begin(WIRE1_SDA, WIRE1_SCL);
    init_mpu6050_wire1();
    pinMode(PIR_GPIO, INPUT);

    WiFi.mode(WIFI_STA);
    WiFi.disconnect(true, true);
    esp_wifi_set_promiscuous(true);
    esp_wifi_set_promiscuous_rx_cb(&promisc_rx_cb);

    wifi_csi_config_t csi_cfg = {};
    csi_cfg.lltf_en = true;
    csi_cfg.htltf_en = true;
    csi_cfg.stbc_htltf2_en = true;
    csi_cfg.ltf_merge_en = true;
    csi_cfg.channel_filter_en = true;
    csi_cfg.manu_scale = false;
    esp_wifi_set_csi_config(&csi_cfg);
    esp_wifi_set_csi_rx_cb(&csi_rx_cb, nullptr);
    esp_wifi_set_csi(true);
    esp_wifi_set_channel(g_cur_channel, WIFI_SECOND_CHAN_NONE);

    append_forensic_record(EVENT_BOOT, 0, g_cur_channel, g_cur_channel, 0.0f, 0);
    g_last_tick_ms = millis();
    Serial.printf(
        "{\"status\":\"esp32_standalone_ready\",\"model\":\"model_lgbm.h\","
        "\"wire0\":\"GPIO21/19\",\"wire1\":\"GPIO13/14\",\"mpu_addr\":\"0x%02X\",\"q_hat\":%.6f}\n",
        g_mpu_addr, (double)CONFORMAL_Q_HAT
    );
}

static void handle_serial_command(const String &cmd) {
    if (cmd == "DUMP") {
        dump_and_verify_ledger();
    } else if (cmd == "SCAN") {
        run_passive_channel_sweep(true);
    } else if (cmd.startsWith("SETTIME ")) {
        const unsigned long parsed = strtoul(cmd.substring(8).c_str(), nullptr, 10);
        const bool ok = (parsed >= 946684800UL) && write_ds3231_epoch((uint32_t)parsed);
        Serial.printf("{\"settime_ok\":%s,\"rtc_epoch\":%lu}\n",
            ok ? "true" : "false", (unsigned long)read_ds3231_epoch());
    }
}

void loop() {
    while (Serial.available() > 0) {
        char c = (char)Serial.read();
        if (c == '\n' || c == '\r') {
            g_cmd.trim();
            if (g_cmd.length() > 0) handle_serial_command(g_cmd);
            g_cmd = "";
        } else if (g_cmd.length() < 40) {
            g_cmd += c;
        }
    }

    const uint32_t now = millis();
    if (now - g_last_tick_ms < TICK_MS) return;
    g_last_tick_ms = now;

    WindowStats snap;
    portENTER_CRITICAL(&g_mux);
    snap = g_stats;
    reset_window(g_stats);
    portEXIT_CRITICAL(&g_mux);

    const float rssi = snap.pkt_count > 0 ? (float)snap.rssi_sum / snap.pkt_count : g_rssi_base;
    const float nf = snap.pkt_count > 0 ? (float)snap.noise_sum / snap.pkt_count : g_noise_base;
    const float retry = snap.pkt_count > 0 ? (float)snap.retry_count / snap.pkt_count : 0.0f;
    const float pdr = 1.0f - retry;

    // Real passive 802.11 beacon inter-arrival jitter (ms) computed safely in task context
    float jitter = 0.0f;
    if (snap.beacon_iat_cnt >= 2) {
        const float m_ms = ((float)snap.beacon_iat_sum_us / (float)snap.beacon_iat_cnt) / 1000.0f;
        const float m_sq = (float)snap.beacon_iat_sq_us / (float)snap.beacon_iat_cnt;
        const float v = m_sq - (m_ms * m_ms);
        if (v > 0.0f) jitter = sqrtf(v);
    }

    // Normalized CSI power variance computed safely in task context
    float csi_var = 0.0f;
    if (snap.csi_subcarrier_cnt >= 2) {
        const float mean_pwr = (float)snap.csi_pwr_sum / (float)snap.csi_subcarrier_cnt;
        const float mean_pwr_sq = (float)snap.csi_pwr_sq_sum / (float)snap.csi_subcarrier_cnt;
        const float var_pwr = mean_pwr_sq - (mean_pwr * mean_pwr);
        if (mean_pwr > 1e-3f && var_pwr > 0.0f) {
            csi_var = var_pwr / (mean_pwr * mean_pwr);
        }
    }

    // Read MPU6050 on Wire1 + PIR on GPIO 27 + SensorWatchdog parity
    float accel_mag = 1.0f, gyro_rms = 0.0f;
    int16_t raw_imu[6] = {0, 0, 0, 0, 0, 0};
    bool imu_ok = g_mpu_present && read_mpu6050_wire1(accel_mag, gyro_rms, raw_imu);
    if (!imu_ok) init_mpu6050_wire1();

    bool imu_frozen = false;
    if (imu_ok) {
        bool same = g_has_last_imu;
        for (int i = 0; i < 6 && same; ++i) {
            if (raw_imu[i] != g_last_imu_raw[i]) same = false;
        }
        g_frozen_imu_count = same ? (g_frozen_imu_count + 1) : 0;
        memcpy(g_last_imu_raw, raw_imu, sizeof(raw_imu));
        g_has_last_imu = true;
        imu_frozen = (g_frozen_imu_count > FROZEN_IMU_LIMIT);
    }

    const int pir = digitalRead(PIR_GPIO);
    g_pir_dur_s = pir ? (g_pir_dur_s + 0.1f) : 0.0f;
    const bool pir_stuck = (g_pir_dur_s > PIR_STUCK_HIGH_S);
    const bool sensor_degraded = (!imu_ok) || imu_frozen || pir_stuck;

    if (!g_base_init) { g_rssi_base = rssi; g_noise_base = nf; g_base_init = true; }
    const float rssi_drop = g_rssi_base - rssi;
    const float noise_rise = nf - g_noise_base;
    const float snr_drop = (g_rssi_base - g_noise_base) - (rssi - nf);
    const float burst = (noise_rise >= 4.0f || retry >= 0.25f || snr_drop >= 6.0f) ? 1.0f : 0.0f;

    g_rssi_1s[g_1s_idx] = rssi;
    g_accel_1s[g_1s_idx] = accel_mag;
    g_1s_idx = (g_1s_idx + 1) % WIN_1S;
    if (g_1s_count < WIN_1S) g_1s_count++;

    g_snr_drop_buf[g_buf_idx] = snr_drop;
    g_noise_rise_buf[g_buf_idx] = noise_rise;
    g_retry_buf[g_buf_idx] = retry;
    g_pdr_buf[g_buf_idx] = pdr;
    g_jitter_buf[g_buf_idx] = jitter;
    g_burst_buf[g_buf_idx] = burst;
    g_buf_idx = (g_buf_idx + 1) % WIN_3S;
    if (g_buf_count < WIN_3S) g_buf_count++;

    float r_mean = 0.0f, a_mean = 0.0f;
    for (int i = 0; i < g_1s_count; ++i) { r_mean += g_rssi_1s[i]; a_mean += g_accel_1s[i]; }
    r_mean /= g_1s_count; a_mean /= g_1s_count;
    float r_var = 0.0f, a_var = 0.0f;
    for (int i = 0; i < g_1s_count; ++i) {
        float dr = g_rssi_1s[i] - r_mean; r_var += dr * dr;
        float da = g_accel_1s[i] - a_mean; a_var += da * da;
    }
    const float rssi_std = sqrtf(r_var / g_1s_count);
    const float imu_var = a_var / g_1s_count;

    float sd_mean = 0.0f, sd_min = g_snr_drop_buf[0], sd_max = g_snr_drop_buf[0];
    float nr_mean = 0.0f, nr_max = g_noise_rise_buf[0];
    float rt_mean = 0.0f, rt_max = g_retry_buf[0];
    float pd_min = g_pdr_buf[0], jt_max = g_jitter_buf[0], br_mean = 0.0f;
    for (int i = 0; i < g_buf_count; ++i) {
        const float sd = g_snr_drop_buf[i], nr = g_noise_rise_buf[i], rt = g_retry_buf[i];
        sd_mean += sd; if (sd < sd_min) sd_min = sd; if (sd > sd_max) sd_max = sd;
        nr_mean += nr; if (nr > nr_max) nr_max = nr;
        rt_mean += rt; if (rt > rt_max) rt_max = rt;
        if (g_pdr_buf[i] < pd_min) pd_min = g_pdr_buf[i];
        if (g_jitter_buf[i] > jt_max) jt_max = g_jitter_buf[i];
        br_mean += g_burst_buf[i];
    }
    sd_mean /= g_buf_count; nr_mean /= g_buf_count; rt_mean /= g_buf_count; br_mean /= g_buf_count;
    float sd_var = 0.0f;
    for (int i = 0; i < g_buf_count; ++i) { float d = g_snr_drop_buf[i] - sd_mean; sd_var += d * d; }
    const float sd_std = sqrtf(sd_var / g_buf_count);

    double features[MODEL_NUM_FEATURES] = {
        rssi_drop, noise_rise, snr_drop, rssi_std, retry, pdr, jitter,
        sd_mean, sd_std, sd_min, sd_max, arr_percentile90(g_snr_drop_buf, g_buf_count),
        nr_mean, nr_max, arr_percentile90(g_noise_rise_buf, g_buf_count),
        rt_mean, rt_max, arr_percentile90(g_retry_buf, g_buf_count),
        pd_min, jt_max, br_mean,
        accel_mag, imu_var, gyro_rms, (double)pir, g_pir_dur_s
    };

    int64_t t_inf0 = esp_timer_get_time();
    double scores[MODEL_NUM_CLASSES];
    model_predict_scores(features, scores);
    int pred_cls = 0;
    for (int i = 1; i < MODEL_NUM_CLASSES; ++i) {
        if (scores[i] > scores[pred_cls]) pred_cls = i;
    }
    int64_t inf_us = esp_timer_get_time() - t_inf0;

    const char *conf_dec = conformal_decide(scores, pred_cls);
    const bool is_suspicious = (strcmp(conf_dec, "SUSPICIOUS_PROBE") == 0);
    if (is_suspicious && g_probe_hold_ticks == 0) {
        run_passive_channel_sweep(false);
        g_probe_hold_ticks = PROBE_HOLD_TICKS; // 1.0 s confirmation hold
    } else if (g_probe_hold_ticks > 0) {
        g_probe_hold_ticks--;
    }

    const bool imu_moving = (!sensor_degraded) && (imu_var >= 0.02f || gyro_rms >= 8.0f);
    const bool pir_active = (!sensor_degraded) && (pir == 1);
    const bool rf_anom = (strcmp(conf_dec, "CONFIRMED_JAMMING") == 0) ||
                         (noise_rise >= 8.0f && retry >= 0.35f);

    uint8_t flags = (sensor_degraded ? FLAG_SENSOR_DEGRADED : 0) |
                    (pir ? FLAG_PIR_ACTIVE : 0) |
                    (snap.csi_frames > 0 ? FLAG_ESP32_CSI_ACTIVE : 0);

    if (rf_anom) g_anomaly_dur_s += 0.1f; else g_anomaly_dur_s = 0.0f;
    if (!imu_moving && !pir_active) g_quiet_dur_s += 0.1f; else g_quiet_dur_s = 0.0f;

    int out_label = 0;
    bool confirmed = false;
    if (is_suspicious) {
        out_label = imu_moving ? 1 : (pir_active ? 2 : 0);
    } else if (rf_anom) {
        if (imu_moving) {
            if (noise_rise >= 12.0f && retry >= 0.45f) {
                out_label = 3; confirmed = true; flags |= FLAG_MOBILITY_OVERRIDE;
            } else {
                out_label = 1;
            }
        } else if (pir_active && g_anomaly_dur_s <= 4.5f) {
            out_label = 2;
        } else if (sensor_degraded || (pir_active && g_anomaly_dur_s > 4.5f) || g_quiet_dur_s >= 1.5f) {
            out_label = 3; confirmed = true;
            if (pir_active && g_anomaly_dur_s > 4.5f) flags |= FLAG_PIR_TIMEOUT;
        } else {
            out_label = 2;
        }
    } else if (!imu_moving && !pir_active && !sensor_degraded) {
        g_rssi_base = (1.0f - EWMA_ALPHA) * g_rssi_base + EWMA_ALPHA * rssi;
        g_noise_base = (1.0f - EWMA_ALPHA) * g_noise_base + EWMA_ALPHA * nf;
    }

    if (confirmed && g_probe_hold_ticks == 0 && (now - g_last_hop_ms >= 10000)) {
        g_last_hop_ms = now;
        uint8_t old_ch = g_cur_channel;
        uint8_t new_ch = select_best_ch(old_ch);
        esp_wifi_set_channel(new_ch, WIFI_SECOND_CHAN_NONE);
        g_cur_channel = new_ch;
        flags |= FLAG_CHANNEL_HOP_OK;
        append_forensic_record(EVENT_CONFIRMED_JAMMING, 0, old_ch, new_ch, snr_drop, flags);
    }
    if (sensor_degraded && (!g_has_fault_logged || (now - g_last_fault_log_ms >= FAULT_LOG_COOLDOWN_MS))) {
        g_has_fault_logged = true;
        g_last_fault_log_ms = now;
        append_forensic_record(EVENT_SENSOR_FAULT, 0, g_cur_channel, g_cur_channel, 0.0f, flags);
    }

    const uint32_t rtc_epoch = read_ds3231_epoch();
    Serial.printf(
        "{\"t_ms\":%lu,\"rtc_epoch\":%lu,\"ch\":%u,\"rssi_dbm\":%.2f,\"noise_floor_dbm\":%.2f,"
        "\"retry_ratio\":%.4f,\"pdr\":%.4f,\"jitter_ms\":%.2f,\"csi_var\":%.5f,"
        "\"imu_accel_mag_g\":%.4f,\"imu_accel_var\":%.5f,\"imu_gyro_rms_dps\":%.3f,"
        "\"pir_state\":%d,\"pir_active_duration_s\":%.2f,\"state\":\"%s\","
        "\"conformal_decision\":\"%s\",\"infer_us\":%lld,\"free_heap\":%lu}\n",
        (unsigned long)now, (unsigned long)rtc_epoch, g_cur_channel,
        rssi, nf, retry, pdr, jitter, csi_var,
        accel_mag, imu_var, gyro_rms, pir, g_pir_dur_s,
        label_id_to_name(out_label), conf_dec, (long long)inf_us, (unsigned long)ESP.getFreeHeap()
    );
}
