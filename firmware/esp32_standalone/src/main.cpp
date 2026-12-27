/*
 * Team-14-AIM-B — Mode 2 Standalone ESP32 Sensor Fusion + TinyML Fallback Firmware
 *
 * Fixed Pin & I2C Address Map:
 *   - Wire.begin(21, 22) (3.3 V I2C bus)
 *   - MPU6050 6-axis IMU: 0x69 (AD0 pulled HIGH)
 *   - DS3231 RTC:         0x68
 *   - AT24C32 EEPROM:     0x57 (32 B page, 6 ms t_WR, 16-bit [hi, lo] addr)
 *   - HC-SR501 PIR:       GPIO 27 (5 V VCC, 3.3 V logic OUT)
 *
 * On-Device Intelligence:
 *   - 30-tick (3.0 s @ 10 Hz) causal ring buffer & EWMA room auto-zeroing
 *   - Pure C99 LightGBM TinyML model (`../model_lgbm.h`, NO raw rssi_dbm)
 *   - Physics-aware Mobility Override (noise_rise >= 12 dB && retry >= 0.45)
 *   - > 4.5 s PIR anti-evasion timeout override
 *   - Adaptive Ch 1 / 6 / 11 failover via esp_wifi_set_channel()
 *   - Identical 16-byte SHA-256 hash-chained AT24C32 ledger (`mbedtls/sha256.h`)
 *
 * Serial Command (921600 baud):
 *   DUMP\n  -> reads back all AT24C32 records & verifies SHA-256 hash chain.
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

#include "../model_lgbm.h"

static constexpr uint32_t SERIAL_BAUD = 921600;
static constexpr uint32_t TICK_MS = 100; // 10 Hz
static constexpr int I2C_SDA = 21;
static constexpr int I2C_SCL = 22;
static constexpr uint8_t MPU6050_ADDR = 0x69;
static constexpr uint8_t DS3231_ADDR  = 0x68;
static constexpr uint8_t AT24C32_ADDR = 0x57;
static constexpr int PIR_GPIO = 27;

static constexpr uint16_t AT24C32_BYTES = 4096;
static constexpr uint16_t AT24C32_PAGE_SIZE = 32;
static constexpr uint16_t AT24C32_WRITE_DELAY_MS = 6; // >= 5 ms t_WR
static constexpr uint16_t MAX_RECORDS = AT24C32_BYTES / 16; // 256

static constexpr int WIN_3S = 30;
static constexpr int WIN_1S = 10;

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

static constexpr uint8_t EVENT_BOOT = 0;
static constexpr uint8_t EVENT_CONFIRMED_JAMMING = 1;
static constexpr uint8_t EVENT_SENSOR_FAULT = 3;

static constexpr uint8_t FLAG_PIR_TIMEOUT      = 1 << 0;
static constexpr uint8_t FLAG_MOBILITY_OVERRIDE = 1 << 1;
static constexpr uint8_t FLAG_SENSOR_DEGRADED  = 1 << 3;
static constexpr uint8_t FLAG_PIR_ACTIVE       = 1 << 4;
static constexpr uint8_t FLAG_CHANNEL_HOP_OK   = 1 << 5;

static portMUX_TYPE g_mux = portMUX_INITIALIZER_UNLOCKED;
static int32_t g_rssi_sum = 0, g_noise_sum = 0;
static uint32_t g_pkt_cnt = 0, g_retry_cnt = 0;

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

// EWMA room baseline
static bool g_base_init = false;
static float g_rssi_base = -58.0f;
static float g_noise_base = -92.0f;
static constexpr float EWMA_ALPHA = 0.01f;

// Gate & ledger state
static uint8_t g_cur_channel = 1;
static uint8_t g_prev_hash[4] = {0, 0, 0, 0};
static uint16_t g_write_slot = 0;
static uint8_t g_seq_lo = 0;
static float g_pir_dur_s = 0.0f;
static float g_anomaly_dur_s = 0.0f;
static float g_quiet_dur_s = 0.0f;
static uint32_t g_last_tick_ms = 0;
static uint32_t g_last_hop_ms = 0;
static String g_cmd;

static void IRAM_ATTR promisc_cb(void *buf, wifi_promiscuous_pkt_type_t type) {
    (void)type;
    if (!buf) return;
    const wifi_promiscuous_pkt_t *p = reinterpret_cast<const wifi_promiscuous_pkt_t *>(buf);
    bool retry = (p->rx_ctrl.sig_len >= 2) && ((p->payload[1] & 0x08) != 0);
    portENTER_CRITICAL_ISR(&g_mux);
    g_rssi_sum += p->rx_ctrl.rssi;
    g_noise_sum += p->rx_ctrl.noise_floor;
    g_pkt_cnt++;
    if (retry) g_retry_cnt++;
    portEXIT_CRITICAL_ISR(&g_mux);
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

static uint32_t read_ds3231_epoch() {
    Wire.beginTransmission(DS3231_ADDR);
    Wire.write(0x00);
    if (Wire.endTransmission(false) != 0) return (uint32_t)(millis() / 1000);
    if (Wire.requestFrom((int)DS3231_ADDR, 7) != 7) return (uint32_t)(millis() / 1000);
    uint8_t sec = bcd_to_u8(Wire.read() & 0x7F);
    uint8_t min = bcd_to_u8(Wire.read() & 0x7F);
    uint8_t hr  = bcd_to_u8(Wire.read() & 0x3F);
    (void)Wire.read();
    uint8_t day = bcd_to_u8(Wire.read() & 0x3F);
    uint8_t mon = bcd_to_u8(Wire.read() & 0x1F);
    int yr = 2000 + bcd_to_u8(Wire.read());
    // Approximate Unix epoch (UTC) without pulling heavy timezones
    static const int mdays[12] = {0,31,59,90,120,151,181,212,243,273,304,334};
    uint32_t days = (uint32_t)(yr - 1970) * 365U + (uint32_t)((yr - 1969) / 4);
    if (mon >= 1 && mon <= 12) days += (uint32_t)mdays[mon - 1];
    days += (uint32_t)(day > 0 ? day - 1 : 0);
    if (mon > 2 && (yr % 4 == 0)) days += 1;
    return days * 86400U + (uint32_t)hr * 3600U + (uint32_t)min * 60U + sec;
}

static bool read_mpu6050(float &accel_mag_g, float &gyro_rms_dps) {
    Wire.beginTransmission(MPU6050_ADDR);
    Wire.write(0x3B);
    if (Wire.endTransmission(false) != 0) return false;
    if (Wire.requestFrom((int)MPU6050_ADDR, 14) != 14) return false;
    auto rd16 = []() -> int16_t { return (int16_t)((Wire.read() << 8) | Wire.read()); };
    float ax = rd16() / 16384.0f;
    float ay = rd16() / 16384.0f;
    float az = rd16() / 16384.0f;
    (void)rd16(); // temp
    float gx = rd16() / 131.0f;
    float gy = rd16() / 131.0f;
    float gz = rd16() / 131.0f;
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
        Serial.printf("{\"idx\":%d,\"epoch\":%lu,\"ev\":%u,\"ch\":%u->%u,\"snr_drop\":%.1f,\"flags\":%u,\"hash\":\"%02x%02x%02x%02x\"}\n",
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

static uint8_t select_best_ch(uint8_t cur) {
    const uint8_t cands[3] = {1, 6, 11};
    uint8_t best = (cur == 11) ? 1 : 11;
    int32_t lowest_nf = 0;
    for (int i = 0; i < 3; ++i) {
        if (cands[i] == cur) continue;
        esp_wifi_set_channel(cands[i], WIFI_SECOND_CHAN_NONE);
        portENTER_CRITICAL(&g_mux);
        g_noise_sum = 0; g_pkt_cnt = 0;
        portEXIT_CRITICAL(&g_mux);
        delay(60);
        portENTER_CRITICAL(&g_mux);
        int32_t nf = g_pkt_cnt > 0 ? g_noise_sum / (int32_t)g_pkt_cnt : -95;
        portEXIT_CRITICAL(&g_mux);
        if (nf < lowest_nf) { lowest_nf = nf; best = cands[i]; }
    }
    return best;
}

void setup() {
    Serial.begin(SERIAL_BAUD);
    delay(200);
    Wire.begin(I2C_SDA, I2C_SCL);
    pinMode(PIR_GPIO, INPUT);

    // Wake MPU6050 (0x69)
    Wire.beginTransmission(MPU6050_ADDR);
    Wire.write(0x6B);
    Wire.write(0x00);
    Wire.endTransmission();

    WiFi.mode(WIFI_STA);
    WiFi.disconnect(true, true);
    esp_wifi_set_promiscuous(true);
    esp_wifi_set_promiscuous_rx_cb(&promisc_cb);
    esp_wifi_set_channel(g_cur_channel, WIFI_SECOND_CHAN_NONE);

    append_forensic_record(EVENT_BOOT, 0, g_cur_channel, g_cur_channel, 0.0f, 0);
    g_last_tick_ms = millis();
    Serial.println("{\"status\":\"esp32_standalone_ready\",\"model\":\"model_lgbm.h\"}");
}

void loop() {
    while (Serial.available() > 0) {
        char c = (char)Serial.read();
        if (c == '\n' || c == '\r') {
            g_cmd.trim();
            if (g_cmd == "DUMP") dump_and_verify_ledger();
            g_cmd = "";
        } else if (g_cmd.length() < 16) {
            g_cmd += c;
        }
    }

    const uint32_t now = millis();
    if (now - g_last_tick_ms < TICK_MS) return;
    g_last_tick_ms = now;

    int32_t r_sum, n_sum;
    uint32_t p_cnt, rt_cnt;
    portENTER_CRITICAL(&g_mux);
    r_sum = g_rssi_sum; n_sum = g_noise_sum; p_cnt = g_pkt_cnt; rt_cnt = g_retry_cnt;
    g_rssi_sum = 0; g_noise_sum = 0; g_pkt_cnt = 0; g_retry_cnt = 0;
    portEXIT_CRITICAL(&g_mux);

    float rssi = p_cnt > 0 ? (float)r_sum / p_cnt : g_rssi_base;
    float nf = p_cnt > 0 ? (float)n_sum / p_cnt : g_noise_base;
    float retry = p_cnt > 0 ? (float)rt_cnt / p_cnt : 0.0f;
    float pdr = 1.0f - retry;
    float jitter = 2.0f + 50.0f * retry * retry;

    float accel_mag = 1.0f, gyro_rms = 0.0f;
    bool imu_ok = read_mpu6050(accel_mag, gyro_rms);
    int pir = digitalRead(PIR_GPIO);
    g_pir_dur_s = pir ? (g_pir_dur_s + 0.1f) : 0.0f;

    if (!g_base_init) { g_rssi_base = rssi; g_noise_base = nf; g_base_init = true; }
    float rssi_drop = g_rssi_base - rssi;
    float noise_rise = nf - g_noise_base;
    float snr_drop = (g_rssi_base - g_noise_base) - (rssi - nf);
    float burst = (noise_rise >= 4.0f || retry >= 0.25f || snr_drop >= 6.0f) ? 1.0f : 0.0f;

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

    // Compute 1 s rolling stds
    float r_mean = 0, a_mean = 0;
    for (int i = 0; i < g_1s_count; ++i) { r_mean += g_rssi_1s[i]; a_mean += g_accel_1s[i]; }
    r_mean /= g_1s_count; a_mean /= g_1s_count;
    float r_var = 0, a_var = 0;
    for (int i = 0; i < g_1s_count; ++i) {
        float dr = g_rssi_1s[i] - r_mean; r_var += dr * dr;
        float da = g_accel_1s[i] - a_mean; a_var += da * da;
    }
    float rssi_std = sqrtf(r_var / g_1s_count);
    float imu_var = a_var / g_1s_count;

    // 3 s causal summaries
    float sd_mean=0, sd_min=g_snr_drop_buf[0], sd_max=g_snr_drop_buf[0];
    float nr_mean=0, nr_max=g_noise_rise_buf[0];
    float rt_mean=0, rt_max=g_retry_buf[0];
    float pd_min=g_pdr_buf[0], jt_max=g_jitter_buf[0], br_mean=0;
    for (int i = 0; i < g_buf_count; ++i) {
        float sd = g_snr_drop_buf[i], nr = g_noise_rise_buf[i], rt = g_retry_buf[i];
        sd_mean += sd; if (sd < sd_min) sd_min = sd; if (sd > sd_max) sd_max = sd;
        nr_mean += nr; if (nr > nr_max) nr_max = nr;
        rt_mean += rt; if (rt > rt_max) rt_max = rt;
        if (g_pdr_buf[i] < pd_min) pd_min = g_pdr_buf[i];
        if (g_jitter_buf[i] > jt_max) jt_max = g_jitter_buf[i];
        br_mean += g_burst_buf[i];
    }
    sd_mean /= g_buf_count; nr_mean /= g_buf_count; rt_mean /= g_buf_count; br_mean /= g_buf_count;
    float sd_var = 0;
    for (int i = 0; i < g_buf_count; ++i) { float d = g_snr_drop_buf[i] - sd_mean; sd_var += d * d; }
    float sd_std = sqrtf(sd_var / g_buf_count);

    double features[MODEL_NUM_FEATURES] = {
        rssi_drop, noise_rise, snr_drop, rssi_std, retry, pdr, jitter,
        sd_mean, sd_std, sd_min, sd_max, arr_percentile90(g_snr_drop_buf, g_buf_count),
        nr_mean, nr_max, arr_percentile90(g_noise_rise_buf, g_buf_count),
        rt_mean, rt_max, arr_percentile90(g_retry_buf, g_buf_count),
        pd_min, jt_max, br_mean,
        accel_mag, imu_var, gyro_rms, (double)pir, g_pir_dur_s
    };

    int64_t t_inf0 = esp_timer_get_time();
    int cls = model_predict_class(features);
    int64_t inf_us = esp_timer_get_time() - t_inf0;

    bool imu_moving = imu_ok && (imu_var >= 0.02f || gyro_rms >= 8.0f);
    bool rf_anom = (cls == 3) || (noise_rise >= 8.0f && retry >= 0.35f);
    uint8_t flags = (imu_ok ? 0 : FLAG_SENSOR_DEGRADED) | (pir ? FLAG_PIR_ACTIVE : 0);

    if (rf_anom) g_anomaly_dur_s += 0.1f; else g_anomaly_dur_s = 0.0f;
    if (!imu_moving && !pir) g_quiet_dur_s += 0.1f; else g_quiet_dur_s = 0.0f;

    bool confirmed = false;
    if (rf_anom) {
        if (imu_moving && noise_rise >= 12.0f && retry >= 0.45f) {
            confirmed = true; flags |= FLAG_MOBILITY_OVERRIDE;
        } else if (pir && g_anomaly_dur_s > 4.5f) {
            confirmed = true; flags |= FLAG_PIR_TIMEOUT;
        } else if (!imu_moving && !pir && (g_quiet_dur_s >= 1.5f || !imu_ok)) {
            confirmed = true;
        }
    } else if (!imu_moving && !pir && imu_ok) {
        g_rssi_base = (1.0f - EWMA_ALPHA) * g_rssi_base + EWMA_ALPHA * rssi;
        g_noise_base = (1.0f - EWMA_ALPHA) * g_noise_base + EWMA_ALPHA * nf;
    }

    if (confirmed && (now - g_last_hop_ms >= 10000)) {
        g_last_hop_ms = now;
        uint8_t old_ch = g_cur_channel;
        uint8_t new_ch = select_best_ch(old_ch);
        esp_wifi_set_channel(new_ch, WIFI_SECOND_CHAN_NONE);
        g_cur_channel = new_ch;
        flags |= FLAG_CHANNEL_HOP_OK;
        append_forensic_record(EVENT_CONFIRMED_JAMMING, 0, old_ch, new_ch, snr_drop, flags);
    }
    if (!imu_ok) {
        append_forensic_record(EVENT_SENSOR_FAULT, 0, g_cur_channel, g_cur_channel, 0.0f, FLAG_SENSOR_DEGRADED);
    }

    Serial.printf(
        "{\"t_ms\":%lu,\"ch\":%u,\"cls\":%d,\"confirmed\":%s,\"inf_us\":%lld,\"heap\":%lu,"
        "\"snr_drop\":%.2f,\"noise_rise\":%.2f,\"retry\":%.3f,\"imu_var\":%.4f,\"pir\":%d}\n",
        (unsigned long)now, g_cur_channel, cls, confirmed ? "true" : "false",
        (long long)inf_us, (unsigned long)ESP.getFreeHeap(),
        snr_drop, noise_rise, retry, imu_var, pir
    );
}
