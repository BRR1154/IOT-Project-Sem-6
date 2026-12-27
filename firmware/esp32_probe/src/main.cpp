/*
 * Team-14-AIM-B — Mode 1 Passive 2.4 GHz Wi-Fi CSI & Promiscuous Probe Firmware
 *
 * STRICTLY PASSIVE / 100% LEGAL:
 *   - Only receives/counts 802.11 frames and CSI metadata via ESP-IDF callbacks.
 *   - Zero frame injection, zero deauthentication, zero RF transmission.
 *
 * Streams one compact JSONL telemetry frame every 100 ms (10 Hz) at 921600 baud:
 *   {"t_ms":12340,"ch":1,"rssi_dbm":-61.2,"rssi_min":-67.0,"noise_floor_dbm":-92.0,
 *    "retry_ratio":0.08,"deauth_cnt":0,"jitter_ms":2.1,"csi_var":0.142,
 *    "ch_scores":{"1":88,"6":92,"11":95}}
 *
 * Serial command:
 *   SCAN\n  -> immediately performs a brief passive Ch 1 / 6 / 11 health sweep.
 */

#include <Arduino.h>
#include <WiFi.h>
#include "esp_wifi.h"
#include "esp_timer.h"
#include <math.h>
#include <string.h>

static constexpr uint32_t SERIAL_BAUD = 921600;
static constexpr uint32_t REPORT_PERIOD_MS = 100;   // 10 Hz
static constexpr uint32_t SWEEP_INTERVAL_MS = 5000; // Passive Ch 1/6/11 sweep every 5 s
static constexpr uint32_t SWEEP_DWELL_MS = 120;
static constexpr uint8_t SWEEP_CHANNELS[3] = {1, 6, 11};

struct WindowStats {
    int32_t rssi_sum;
    int32_t rssi_min;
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
static uint8_t g_home_channel = 1;
static float g_ch_scores[3] = {90.0f, 90.0f, 90.0f};
static uint32_t g_last_report_ms = 0;
static uint32_t g_last_sweep_ms = 0;
static String g_cmd_buf;

static void reset_window(WindowStats &w) {
    w.rssi_sum = 0;
    w.rssi_min = 0;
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
        is_retry = (fc1 & 0x08) != 0; // IEEE 802.11 Retry bit
        if (type == WIFI_PKT_MGMT) {
            const uint8_t subtype = (fc0 & 0xF0);
            if (subtype == 0xC0 || subtype == 0xA0) { // Deauth / Disassoc
                is_deauth = true;
            } else if (subtype == 0x80) { // Beacon
                is_beacon = true;
            }
        }
    }

    const int64_t now_us = esp_timer_get_time();

    portENTER_CRITICAL(&g_mux);
    g_stats.rssi_sum += rssi;
    g_stats.noise_sum += nf;
    if (g_stats.pkt_count == 0 || rssi < g_stats.rssi_min) {
        g_stats.rssi_min = rssi;
    }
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

static void csi_rx_cb(void *ctx, wifi_csi_info_t *data) {
    (void)ctx;
    if (!data || !data->buf || data->len < 4) return;
    const int8_t *iq = data->buf;
    const int pairs = data->len / 2;
    uint64_t pwr_sum = 0;
    uint64_t pwr_sq_sum = 0;
    uint32_t used = 0;

    // Strictly integer math inside callback (no double / no sqrt)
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

static void run_passive_channel_sweep() {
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
    esp_wifi_set_channel(g_home_channel, WIFI_SECOND_CHAN_NONE);
}

void setup() {
    Serial.begin(SERIAL_BAUD);
    delay(200);
    reset_window(g_stats);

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
    esp_wifi_set_channel(g_home_channel, WIFI_SECOND_CHAN_NONE);

    g_last_report_ms = millis();
    g_last_sweep_ms = millis();
    Serial.println("{\"status\":\"esp32_probe_ready\",\"baud\":921600,\"mode\":\"passive_csi\"}");
}

void loop() {
    // Handle optional host commands (SCAN / CH <1|6|11>)
    while (Serial.available() > 0) {
        char c = (char)Serial.read();
        if (c == '\n' || c == '\r') {
            g_cmd_buf.trim();
            if (g_cmd_buf == "SCAN") {
                run_passive_channel_sweep();
                g_last_sweep_ms = millis();
            } else if (g_cmd_buf.startsWith("CH ")) {
                int ch = g_cmd_buf.substring(3).toInt();
                if (ch == 1 || ch == 6 || ch == 11) {
                    g_home_channel = (uint8_t)ch;
                    esp_wifi_set_channel(g_home_channel, WIFI_SECOND_CHAN_NONE);
                }
            }
            g_cmd_buf = "";
        } else if (g_cmd_buf.length() < 32) {
            g_cmd_buf += c;
        }
    }

    const uint32_t now = millis();
    if (now - g_last_sweep_ms >= SWEEP_INTERVAL_MS) {
        run_passive_channel_sweep();
        g_last_sweep_ms = now;
        g_last_report_ms = now;
        return;
    }

    if (now - g_last_report_ms >= REPORT_PERIOD_MS) {
        g_last_report_ms = now;
        WindowStats snap;
        portENTER_CRITICAL(&g_mux);
        snap = g_stats;
        reset_window(g_stats);
        portEXIT_CRITICAL(&g_mux);

        const float rssi_mean = snap.pkt_count > 0 ? (float)snap.rssi_sum / snap.pkt_count : -65.0f;
        const float rssi_min = snap.pkt_count > 0 ? (float)snap.rssi_min : -65.0f;
        const float nf_mean = snap.pkt_count > 0 ? (float)snap.noise_sum / snap.pkt_count : -92.0f;
        const float retry_ratio = snap.pkt_count > 0 ? (float)snap.retry_count / snap.pkt_count : 0.0f;

        // Compute normalized CSI power variance safely in task context (loop)
        float csi_var = 0.0f;
        if (snap.csi_subcarrier_cnt >= 2) {
            const float mean_pwr = (float)snap.csi_pwr_sum / (float)snap.csi_subcarrier_cnt;
            const float mean_pwr_sq = (float)snap.csi_pwr_sq_sum / (float)snap.csi_subcarrier_cnt;
            const float var_pwr = mean_pwr_sq - (mean_pwr * mean_pwr);
            if (mean_pwr > 1e-3f && var_pwr > 0.0f) {
                csi_var = var_pwr / (mean_pwr * mean_pwr);
            }
        }

        // Compute beacon inter-arrival jitter (ms) safely in task context (loop)
        float jitter_ms = 0.0f;
        if (snap.beacon_iat_cnt >= 2) {
            const float m_ms = ((float)snap.beacon_iat_sum_us / (float)snap.beacon_iat_cnt) / 1000.0f;
            const float m_sq = (float)snap.beacon_iat_sq_us / (float)snap.beacon_iat_cnt;
            const float v = m_sq - (m_ms * m_ms);
            jitter_ms = v > 0.0f ? sqrtf(v) : 0.0f;
        }

        Serial.printf(
            "{\"t_ms\":%lu,\"ch\":%u,\"rssi_dbm\":%.2f,\"rssi_min\":%.2f,"
            "\"noise_floor_dbm\":%.2f,\"retry_ratio\":%.4f,\"deauth_cnt\":%lu,"
            "\"jitter_ms\":%.2f,\"csi_var\":%.5f,"
            "\"ch_scores\":{\"1\":%.1f,\"6\":%.1f,\"11\":%.1f}}\n",
            (unsigned long)now,
            g_home_channel,
            rssi_mean,
            rssi_min,
            nf_mean,
            retry_ratio,
            (unsigned long)snap.deauth_count,
            jitter_ms,
            csi_var,
            g_ch_scores[0],
            g_ch_scores[1],
            g_ch_scores[2]
        );
    }
}
