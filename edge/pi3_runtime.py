"""Continuous 10 Hz edge runtime daemon for Raspberry Pi 3 (Mode 1 Hybrid & Linux fallback).

Modes:
    --mode live    Continuous 10 Hz daemon reading real sensors + ESP32 USB probe
                   (/dev/ttyUSB* or /dev/ttyACM* @ 921600 baud) or Linux wlan0 telemetry.
    --mode replay  Replays a CSV/Parquet trace through the EXACT same streaming EWMA
                   baseline, 3 s causal feature extractor, ML model, context gate,
                   watchdog, and hash-chained AT24C32 mock ledger.
    --mode demo    Self-contained offline demo showcasing Normal -> Mobility ->
                   Shadowing -> Confirmed_Jamming -> Adaptive Ch 1/6/11 failover.

Strictly passive / legal only: read-only telemetry & defensive failover.
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import logging
import re
import signal
import subprocess
import time
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd

from common.conformal import ConformalDecisionGate, STATE_SUSPICIOUS_PROBE
from common.features import (
    JAMMER_3CLASS_ORDER,
    MULTIMODAL_TEMPORAL_FEATURES,
    STAGE1_RF_TEMPORAL_FEATURES,
    StreamingFeatureExtractor,
    refine_sweeping_from_probe,
)
from common.hardware import (
    AT24C32_I2C_ADDR,
    DS3231_I2C_ADDR,
    ESP32_SERIAL_BAUD,
    I2C_BUS_ID,
    ImuSample,
    MPU6050_I2C_ADDR,
    PIR_GPIO_BCM_PIN,
    SensorWatchdog,
    WIFI_INTERFACE,
    create_hal,
    parse_iw_survey_channel_scores,
)
from common.schema import CLASS_ID_TO_NAME, LABEL_NORMAL_STATIC, SAMPLE_PERIOD_S, WINDOW_SAMPLES
from track_b_decision_based.context_gate import ContextGateConfig, ContextGateEngine

logger = logging.getLogger(__name__)
REPO_ROOT = Path(__file__).resolve().parent.parent

_STOP_REQUESTED = False


def _handle_signal(signum: int, _frame: Any) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    logger.info("Received signal %d; shutting down cleanly after current tick.", signum)


def discover_esp32_probe_port() -> Optional[str]:
    """Auto-detect an attached ESP32 USB serial probe (/dev/ttyUSB* or /dev/ttyACM*)."""
    candidates = sorted(glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*"))
    return candidates[0] if candidates else None


class Esp32ProbeClient:
    """Non-blocking 921600-baud JSONL reader for the Mode 1 ESP32 passive Wi-Fi probe."""

    def __init__(self, port: str, baud: int = ESP32_SERIAL_BAUD) -> None:
        import serial  # type: ignore[import-not-found]

        self.port = port
        self._ser = serial.Serial(port, baudrate=baud, timeout=0.05)
        self._last_frame: Optional[dict[str, Any]] = None
        logger.info("Connected to ESP32 probe on %s @ %d baud", port, baud)

    def read_latest(self) -> Optional[dict[str, Any]]:
        latest: Optional[dict[str, Any]] = None
        while self._ser.in_waiting > 0:
            raw = self._ser.readline().decode("utf-8", errors="ignore").strip()
            if not raw.startswith("{"):
                continue
            try:
                parsed = json.loads(raw)
                if "rssi_dbm" in parsed:
                    latest = parsed
            except json.JSONDecodeError:
                continue
        if latest is not None:
            self._last_frame = latest
        return self._last_frame

    def request_scan(self) -> None:
        try:
            self._ser.write(b"SCAN\n")
        except Exception:
            pass

    def close(self) -> None:
        self._ser.close()


def _parse_iw_link(text: str) -> float:
    m = re.search(r"signal:\s*(-?\d+(?:\.\d+)?)\s*dBm", text)
    return float(m.group(1)) if m else -65.0


def _parse_iw_station_dump(text: str) -> tuple[float, float]:
    """Extract (packet_retry_rate, pdr) from `iw dev wlan0 station dump`."""
    tx_pkts = re.search(r"tx packets:\s*(\d+)", text)
    tx_retries = re.search(r"tx retries:\s*(\d+)", text)
    tx_failed = re.search(r"tx failed:\s*(\d+)", text)
    total = float(tx_pkts.group(1)) if tx_pkts else 0.0
    retries = float(tx_retries.group(1)) if tx_retries else 0.0
    failed = float(tx_failed.group(1)) if tx_failed else 0.0
    if total <= 0.0:
        return 0.0, 1.0
    retry_rate = max(0.0, min(1.0, retries / total))
    pdr = max(0.0, min(1.0, 1.0 - (failed / total)))
    return retry_rate, pdr


def _parse_iw_survey_noise(text: str) -> float:
    m = re.search(r"in use\s*(?:\n.*?){0,4}noise:\s*(-?\d+(?:\.\d+)?)\s*dBm", text)
    if m:
        return float(m.group(1))
    m2 = re.search(r"noise:\s*(-?\d+(?:\.\d+)?)\s*dBm", text)
    return float(m2.group(1)) if m2 else -92.0


def _measure_gateway_jitter_ms(prev_rtt_ms: Optional[float]) -> tuple[float, Optional[float]]:
    """Lightweight non-blocking gateway ICMP ping jitter estimate."""
    try:
        route_out = subprocess.check_output(
            ["ip", "route", "show", "default"], text=True, timeout=0.5, stderr=subprocess.DEVNULL
        )
        m_gw = re.search(r"default via (\S+)", route_out)
        if not m_gw:
            return 2.0, prev_rtt_ms
        gw = m_gw.group(1)
        ping_out = subprocess.check_output(
            ["ping", "-c", "1", "-W", "1", gw], text=True, timeout=1.2, stderr=subprocess.DEVNULL
        )
        m_rtt = re.search(r"time=([0-9.]+)\s*ms", ping_out)
        if not m_rtt:
            return 2.0, prev_rtt_ms
        rtt = float(m_rtt.group(1))
        jitter = abs(rtt - prev_rtt_ms) if prev_rtt_ms is not None else 0.5
        return jitter, rtt
    except Exception:
        return 2.0, prev_rtt_ms


def harvest_linux_wlan0_telemetry(
    iface: str = WIFI_INTERFACE,
    prev_rtt_ms: Optional[float] = None,
) -> tuple[dict[str, Any], Optional[float]]:
    """Harvest full read-only Linux telemetry on `wlan0` when no ESP32 probe is attached."""
    rssi = -65.0
    noise = -92.0
    retry = 0.0
    pdr = 1.0
    ch_scores: dict[int, float] = {}

    try:
        link_out = subprocess.check_output(
            ["iw", "dev", iface, "link"], text=True, timeout=0.8, stderr=subprocess.DEVNULL
        )
        rssi = _parse_iw_link(link_out)
    except Exception:
        pass

    try:
        survey_out = subprocess.check_output(
            ["iw", "dev", iface, "survey", "dump"], text=True, timeout=0.8, stderr=subprocess.DEVNULL
        )
        noise = _parse_iw_survey_noise(survey_out)
        ch_scores = parse_iw_survey_channel_scores(survey_out)
    except Exception:
        pass

    try:
        sta_out = subprocess.check_output(
            ["iw", "dev", iface, "station", "dump"], text=True, timeout=0.8, stderr=subprocess.DEVNULL
        )
        retry, pdr = _parse_iw_station_dump(sta_out)
    except Exception:
        pass

    jitter, new_rtt = _measure_gateway_jitter_ms(prev_rtt_ms)
    return (
        {
            "rssi_dbm": rssi,
            "noise_floor_dbm": noise,
            "retry_ratio": retry,
            "pdr": pdr,
            "jitter_ms": jitter,
            "csi_var": 0.0,
            "deauth_cnt": 0,
            "ch_scores": ch_scores,
        },
        new_rtt,
    )


def _load_stage1_rf_scorer(track_b_dir: Path):
    meta = json.loads((track_b_dir / "stage1_results.json").read_text(encoding="utf-8"))
    best = meta["best_model"]
    if best == "pytorch_mlp_onnx":
        scaler = joblib.load(track_b_dir / "stage1_scaler.joblib")
        sess = ort.InferenceSession(
            str(track_b_dir / "stage1_mlp.onnx"), providers=["CPUExecutionProvider"]
        )

        def score(x: np.ndarray) -> float:
            xs = scaler.transform(x).astype(np.float32)
            lg = sess.run(None, {"rf_features": xs})[0]
            return float(1.0 / (1.0 + np.exp(-np.clip(lg[0], -30.0, 30.0))))

        return best, score

    mfile = "stage1_lgbm.joblib" if best == "lightgbm" else "stage1_rf.joblib"
    model = joblib.load(track_b_dir / mfile)
    return best, lambda x: float(model.predict_proba(x)[0, 1])


def _load_track_a_multimodal(track_a_dir: Path):
    meta = json.loads((track_a_dir / "track_a_model_results.json").read_text(encoding="utf-8"))
    mpath = track_a_dir / "track_a_lgbm.joblib"
    model = joblib.load(mpath)
    jtype_path = track_a_dir / "track_a_jammer_type_lgbm.joblib"
    jtype_model = joblib.load(jtype_path) if jtype_path.exists() else None
    return meta.get("best_model", "lightgbm"), model, jtype_model


def run_runtime(
    mode: str = "demo",
    ticks: int = 80,
    replay_path: Optional[Path] = None,
    esp32_port: Optional[str] = None,
    track: str = "hybrid",
    probe_override: Any = None,
) -> list[dict[str, Any]]:
    """Run the 10 Hz continuous/replay/demo runtime loop."""
    global _STOP_REQUESTED
    _STOP_REQUESTED = False
    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    hal_mode = "pi3" if mode == "live" else "mock"
    hal = create_hal(mode=hal_mode)
    watchdog = SensorWatchdog()
    extractor = StreamingFeatureExtractor(warmup_ticks=15 if mode != "live" else 300)
    gate = ContextGateEngine(ContextGateConfig(), hal=hal)
    accel_hist: collections.deque[float] = collections.deque(maxlen=WINDOW_SAMPLES)
    ch_scores_hist: collections.deque[dict[int, float]] = collections.deque(maxlen=100)

    track_a_dir = REPO_ROOT / "track_a_synthetic" / "artifacts"
    track_b_dir = REPO_ROOT / "track_b_decision_based" / "artifacts"
    _s1_name, s1_score = _load_stage1_rf_scorer(track_b_dir)
    _ta_name, ta_model, jtype_model = _load_track_a_multimodal(track_a_dir)
    jtype_names = list(JAMMER_3CLASS_ORDER)

    conf_path = track_a_dir / "conformal_calibration.json"
    conformal_gate: Optional[ConformalDecisionGate] = (
        ConformalDecisionGate.load(conf_path) if conf_path.exists() else None
    )

    probe: Any = probe_override
    if probe is None and mode == "live":
        port = esp32_port or discover_esp32_probe_port()
        if port:
            try:
                probe = Esp32ProbeClient(port)
            except Exception as exc:
                logger.warning("ESP32 probe connect failed on %s (%s); using wlan0 fallback.", port, exc)

    replay_df: Optional[pd.DataFrame] = None
    if mode == "replay":
        if replay_path is None:
            replay_path = track_a_dir / "dataset_test.parquet"
        replay_df = (
            pd.read_parquet(replay_path)
            if replay_path.suffix == ".parquet"
            else pd.read_csv(replay_path)
        )
        ticks = min(ticks, len(replay_df)) if ticks > 0 else len(replay_df)

    logs: list[dict[str, Any]] = []
    prev_rtt_ms: Optional[float] = None
    pir_dur_s = 0.0
    last_label = LABEL_NORMAL_STATIC
    i = 0

    try:
        while not _STOP_REQUESTED and (mode == "live" and ticks <= 0 or i < ticks):
            t0 = time.perf_counter()
            t = round(i * SAMPLE_PERIOD_S, 2)
            i2c_err = False
            imu: Optional[ImuSample] = None
            pir = 0
            esp32_active = False
            ch_scores: dict[int, float] = {1: 80.0, 6: 90.0, 11: 95.0}

            if mode == "demo":
                if i < 20:  # 2.0 s normal baseline
                    rssi, nf, retry, pdr, jitter = -58.0, -92.0, 0.03, 0.97, 2.0
                    hal.set_mock_sensors(ImuSample(0.0, 0.0, 1.0 + 0.002 * (i % 3), 0.2, 0.1, 0.3), 0)
                elif i < 40:  # 2.0 s benign mobility fade (suppressed)
                    rssi, nf, retry, pdr, jitter = -69.0, -92.0, 0.18, 0.80, 11.0
                    hal.set_mock_sensors(ImuSample(0.35 * (1 if i % 2 else -1), 0.2, 1.05, 18.0, 10.0, 14.0), 0)
                elif i < 80:  # 4.0 s broadband jamming while quiet -> confirm + hop to Ch 11 + hash chain log
                    rssi, nf, retry, pdr, jitter = -60.0, -64.0, 0.84, 0.14, 92.0
                    hal.set_mock_sensors(ImuSample(0.0, 0.0, 1.0 + 0.001 * (i % 2), 0.2, 0.2, 0.1), 0)
                    ch_scores = {1: 12.0, 6: 65.0, 11: 94.0}
                else:
                    rssi, nf, retry, pdr, jitter = -59.0, -92.0, 0.04, 0.96, 2.3
                    hal.set_mock_sensors(ImuSample(0.0, 0.0, 1.0, 0.2, 0.1, 0.2), 0)
                imu = hal.read_imu()
                pir = hal.read_pir()
            elif mode == "replay" and replay_df is not None:
                r = replay_df.iloc[i]
                rssi = float(r["rssi_dbm"])
                nf = float(r["noise_floor_dbm"])
                retry = float(r["packet_retry_rate"])
                pdr = float(r["pdr"])
                jitter = float(r["jitter_ms"])
                imu_var_hint = float(r["imu_accel_var"])
                gyro_hint = float(r["imu_gyro_rms_dps"])
                pir = int(r["pir_state"])
                imu = ImuSample(0.0, 0.0, float(r["imu_accel_mag_g"]), gyro_hint, gyro_hint, gyro_hint)
            else:
                # Live Raspberry Pi 3 hardware mode OR injected virtual probe mode
                if probe is not None:
                    frame = probe.read_latest()
                    if frame is not None:
                        esp32_active = True
                        rssi = float(frame.get("rssi_dbm", -65.0))
                        nf = float(frame.get("noise_floor_dbm", -92.0))
                        retry = float(frame.get("retry_ratio", 0.0))
                        pdr = max(0.0, min(1.0, 1.0 - retry))
                        jitter = float(frame.get("jitter_ms", 2.0))
                        raw_scores = frame.get("ch_scores", {})
                        if isinstance(raw_scores, dict):
                            ch_scores = {int(k): float(v) for k, v in raw_scores.items()}
                    else:
                        tel, prev_rtt_ms = harvest_linux_wlan0_telemetry(WIFI_INTERFACE, prev_rtt_ms)
                        rssi, nf, retry, pdr, jitter = (
                            tel["rssi_dbm"], tel["noise_floor_dbm"], tel["retry_ratio"], tel["pdr"], tel["jitter_ms"]
                        )
                        ch_scores = tel["ch_scores"]
                else:
                    tel, prev_rtt_ms = harvest_linux_wlan0_telemetry(WIFI_INTERFACE, prev_rtt_ms)
                    rssi, nf, retry, pdr, jitter = (
                        tel["rssi_dbm"], tel["noise_floor_dbm"], tel["retry_ratio"], tel["pdr"], tel["jitter_ms"]
                    )
                    ch_scores = tel["ch_scores"]
                try:
                    imu = hal.read_imu()
                    pir = hal.read_pir()
                except Exception as exc:
                    logger.warning("Sensor I2C/GPIO read error: %s", exc)
                    i2c_err = True

            ch_scores_hist.append(ch_scores)

            wd = watchdog.check(
                t,
                imu=imu,
                pir_state=pir if not i2c_err else None,
                i2c_error=i2c_err,
                hal=hal,
                current_channel=gate.current_channel,
            )

            if imu is not None:
                accel_hist.append(imu.accel_mag_g)
                accel_var = (
                    imu_var_hint
                    if mode == "replay"
                    else (float(np.var(accel_hist)) if len(accel_hist) > 1 else 0.0)
                )
                gyro_rms = imu.gyro_rms_dps
                accel_mag = imu.accel_mag_g
            else:
                accel_var, gyro_rms, accel_mag = 0.0, 0.0, 1.0

            pir_dur_s = round(pir_dur_s + SAMPLE_PERIOD_S, 3) if pir == 1 else 0.0

            feats = extractor.push(
                rssi_dbm=rssi,
                noise_floor_dbm=nf,
                packet_retry_rate=retry,
                pdr=pdr,
                jitter_ms=jitter,
                imu_accel_mag_g=accel_mag,
                imu_accel_var=accel_var,
                imu_gyro_rms_dps=gyro_rms,
                pir_state=pir,
                pir_active_duration_s=pir_dur_s,
                is_normal_static=(last_label == LABEL_NORMAL_STATIC and not wd.degraded),
            )

            rf_vec = np.array([[feats[c] for c in STAGE1_RF_TEMPORAL_FEATURES]], dtype=np.float32)
            rf_prob = s1_score(rf_vec)

            jtype_est = "none"
            if (
                jtype_model is not None
                and rf_prob >= 0.50
                and getattr(jtype_model, "n_features_in_", 0) == rf_vec.shape[1]
            ):
                j_id = int(jtype_model.predict(rf_vec)[0])
                jtype_est = jtype_names[min(j_id, len(jtype_names) - 1)]
                jtype_est = refine_sweeping_from_probe(jtype_est, list(ch_scores_hist))

            conformal_state = "N/A"
            if track == "track_a":
                mm_vec = np.array([[feats[c] for c in MULTIMODAL_TEMPORAL_FEATURES]], dtype=np.float32)
                probs = np.asarray(ta_model.predict_proba(mm_vec)[0], dtype=np.float64)
                ta_cls = int(np.argmax(probs))
                if conformal_gate is not None:
                    cdec = conformal_gate.decide(probs)
                    conformal_state = cdec.state
                    if cdec.state == STATE_SUSPICIOUS_PROBE:
                        if probe is not None and hasattr(probe, "request_scan"):
                            probe.request_scan()
                        reason = "conformal_suspicious_probe_hold"
                        label_name = STATE_SUSPICIOUS_PROBE
                        last_label = ta_cls
                    else:
                        last_label = ta_cls
                        label_name = CLASS_ID_TO_NAME[ta_cls]
                        reason = f"track_a_ml_{jtype_est}" if ta_cls == 3 else "track_a_ml"
                else:
                    last_label = ta_cls
                    label_name = CLASS_ID_TO_NAME[ta_cls]
                    reason = f"track_a_ml_{jtype_est}" if ta_cls == 3 else "track_a_ml"
                triggered = False
                ch_now = gate.current_channel
            else:
                dec = gate.update(
                    timestamp_s=t,
                    rf_anomaly_prob=rf_prob,
                    imu_accel_var=accel_var,
                    imu_gyro_rms_dps=gyro_rms,
                    pir_state=pir,
                    rssi_dbm=rssi,
                    snr_db=rssi - nf,
                    packet_retry_rate=retry,
                    noise_rise_db=feats["noise_rise_db"],
                    snr_drop_db=feats["snr_drop_db"],
                    jammer_type=jtype_est,
                    ch_scores=ch_scores,
                    esp32_csi_active=esp32_active,
                    sensor_degraded=wd.degraded,
                )
                last_label = dec.label
                label_name = dec.label_name
                reason = dec.reason
                triggered = dec.triggered_mitigation
                ch_now = dec.ch_after

            logs.append(
                {
                    "t": t,
                    "label": label_name,
                    "conformal_state": conformal_state,
                    "jammer_type": jtype_est,
                    "rf_prob": round(rf_prob, 3),
                    "reason": reason,
                    "triggered": triggered,
                    "channel": ch_now,
                    "esp32_csi": esp32_active,
                    "degraded": wd.degraded,
                }
            )
            i += 1
            if mode == "live":
                elapsed = time.perf_counter() - t0
                if elapsed < SAMPLE_PERIOD_S:
                    time.sleep(SAMPLE_PERIOD_S - elapsed)
    finally:
        if probe is not None:
            probe.close()

    logger.info(
        "Runtime stopped after %d ticks. AT24C32 chained records=%d",
        len(logs),
        len(hal.read_eeprom_records()),
    )
    return logs


def main() -> None:
    parser = argparse.ArgumentParser(description="Raspberry Pi 3 dual-mode 10 Hz edge daemon.")
    parser.add_argument("--mode", choices=["live", "replay", "demo"], default="demo")
    parser.add_argument("--track", choices=["hybrid", "track_a"], default="hybrid")
    parser.add_argument("--ticks", type=int, default=80)
    parser.add_argument("--replay-path", type=Path, default=None)
    parser.add_argument("--esp32-port", type=str, default=None)
    parser.add_argument("--print-pinmap", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.print_pinmap:
        print(
            json.dumps(
                {
                    "mode1_pi3_wifi": WIFI_INTERFACE,
                    "mode1_esp32_serial_baud": ESP32_SERIAL_BAUD,
                    "i2c_bus": I2C_BUS_ID,
                    "mpu6050_addr": hex(MPU6050_I2C_ADDR),
                    "ds3231_addr": hex(DS3231_I2C_ADDR),
                    "at24c32_addr": hex(AT24C32_I2C_ADDR),
                    "pir_pi3_bcm_gpio": PIR_GPIO_BCM_PIN,
                    "pir_esp32_gpio": 27,
                },
                indent=2,
            )
        )
        return

    logs = run_runtime(
        mode=args.mode,
        ticks=args.ticks,
        replay_path=args.replay_path,
        esp32_port=args.esp32_port,
        track=args.track,
    )
    print(json.dumps(logs[-6:], indent=2))


if __name__ == "__main__":
    main()
