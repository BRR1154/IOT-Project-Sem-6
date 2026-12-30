"""Plug-and-play lab dataset capture CLI for Team-14-AIM-B (passive & legal only).

Modes:
    - `virtual`:           Simulated Virtual ESP32 probe for offline dry-runs.
    - `live`:              Mode 1 Raspberry Pi 3 (`wlan0`/I2C/GPIO + optional ESP32 USB probe).
    - `esp32-standalone`:  Mode 2 direct laptop -> standalone ESP32 USB-C serial capture
                           (auto-sends `SETTIME <unix_epoch>\\n` to sync DS3231 RTC).

Usage:
    python -m edge.capture_lab_data --label Normal_Static --duration 180 --out data/lab/
    python -m edge.capture_lab_data --label CoChannel_Saturation --duration 180 --out data/lab/ --mode live
    python -m edge.capture_lab_data --label Normal_Static --duration 180 --out data/lab/ \\
        --mode esp32-standalone --port /dev/ttyUSB0 --baud 921600
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from common.hardware import ESP32_SERIAL_BAUD, ImuSample, create_hal
from common.schema import SAMPLE_PERIOD_S, UNIFIED_SCHEMA_COLUMNS
from edge.pi3_runtime import (
    Esp32ProbeClient,
    discover_esp32_probe_port,
    harvest_linux_wlan0_telemetry,
)
from edge.virtual_esp32_probe import VirtualEsp32ProbeClient

logger = logging.getLogger(__name__)
VALID_LAB_LABELS = (
    "Normal_Static",
    "Device_Mobility",
    "Human_Shadowing",
    "CoChannel_Saturation",
)
LABEL_TO_ID = {
    "Normal_Static": 0,
    "Device_Mobility": 1,
    "Human_Shadowing": 2,
    "CoChannel_Saturation": 3,
}


def parse_standalone_frame_to_row(
    raw_line: str | dict[str, Any],
    *,
    label: str,
    scenario_id: str,
    tick_index: int,
    baseline_rssi_dbm: Optional[float] = None,
    rssi_hist: Optional[list[float]] = None,
) -> Optional[tuple[dict[str, Any], float, list[float]]]:
    """Parse one `esp32_standalone` 10 Hz JSONL frame into a `UNIFIED_SCHEMA_COLUMNS` row.

    Returns `None` for non-telemetry status/ACK lines (`status`, `settime_ok`, `scan_complete`,
    `ledger_valid`, malformed JSON) so callers can cleanly skip them.
    """
    if isinstance(raw_line, str):
        line = raw_line.strip()
        if not line.startswith("{"):
            return None
        try:
            frame = json.loads(line)
        except json.JSONDecodeError:
            return None
    else:
        frame = dict(raw_line)

    # Filter out control/command response lines
    if "rssi_dbm" not in frame or "noise_floor_dbm" not in frame:
        return None

    rssi = float(frame["rssi_dbm"])
    nf = float(frame["noise_floor_dbm"])
    retry = float(frame.get("retry_ratio", 0.0))
    pdr = float(frame.get("pdr", max(0.0, min(1.0, 1.0 - retry))))
    jitter = float(frame.get("jitter_ms", 2.0))
    imu_mag = float(frame.get("imu_accel_mag_g", 1.0))
    imu_var = float(frame.get("imu_accel_var", 0.0))
    gyro_rms = float(frame.get("imu_gyro_rms_dps", 0.0))
    pir = int(frame.get("pir_state", 0))
    pir_dur = float(frame.get("pir_active_duration_s", 0.0))

    base = rssi if baseline_rssi_dbm is None else float(baseline_rssi_dbm)
    hist = (list(rssi_hist or []) + [rssi])[-10:]
    ts_s = round(float(frame["t_ms"]) / 1000.0, 3) if "t_ms" in frame else round(tick_index * SAMPLE_PERIOD_S, 3)

    row = {
        "rssi_dbm": round(rssi, 4),
        "delta_rssi_db": round(rssi - base, 4),
        "rssi_rolling_std": round(float(np.std(hist)), 4),
        "noise_floor_dbm": round(nf, 4),
        "snr_db": round(rssi - nf, 4),
        "packet_retry_rate": round(retry, 4),
        "pdr": round(max(0.0, min(1.0, pdr)), 4),
        "jitter_ms": round(jitter, 4),
        "imu_accel_mag_g": round(imu_mag, 5),
        "imu_accel_var": round(imu_var, 6),
        "imu_gyro_rms_dps": round(gyro_rms, 4),
        "pir_state": pir,
        "pir_active_duration_s": round(pir_dur, 3),
        "timestamp_s": ts_s,
        "scenario_id": scenario_id,
        "jammer_type": "constant" if label == "CoChannel_Saturation" else "none",
        "jsr_db": 10.0 if label == "CoChannel_Saturation" else 0.0,
        "label": LABEL_TO_ID[label],
    }
    return row, base, hist


def sync_esp32_rtc_over_serial(ser: Any, unix_epoch: Optional[int] = None) -> int:
    """Send `SETTIME <unix_epoch>\\n` to sync a coin-cell-less DS3231 RTC on standalone ESP32."""
    epoch = int(time.time()) if unix_epoch is None else int(unix_epoch)
    cmd = f"SETTIME {epoch}\n".encode("ascii")
    ser.write(cmd)
    if hasattr(ser, "flush"):
        ser.flush()
    logger.info("Sent RTC sync command: SETTIME %d", epoch)
    return epoch


def _capture_esp32_standalone(
    label: str,
    n_ticks: int,
    csv_path: Path,
    scenario_id: str,
    port: str,
    baud: int,
    serial_override: Any = None,
) -> Path:
    import serial as pyserial  # Lazy import for headless testability

    ser = serial_override if serial_override is not None else pyserial.Serial(port, baud, timeout=1.5)
    try:
        # Allow brief settle if opening physical USB-UART, then sync DS3231 clock
        if serial_override is None:
            time.sleep(0.4)
        sync_esp32_rtc_over_serial(ser)

        baseline_rssi: Optional[float] = None
        rssi_hist: list[float] = []
        written = 0
        t_start = time.monotonic()
        max_wait_s = max(10.0, n_ticks * SAMPLE_PERIOD_S * 3.0)

        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=UNIFIED_SCHEMA_COLUMNS)
            writer.writeheader()
            while written < n_ticks and (time.monotonic() - t_start) < max_wait_s:
                raw = ser.readline()
                if not raw:
                    continue
                text = raw.decode("utf-8", errors="ignore") if isinstance(raw, (bytes, bytearray)) else str(raw)
                parsed = parse_standalone_frame_to_row(
                    text,
                    label=label,
                    scenario_id=scenario_id,
                    tick_index=written,
                    baseline_rssi_dbm=baseline_rssi,
                    rssi_hist=rssi_hist,
                )
                if parsed is None:
                    continue
                row, baseline_rssi, rssi_hist = parsed
                writer.writerow(row)
                written += 1
        logger.info("Captured %d esp32-standalone samples -> %s", written, csv_path)
    finally:
        if serial_override is None:
            ser.close()
    return csv_path


def capture_lab_session(
    label: str,
    duration_s: float,
    out_dir: Path,
    mode: str = "virtual",
    port: Optional[str] = None,
    baud: int = ESP32_SERIAL_BAUD,
    serial_override: Any = None,
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts_tag = int(time.time())
    csv_path = out_dir / f"lab_{label}_{ts_tag}.csv"
    n_ticks = max(1, int(round(duration_s / SAMPLE_PERIOD_S)))
    scenario_id = f"lab_{label}_{ts_tag}"

    if mode == "esp32-standalone":
        resolved_port = port or discover_esp32_probe_port()
        if not resolved_port and serial_override is None:
            raise ValueError("Specify --port <SERIAL_PORT> for --mode esp32-standalone.")
        return _capture_esp32_standalone(
            label=label,
            n_ticks=n_ticks,
            csv_path=csv_path,
            scenario_id=scenario_id,
            port=resolved_port or "",
            baud=baud,
            serial_override=serial_override,
        )

    hal = create_hal(mode="pi3" if mode == "live" else "mock")
    probe = None
    if mode == "live":
        resolved_port = port or discover_esp32_probe_port()
        if resolved_port:
            probe = Esp32ProbeClient(resolved_port, baud=baud)
    else:
        scn = "Confirmed_Jamming" if label == "CoChannel_Saturation" else label
        probe = VirtualEsp32ProbeClient(scenario_schedule=[(scn, n_ticks)], seed=ts_tag % 10000)

    prev_rtt = None
    pir_dur = 0.0
    baseline_rssi = None
    rssi_hist: list[float] = []
    accel_hist: list[float] = []

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=UNIFIED_SCHEMA_COLUMNS)
        writer.writeheader()
        for i in range(n_ticks):
            t0 = time.perf_counter()
            if probe is not None:
                frame = probe.read_latest() or {}
                rssi = float(frame.get("rssi_dbm", -65.0))
                nf = float(frame.get("noise_floor_dbm", -92.0))
                retry = float(frame.get("retry_ratio", 0.0))
                pdr = max(0.0, min(1.0, 1.0 - retry))
                jitter = float(frame.get("jitter_ms", 2.0))
            else:
                tel, prev_rtt = harvest_linux_wlan0_telemetry(prev_rtt_ms=prev_rtt)
                rssi, nf, retry, pdr, jitter = (
                    tel["rssi_dbm"], tel["noise_floor_dbm"], tel["retry_ratio"], tel["pdr"], tel["jitter_ms"]
                )

            if baseline_rssi is None:
                baseline_rssi = rssi
            rssi_hist = (rssi_hist + [rssi])[-10:]
            imu = hal.read_imu() if mode == "live" else ImuSample(0.0, 0.0, 1.0, 0.4, 0.3, 0.2)
            pir = hal.read_pir() if mode == "live" else (1 if label == "Human_Shadowing" else 0)
            accel_hist = (accel_hist + [imu.accel_mag_g])[-10:]
            pir_dur = round(pir_dur + SAMPLE_PERIOD_S, 3) if pir else 0.0

            writer.writerow(
                {
                    "rssi_dbm": round(rssi, 4),
                    "delta_rssi_db": round(rssi - baseline_rssi, 4),
                    "rssi_rolling_std": round(float(np.std(rssi_hist)), 4),
                    "noise_floor_dbm": round(nf, 4),
                    "snr_db": round(rssi - nf, 4),
                    "packet_retry_rate": round(retry, 4),
                    "pdr": round(pdr, 4),
                    "jitter_ms": round(jitter, 4),
                    "imu_accel_mag_g": round(imu.accel_mag_g, 5),
                    "imu_accel_var": round(float(np.var(accel_hist)), 6),
                    "imu_gyro_rms_dps": round(imu.gyro_rms_dps, 4),
                    "pir_state": int(pir),
                    "pir_active_duration_s": pir_dur,
                    "timestamp_s": round(i * SAMPLE_PERIOD_S, 3),
                    "scenario_id": scenario_id,
                    "jammer_type": "constant" if label == "CoChannel_Saturation" else "none",
                    "jsr_db": 10.0 if label == "CoChannel_Saturation" else 0.0,
                    "label": LABEL_TO_ID[label],
                }
            )
            if mode == "live":
                rem = SAMPLE_PERIOD_S - (time.perf_counter() - t0)
                if rem > 0:
                    time.sleep(rem)

    if probe is not None:
        probe.close()
    logger.info("Captured %d lab samples -> %s", n_ticks, csv_path)
    return csv_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture labeled 10 Hz passive lab telemetry.")
    parser.add_argument("--label", choices=VALID_LAB_LABELS, required=True)
    parser.add_argument("--duration", type=float, default=180.0)
    parser.add_argument("--out", type=Path, default=Path("data/lab"))
    parser.add_argument("--mode", choices=["virtual", "live", "esp32-standalone"], default="virtual")
    parser.add_argument("--port", type=str, default=None, help="Serial port (e.g. /dev/ttyUSB0 or COM5)")
    parser.add_argument("--baud", type=int, default=ESP32_SERIAL_BAUD)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(
        capture_lab_session(
            args.label,
            args.duration,
            args.out,
            mode=args.mode,
            port=args.port,
            baud=args.baud,
        )
    )


if __name__ == "__main__":
    main()
