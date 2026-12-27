"""Plug-and-play lab dataset capture CLI for Team-14-AIM-B (passive & legal only).

Usage:
    python -m edge.capture_lab_data --label Normal_Static --duration 180 --out data/lab/
    python -m edge.capture_lab_data --label CoChannel_Saturation --duration 180 --out data/lab/ --mode live
"""

from __future__ import annotations

import argparse
import csv
import logging
import time
from pathlib import Path

from common.hardware import ImuSample, create_hal
from common.schema import SAMPLE_PERIOD_S, UNIFIED_SCHEMA_COLUMNS
from edge.pi3_runtime import Esp32ProbeClient, discover_esp32_probe_port, harvest_linux_wlan0_telemetry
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


def capture_lab_session(
    label: str,
    duration_s: float,
    out_dir: Path,
    mode: str = "virtual",
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts_tag = int(time.time())
    csv_path = out_dir / f"lab_{label}_{ts_tag}.csv"
    n_ticks = max(1, int(round(duration_s / SAMPLE_PERIOD_S)))
    scenario_id = f"lab_{label}_{ts_tag}"

    hal = create_hal(mode="pi3" if mode == "live" else "mock")
    probe = None
    if mode == "live":
        port = discover_esp32_probe_port()
        if port:
            probe = Esp32ProbeClient(port)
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

            import numpy as np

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
    parser.add_argument("--mode", choices=["virtual", "live"], default="virtual")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(capture_lab_session(args.label, args.duration, args.out, mode=args.mode))


if __name__ == "__main__":
    main()
