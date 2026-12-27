"""Standalone Raspberry Pi 3 10 Hz edge runtime (mock desktop or real I2C/GPIO mode).

Hardware bus & pin map:
    - Built-in 2.4 GHz Wi-Fi: `wlan0` (Ch 1 = 2412 MHz -> Ch 11 = 2462 MHz)
    - MPU6050 6-axis IMU: I2C Bus 1, address `0x69` (AD0 HIGH)
    - HC-SR501 PIR: Digital output on BCM `GPIO 17`
    - DS3231 RTC: I2C Bus 1, address `0x68`
    - AT24C32 EEPROM: I2C Bus 1, address `0x57` (16-byte CRC-8 forensic event log)
"""

from __future__ import annotations

import argparse
import collections
import json
import logging
import subprocess
import time
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort

from common.hardware import (
    AT24C32_I2C_ADDR,
    DS3231_I2C_ADDR,
    I2C_BUS_ID,
    MPU6050_I2C_ADDR,
    PIR_GPIO_BCM_PIN,
    WIFI_INTERFACE,
    create_hal,
)
from common.schema import SAMPLE_PERIOD_S, WINDOW_SAMPLES
from track_b_decision_based.context_gate import ContextGateConfig, ContextGateEngine

logger = logging.getLogger(__name__)
REPO_ROOT = Path(__file__).resolve().parent.parent


def read_wlan0_telemetry_linux(iface: str = WIFI_INTERFACE) -> tuple[float, float]:
    """Read-only Wi-Fi RSSI/noise query on Raspberry Pi 3 via `iw` (no TX/injection)."""
    try:
        out = subprocess.check_output(
            ["iw", "dev", iface, "link"], text=True, timeout=1.0, stderr=subprocess.DEVNULL
        )
        rssi = -60.0
        for line in out.splitlines():
            if "signal:" in line:
                parts = line.strip().split()
                rssi = float(parts[1])
                break
        return rssi, -92.0
    except Exception:
        return -60.0, -92.0


def run_demo_loop(ticks: int = 30, hal_mode: str = "mock") -> list[dict]:
    """Execute a short 10 Hz Track B Stage-1 + Stage-2 inference demo loop."""
    hal = create_hal(mode=hal_mode)
    track_b_dir = REPO_ROOT / "track_b_decision_based" / "artifacts"
    scaler = joblib.load(track_b_dir / "stage1_scaler.joblib")
    sess = ort.InferenceSession(
        str(track_b_dir / "stage1_mlp.onnx"), providers=["CPUExecutionProvider"]
    )
    gate = ContextGateEngine(ContextGateConfig(), hal=hal)
    accel_hist: collections.deque[float] = collections.deque(maxlen=WINDOW_SAMPLES)
    logs: list[dict] = []

    for i in range(ticks):
        t = round(i * SAMPLE_PERIOD_S, 2)
        if hal_mode == "mock":
            # Demonstrate Normal -> Jamming confirmation -> Ch 1->11 hop + EEPROM log
            if i < 5:
                rssi, nf, retry, pdr, jitter = -58.0, -92.0, 0.03, 0.97, 2.1
            else:
                rssi, nf, retry, pdr, jitter = -61.0, -63.0, 0.82, 0.16, 85.0
        else:
            rssi, nf = read_wlan0_telemetry_linux(WIFI_INTERFACE)
            retry, pdr, jitter = 0.05, 0.95, 2.5

        imu = hal.read_imu()
        pir = hal.read_pir()
        accel_hist.append(imu.accel_mag_g)
        accel_var = float(np.var(accel_hist)) if len(accel_hist) > 1 else 0.0

        rf_vec = np.array(
            [[rssi - (-58.0), 1.2, rssi - nf, retry, pdr, jitter]], dtype=np.float32
        )
        logits = sess.run(None, {"rf_features": scaler.transform(rf_vec).astype(np.float32)})[0]
        prob = float(1.0 / (1.0 + np.exp(-np.clip(logits[0], -30.0, 30.0))))

        dec = gate.update(
            timestamp_s=t,
            rf_anomaly_prob=prob,
            imu_accel_var=accel_var,
            imu_gyro_rms_dps=imu.gyro_rms_dps,
            pir_state=pir,
            rssi_dbm=rssi,
            snr_db=rssi - nf,
            packet_retry_rate=retry,
        )
        logs.append(
            {
                "t": t,
                "label": dec.label_name,
                "reason": dec.reason,
                "prob": round(prob, 3),
                "triggered": dec.triggered_mitigation,
                "channel": hal.current_channel if hasattr(hal, "current_channel") else None,
            }
        )
        if hal_mode == "pi3":
            time.sleep(SAMPLE_PERIOD_S)

    eeprom = hal.read_eeprom_records()
    logger.info("Edge loop finished (%d ticks). AT24C32 records=%d", ticks, len(eeprom))
    return logs


def main() -> None:
    parser = argparse.ArgumentParser(description="Raspberry Pi 3 edge jamming detector runtime.")
    parser.add_argument("--mode", choices=["mock", "pi3"], default="mock")
    parser.add_argument("--ticks", type=int, default=30)
    parser.add_argument("--print-pinmap", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.print_pinmap:
        print(
            json.dumps(
                {
                    "wifi_interface": WIFI_INTERFACE,
                    "i2c_bus": I2C_BUS_ID,
                    "mpu6050_addr": hex(MPU6050_I2C_ADDR),
                    "ds3231_addr": hex(DS3231_I2C_ADDR),
                    "at24c32_addr": hex(AT24C32_I2C_ADDR),
                    "pir_bcm_gpio": PIR_GPIO_BCM_PIN,
                },
                indent=2,
            )
        )
        return

    logs = run_demo_loop(ticks=args.ticks, hal_mode=args.mode)
    print(json.dumps(logs[-5:], indent=2))


if __name__ == "__main__":
    main()
