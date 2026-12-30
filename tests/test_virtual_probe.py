"""Tests for VirtualEsp32ProbeClient, multi-channel sweeping refiner, and hybrid runtime integration."""

from __future__ import annotations

from common.features import refine_sweeping_from_probe
from edge.pi3_runtime import run_runtime
from edge.virtual_esp32_probe import VirtualEsp32ProbeClient, generate_probe_frame


def test_sweeping_refiner_upgrades_sequential_multichannel_drops():
    # Sequential drop across Ch 1 -> Ch 6 -> Ch 11 upgrades to "sweeping"
    sweep_hist = [
        {1: 92.0, 6: 92.0, 11: 92.0},
        {1: 30.0, 6: 92.0, 11: 92.0},
        {1: 92.0, 6: 25.0, 11: 92.0},
        {1: 92.0, 6: 92.0, 11: 28.0},
    ]
    assert refine_sweeping_from_probe("intermittent_or_sweeping", sweep_hist) == "sweeping"

    # Fixed single-channel periodic drop stays "intermittent_or_sweeping"
    periodic_hist = [
        {1: 92.0, 6: 92.0, 11: 92.0},
        {1: 22.0, 6: 92.0, 11: 92.0},
        {1: 92.0, 6: 92.0, 11: 92.0},
        {1: 24.0, 6: 92.0, 11: 92.0},
    ]
    assert refine_sweeping_from_probe("intermittent_or_sweeping", periodic_hist) == "intermittent_or_sweeping"

    # Simultaneous drops across Ch 1, 6, 11 at the exact same tick MUST NOT return "sweeping"
    simultaneous_wideband_hist = [
        {1: 92.0, 6: 92.0, 11: 92.0},
        {1: 20.0, 6: 22.0, 11: 18.0},
        {1: 21.0, 6: 23.0, 11: 19.0},
        {1: 92.0, 6: 92.0, 11: 92.0},
    ]
    assert (
        refine_sweeping_from_probe("intermittent_or_sweeping", simultaneous_wideband_hist)
        == "intermittent_or_sweeping"
    )

    # Constant or reactive labels are untouched
    assert refine_sweeping_from_probe("constant", sweep_hist) == "constant"
    assert refine_sweeping_from_probe("reactive", sweep_hist) == "reactive"


def test_virtual_esp32_probe_drives_pi3_runtime():
    probe = VirtualEsp32ProbeClient(
        scenario_schedule=[
            ("Normal_Static", 15),
            ("Confirmed_Jamming", 25),
        ],
        seed=7,
    )
    frame = generate_probe_frame(t_ms=0, ch=1, scenario="Sweeping_Jamming", tick_idx=0)
    assert set(frame.keys()) >= {"rssi_dbm", "noise_floor_dbm", "retry_ratio", "deauth_cnt", "csi_var", "ch_scores"}

    logs = run_runtime(mode="demo", ticks=40, track="hybrid", probe_override=probe)
    assert len(logs) == 40
    # Verify final stage ran through normal demo path without error
    assert logs[-1]["label"] in {"Normal_Static", "Device_Mobility", "Human_Shadowing", "Confirmed_Jamming"}


def test_esp32_standalone_capture_parser(tmp_path):
    import csv
    import json
    from common.schema import UNIFIED_SCHEMA_COLUMNS
    from edge.capture_lab_data import capture_lab_session, parse_standalone_frame_to_row

    class _FakeSerial:
        def __init__(self, lines):
            self.written = []
            self._lines = list(lines)

        def write(self, data: bytes):
            self.written.append(data.decode("ascii"))

        def flush(self):
            pass

        def readline(self) -> bytes:
            return self._lines.pop(0) if self._lines else b""

        def close(self):
            pass

    sample_frames = [
        b'{"status":"esp32_standalone_ready","model":"model_lgbm.h"}\n',
        b'{"settime_ok":true,"rtc_epoch":1767086400}\n',
        (
            json.dumps(
                {
                    "t_ms": 100,
                    "rtc_epoch": 1767086400,
                    "ch": 1,
                    "rssi_dbm": -58.5,
                    "noise_floor_dbm": -92.0,
                    "retry_ratio": 0.04,
                    "pdr": 0.96,
                    "jitter_ms": 2.1,
                    "csi_var": 0.12,
                    "imu_accel_mag_g": 1.002,
                    "imu_accel_var": 0.0004,
                    "imu_gyro_rms_dps": 0.35,
                    "pir_state": 0,
                    "pir_active_duration_s": 0.0,
                    "state": "Normal_Static",
                    "conformal_decision": "NORMAL",
                    "infer_us": 42,
                    "free_heap": 214000,
                }
            )
            + "\n"
        ).encode("utf-8"),
        (
            json.dumps(
                {
                    "t_ms": 200,
                    "rtc_epoch": 1767086400,
                    "ch": 1,
                    "rssi_dbm": -61.0,
                    "noise_floor_dbm": -91.5,
                    "retry_ratio": 0.06,
                    "pdr": 0.94,
                    "jitter_ms": 2.8,
                    "csi_var": 0.15,
                    "imu_accel_mag_g": 1.005,
                    "imu_accel_var": 0.0006,
                    "imu_gyro_rms_dps": 0.42,
                    "pir_state": 0,
                    "pir_active_duration_s": 0.0,
                    "state": "Normal_Static",
                    "conformal_decision": "NORMAL",
                    "infer_us": 39,
                    "free_heap": 213800,
                }
            )
            + "\n"
        ).encode("utf-8"),
    ]

    assert parse_standalone_frame_to_row("not json", label="Normal_Static", scenario_id="s", tick_index=0) is None
    assert (
        parse_standalone_frame_to_row(
            '{"scan_complete":true,"ch_scores":{"1":90}}',
            label="Normal_Static",
            scenario_id="s",
            tick_index=0,
        )
        is None
    )

    fake_ser = _FakeSerial(sample_frames)
    csv_path = capture_lab_session(
        label="Normal_Static",
        duration_s=0.2,
        out_dir=tmp_path,
        mode="esp32-standalone",
        port="FAKE0",
        serial_override=fake_ser,
    )
    assert any(cmd.startswith("SETTIME ") and cmd.endswith("\n") for cmd in fake_ser.written)
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == UNIFIED_SCHEMA_COLUMNS
        rows = list(reader)
    assert len(rows) == 2
    assert float(rows[0]["rssi_dbm"]) == -58.5
    assert float(rows[1]["delta_rssi_db"]) == -2.5
    assert int(rows[0]["label"]) == 0

