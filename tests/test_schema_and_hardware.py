"""Unit tests for unified schema, Raspberry Pi 3 hardware pin map, and 16-byte EEPROM struct."""

from __future__ import annotations

from pathlib import Path

import pytest

from common.hardware import (
    AT24C32_I2C_ADDR,
    BACKUP_CHANNEL,
    BACKUP_FREQ_MHZ,
    DS3231_I2C_ADDR,
    FORENSIC_RECORD_SIZE,
    ForensicEvent,
    I2C_BUS_ID,
    MPU6050_I2C_ADDR,
    MockEdgeHAL,
    PIR_GPIO_BCM_PIN,
    PRIMARY_CHANNEL,
    PRIMARY_FREQ_MHZ,
    WIFI_INTERFACE,
)
from common.schema import (
    CLASS_ID_TO_NAME,
    LABEL_CONFIRMED_JAMMING,
    UNIFIED_SCHEMA_COLUMNS,
    validate_physical_consistency,
)


def test_exact_pi3_pin_and_bus_map():
    assert WIFI_INTERFACE == "wlan0"
    assert PRIMARY_CHANNEL == 1 and PRIMARY_FREQ_MHZ == 2412
    assert BACKUP_CHANNEL == 11 and BACKUP_FREQ_MHZ == 2462
    assert I2C_BUS_ID == 1
    assert MPU6050_I2C_ADDR == 0x69
    assert DS3231_I2C_ADDR == 0x68
    assert AT24C32_I2C_ADDR == 0x57
    assert MPU6050_I2C_ADDR != DS3231_I2C_ADDR
    assert PIR_GPIO_BCM_PIN == 17


def test_exact_four_class_labels():
    assert CLASS_ID_TO_NAME == {
        0: "Normal_Static",
        1: "Device_Mobility",
        2: "Human_Shadowing",
        3: "Confirmed_Jamming",
    }


def test_unified_schema_columns():
    expected = [
        "rssi_dbm",
        "delta_rssi_db",
        "rssi_rolling_std",
        "noise_floor_dbm",
        "snr_db",
        "packet_retry_rate",
        "pdr",
        "jitter_ms",
        "imu_accel_mag_g",
        "imu_accel_var",
        "imu_gyro_rms_dps",
        "pir_state",
        "pir_active_duration_s",
        "timestamp_s",
        "scenario_id",
        "jammer_type",
        "jsr_db",
        "label",
    ]
    assert UNIFIED_SCHEMA_COLUMNS == expected


def test_forensic_eeprom_16_byte_roundtrip_and_crc():
    ev = ForensicEvent(
        timestamp_unix=1_735_275_600,
        event_code=LABEL_CONFIRMED_JAMMING,
        old_channel=1,
        new_channel=11,
        rssi_dbm=-64.3,
        snr_db=2.7,
        packet_retry_rate=0.815,
        rf_anomaly_prob=0.942,
        pir_active=True,
        imu_moving=False,
        pir_timeout_override=True,
        channel_hop_ok=True,
    )
    packed = ev.pack()
    assert len(packed) == 16 == FORENSIC_RECORD_SIZE

    unpacked = ForensicEvent.unpack(packed)
    assert unpacked == ev

    # Flip one bit and verify CRC-8 catches corruption
    corrupted = bytearray(packed)
    corrupted[5] ^= 0x01
    with pytest.raises(ValueError, match="CRC-8"):
        ForensicEvent.unpack(bytes(corrupted))


def test_mock_hal_eeprom_and_channel_hop():
    hal = MockEdgeHAL(initial_channel=1)
    assert hal.channel_hop(11) is True
    assert hal.current_channel == 11
    ev = ForensicEvent(
        timestamp_unix=hal.read_rtc_unix(),
        event_code=3,
        old_channel=1,
        new_channel=11,
        rssi_dbm=-60.0,
        snr_db=1.0,
        packet_retry_rate=0.75,
        rf_anomaly_prob=0.95,
        channel_hop_ok=True,
    )
    offset = hal.write_eeprom_record(ev)
    assert offset == 0
    recs = hal.read_eeprom_records()
    assert len(recs) == 1
    assert recs[0].new_channel == 11


def test_no_forbidden_microcontroller_references():
    repo_root = Path(__file__).resolve().parent.parent
    forbidden = "esp" + "32"
    offenders = []
    for path in repo_root.rglob("*"):
        if ".venv" in path.parts or ".git" in path.parts or "__pycache__" in path.parts:
            continue
        if path.suffix in {".py", ".md", ".txt", ".toml", ".sh", ".yaml", ".json"}:
            if path.name == "test_schema_and_hardware.py":
                continue
            txt = path.read_text(encoding="utf-8", errors="ignore").lower()
            if forbidden in txt:
                offenders.append(str(path.relative_to(repo_root)))
    assert offenders == [], f"Unexpected microcontroller references found: {offenders}"


def test_physics_validator_rejects_impossible_rows():
    import pandas as pd

    bad_df = pd.DataFrame(
        [
            # Normal_Static with huge IMU motion variance -> reject
            {
                "rssi_dbm": -58.0, "delta_rssi_db": 0.0, "rssi_rolling_std": 0.5,
                "noise_floor_dbm": -92.0, "snr_db": 34.0, "packet_retry_rate": 0.02,
                "pdr": 0.98, "jitter_ms": 1.8, "imu_accel_mag_g": 1.15,
                "imu_accel_var": 0.09, "imu_gyro_rms_dps": 20.0, "pir_state": 0,
                "pir_active_duration_s": 0.0, "timestamp_s": 0.0, "scenario_id": "bad1",
                "jammer_type": "none", "jsr_db": 0.0, "label": 0,
            },
            # Confirmed_Jamming with short PIR pulse (< 4.0 s) -> reject
            {
                "rssi_dbm": -62.0, "delta_rssi_db": -2.0, "rssi_rolling_std": 1.2,
                "noise_floor_dbm": -65.0, "snr_db": 3.0, "packet_retry_rate": 0.80,
                "pdr": 0.18, "jitter_ms": 80.0, "imu_accel_mag_g": 1.0,
                "imu_accel_var": 0.001, "imu_gyro_rms_dps": 0.5, "pir_state": 1,
                "pir_active_duration_s": 1.5, "timestamp_s": 1.5, "scenario_id": "bad2",
                "jammer_type": "constant", "jsr_db": 8.0, "label": 3,
            },
        ]
    )
    res = validate_physical_consistency(bad_df)
    assert res["is_valid"].tolist() == [False, False]
