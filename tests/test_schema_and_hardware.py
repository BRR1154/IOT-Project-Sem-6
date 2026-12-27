"""Unit tests for unified schema, dual-mode Pi 3 + ESP32 pin map, and hash-chained EEPROM struct."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from common.hardware import (
    AT24C32_I2C_ADDR,
    BACKUP_CHANNEL,
    BACKUP_FREQ_MHZ,
    DS3231_I2C_ADDR,
    ESP32_I2C_SCL_PIN,
    ESP32_I2C_SDA_PIN,
    ESP32_PIR_GPIO_PIN,
    ESP32_SERIAL_BAUD,
    EVENT_CONFIRMED_JAMMING,
    FORENSIC_RECORD_SIZE,
    ForensicEvent,
    GENESIS_CHAIN_HASH,
    I2C_BUS_ID,
    JAMMER_CONSTANT,
    MPU6050_I2C_ADDR,
    MockEdgeHAL,
    PIR_GPIO_BCM_PIN,
    PRIMARY_CHANNEL,
    PRIMARY_FREQ_MHZ,
    WIFI_INTERFACE,
    build_flags,
    verify_eeprom_chain,
)
from common.schema import (
    CLASS_ID_TO_NAME,
    UNIFIED_SCHEMA_COLUMNS,
    validate_physical_consistency,
)


def test_exact_dual_mode_pin_and_bus_map():
    assert WIFI_INTERFACE == "wlan0"
    assert PRIMARY_CHANNEL == 1 and PRIMARY_FREQ_MHZ == 2412
    assert BACKUP_CHANNEL == 11 and BACKUP_FREQ_MHZ == 2462
    assert I2C_BUS_ID == 1
    assert MPU6050_I2C_ADDR == 0x69
    assert DS3231_I2C_ADDR == 0x68
    assert AT24C32_I2C_ADDR == 0x57
    assert MPU6050_I2C_ADDR != DS3231_I2C_ADDR
    assert PIR_GPIO_BCM_PIN == 17
    assert ESP32_PIR_GPIO_PIN == 27
    assert (ESP32_I2C_SDA_PIN, ESP32_I2C_SCL_PIN) == (21, 22)
    assert ESP32_SERIAL_BAUD == 921600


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


def test_forensic_eeprom_16_byte_hash_chain_roundtrip():
    ev = ForensicEvent(
        rtc_epoch=1_735_275_600,
        event_code=EVENT_CONFIRMED_JAMMING,
        jammer_type=JAMMER_CONSTANT,
        ch_before=1,
        ch_after=11,
        snr_drop_x2=36,
        flags=build_flags(pir_timeout=True, pir_active=True, channel_hop_ok=True),
        seq_lo=1,
    ).with_chain_hash(GENESIS_CHAIN_HASH)
    packed = ev.pack()
    assert len(packed) == 16 == FORENSIC_RECORD_SIZE
    unpacked = ForensicEvent.unpack(packed)
    assert unpacked == ev
    assert verify_eeprom_chain([unpacked]) == (True, -1)

    # Flip one bit and verify SHA-256 chain catches tampering
    corrupted = bytearray(packed)
    corrupted[5] ^= 0x01
    bad_ev = ForensicEvent.unpack(bytes(corrupted))
    ok, bad_idx = verify_eeprom_chain([bad_ev])
    assert ok is False and bad_idx == 0


def test_mock_hal_eeprom_and_adaptive_channel_hop():
    hal = MockEdgeHAL(initial_channel=1)
    assert hal.channel_hop(ch_scores={1: 15.0, 6: 96.0, 11: 70.0}) is True
    assert hal.current_channel == 6
    ev = ForensicEvent(
        rtc_epoch=hal.read_rtc_unix(),
        event_code=EVENT_CONFIRMED_JAMMING,
        jammer_type=JAMMER_CONSTANT,
        ch_before=1,
        ch_after=6,
        snr_drop_x2=30,
        flags=build_flags(channel_hop_ok=True),
        seq_lo=hal.next_seq_lo(),
    )
    offset = hal.write_eeprom_record(ev)
    assert offset == 0
    recs = hal.read_eeprom_records()
    assert len(recs) == 1
    assert recs[0].ch_after == 6
    assert verify_eeprom_chain(recs) == (True, -1)


def test_no_tensorflow_or_illegal_tx_references():
    repo_root = Path(__file__).resolve().parent.parent
    offenders = []
    for path in repo_root.rglob("*"):
        if ".venv" in path.parts or ".git" in path.parts or "__pycache__" in path.parts:
            continue
        if path.suffix in {".py", ".cpp", ".h", ".toml", ".txt"} and path.name != "test_schema_and_hardware.py":
            txt = path.read_text(encoding="utf-8", errors="ignore").lower()
            if "import tensorflow" in txt or "esp_wifi_80211_tx" in txt:
                offenders.append(str(path.relative_to(repo_root)))
    assert offenders == [], f"Disallowed imports/TX calls found: {offenders}"


def test_physics_validator_rejects_impossible_rows():
    bad_df = pd.DataFrame(
        [
            {
                "rssi_dbm": -58.0, "delta_rssi_db": 0.0, "rssi_rolling_std": 0.5,
                "noise_floor_dbm": -92.0, "snr_db": 34.0, "packet_retry_rate": 0.02,
                "pdr": 0.98, "jitter_ms": 1.8, "imu_accel_mag_g": 1.15,
                "imu_accel_var": 0.09, "imu_gyro_rms_dps": 20.0, "pir_state": 0,
                "pir_active_duration_s": 0.0, "timestamp_s": 0.0, "scenario_id": "bad1",
                "jammer_type": "none", "jsr_db": 0.0, "label": 0,
            },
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


def test_strict_causality_no_future_peeking():
    """Modifying ANY row at t' > t MUST produce bit-for-bit identical features at tick <= t."""
    import numpy as np
    from common.features import (
        MULTIMODAL_TEMPORAL_FEATURES,
        add_room_invariant_temporal_features,
    )

    n = 40
    rng = np.random.default_rng(123)
    base = pd.DataFrame(
        {
            "rssi_dbm": -58.0 + rng.normal(0.0, 0.8, size=n),
            "noise_floor_dbm": -92.0 + rng.normal(0.0, 0.4, size=n),
            "packet_retry_rate": np.clip(0.04 + rng.normal(0.0, 0.01, size=n), 0.0, 1.0),
            "pdr": np.clip(0.96 + rng.normal(0.0, 0.01, size=n), 0.0, 1.0),
            "jitter_ms": np.clip(2.0 + rng.normal(0.0, 0.3, size=n), 0.1, 100.0),
            "imu_accel_mag_g": 1.0 + rng.normal(0.0, 0.005, size=n),
            "imu_accel_var": np.full(n, 0.001),
            "imu_gyro_rms_dps": np.full(n, 0.4),
            "pir_state": np.zeros(n, dtype=np.int64),
            "pir_active_duration_s": np.zeros(n),
            "timestamp_s": np.round(np.arange(n) * 0.1, 3),
            "scenario_id": "causal_test_0",
        }
    )

    # Mutate all rows strictly AFTER cutoff tick t = 19 (t' >= 20)
    mutated = base.copy()
    mutated.loc[20:, "rssi_dbm"] -= 35.0
    mutated.loc[20:, "noise_floor_dbm"] += 30.0
    mutated.loc[20:, "packet_retry_rate"] = 0.99
    mutated.loc[20:, "pdr"] = 0.01
    mutated.loc[20:, "jitter_ms"] = 250.0
    mutated.loc[20:, "imu_accel_var"] = 0.25
    mutated.loc[20:, "pir_state"] = 1

    f_base = add_room_invariant_temporal_features(base)
    f_mut = add_room_invariant_temporal_features(mutated)

    for col in MULTIMODAL_TEMPORAL_FEATURES:
        a = f_base.loc[:19, col].to_numpy(dtype=np.float64)
        b = f_mut.loc[:19, col].to_numpy(dtype=np.float64)
        assert np.array_equal(a, b), f"Future peeking detected in feature '{col}'!"

