"""Unit tests for Track B public RF harmonizer and Stage-2 deterministic context gate."""

from __future__ import annotations

import numpy as np
import pandas as pd

from common.hardware import MockEdgeHAL
from common.schema import (
    LABEL_CONFIRMED_JAMMING,
    LABEL_DEVICE_MOBILITY,
    LABEL_HUMAN_SHADOWING,
    LABEL_NORMAL_STATIC,
    ROOM_INVARIANT_RF_FEATURES,
)
from track_b_decision_based.context_gate import ContextGateConfig, ContextGateEngine
from track_b_decision_based.prepare_public_rf import (
    extract_iq_windows_alhazbi,
    harmonize_generic_rf_dataframe,
)


def test_generic_rf_harmonizer_room_invariant_schema():
    raw = pd.DataFrame(
        {
            "rssi": [-55.0, -56.0, -55.5, -62.0, -64.0, -65.0],
            "noise_floor": [-92.0, -92.0, -92.0, -70.0, -68.0, -67.0],
            "retry_rate": [2, 3, 2, 70, 82, 85],  # percent auto-scaled to [0, 1]
            "label": ["normal", "normal", "normal", "jamming", "jamming", "jamming"],
        }
    )
    out = harmonize_generic_rf_dataframe(raw, "generic_csv", "test_scn")
    for col in ROOM_INVARIANT_RF_FEATURES:
        assert col in out.columns
    assert out["packet_retry_rate"].max() <= 1.0
    assert out["rf_anomaly"].tolist() == [0, 0, 0, 1, 1, 1]


def test_alhazbi_iq_window_extractor():
    rng = np.random.default_rng(0)
    iq = (rng.normal(0, 1, 4096) + 1j * rng.normal(0, 1, 4096))
    df = extract_iq_windows_alhazbi(iq, label=1, scenario_id="iq_01", samples_per_window=1024)
    assert len(df) == 4
    assert (df["rf_anomaly"] == 1).all()
    assert df["source"].iloc[0] == "alhazbi_zenodo"


def test_context_gate_normal_and_mobility_suppression():
    hal = MockEdgeHAL(initial_channel=1)
    gate = ContextGateEngine(ContextGateConfig(rf_prob_threshold=0.5), hal=hal)

    d_norm = gate.update(0.0, rf_anomaly_prob=0.12, imu_accel_var=0.001, imu_gyro_rms_dps=0.4, pir_state=0)
    assert d_norm.label == LABEL_NORMAL_STATIC
    assert not d_norm.triggered_mitigation

    d_mob = gate.update(0.1, rf_anomaly_prob=0.91, imu_accel_var=0.05, imu_gyro_rms_dps=18.0, pir_state=0)
    assert d_mob.label == LABEL_DEVICE_MOBILITY
    assert d_mob.suppressed is True
    assert not d_mob.triggered_mitigation
    assert hal.current_channel == 1


def test_context_gate_quiet_confirm_1_5s_triggers_hop_and_eeprom():
    hal = MockEdgeHAL(initial_channel=1)
    hal.set_mock_sensors(rtc_unix=1_735_275_600)
    gate = ContextGateEngine(
        ContextGateConfig(rf_prob_threshold=0.5, quiet_confirm_s=1.5),
        hal=hal,
    )
    decisions = []
    for i in range(25):  # 2.4 s quiet + high RF anomaly
        decisions.append(
            gate.update(
                timestamp_s=round(i * 0.1, 2),
                rf_anomaly_prob=0.95,
                imu_accel_var=0.001,
                imu_gyro_rms_dps=0.5,
                pir_state=0,
                rssi_dbm=-61.0,
                snr_db=2.0,
                packet_retry_rate=0.82,
            )
        )
    # Before 1.5 s quiet -> hysteresis hold
    assert decisions[5].suppressed is True
    # After >= 1.5 s quiet -> Confirmed_Jamming + exactly one hop + one EEPROM log
    confirmed = [d for d in decisions if d.label == LABEL_CONFIRMED_JAMMING]
    assert len(confirmed) >= 1
    assert sum(1 for d in decisions if d.triggered_mitigation) == 1
    assert hal.current_channel == 11
    recs = hal.read_eeprom_records()
    assert len(recs) == 1
    assert recs[0].old_channel == 1 and recs[0].new_channel == 11
    assert recs[0].pir_timeout_override is False


def test_context_gate_pir_timeout_anti_evasion_attack():
    """Attacker keeps PIR active indefinitely; gate MUST override after 4.5 s."""
    hal = MockEdgeHAL(initial_channel=1)
    hal.set_mock_sensors(rtc_unix=1_735_275_650)
    gate = ContextGateEngine(
        ContextGateConfig(rf_prob_threshold=0.5, pir_timeout_s=4.5, quiet_confirm_s=1.5),
        hal=hal,
    )
    by_t = {}
    for i in range(60):  # 0.0 s to 5.9 s
        t = round(i * 0.1, 2)
        by_t[t] = gate.update(
            timestamp_s=t,
            rf_anomaly_prob=0.93,
            imu_accel_var=0.001,
            imu_gyro_rms_dps=0.4,
            pir_state=1,  # continuously triggered PIR
            rssi_dbm=-60.0,
            snr_db=1.5,
            packet_retry_rate=0.85,
        )

    # At 2.5 s and 4.4 s -> still suppressed as Human_Shadowing
    assert by_t[2.5].label == LABEL_HUMAN_SHADOWING and by_t[2.5].suppressed is True
    assert by_t[4.4].label == LABEL_HUMAN_SHADOWING and by_t[4.4].suppressed is True

    # At 4.6 s -> anti-evasion timeout fires Confirmed_Jamming + Ch 1->11 + EEPROM!
    assert by_t[4.6].label == LABEL_CONFIRMED_JAMMING
    assert by_t[4.6].pir_timeout_override is True
    assert by_t[4.6].triggered_mitigation is True
    assert hal.current_channel == 11
    recs = hal.read_eeprom_records()
    assert len(recs) == 1
    assert recs[0].pir_timeout_override is True
    assert recs[0].pir_active is True
