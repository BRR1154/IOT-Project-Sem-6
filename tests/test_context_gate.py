"""Tests for Stage-2 Physics-Aware ContextGate (mobility override, PIR timeout, SensorWatchdog)."""

from __future__ import annotations

from common.hardware import (
    EVENT_SENSOR_FAULT,
    ImuSample,
    MockEdgeHAL,
    SensorWatchdog,
    verify_eeprom_chain,
)
from common.schema import (
    LABEL_CONFIRMED_JAMMING,
    LABEL_DEVICE_MOBILITY,
    LABEL_HUMAN_SHADOWING,
)
from track_b_decision_based.context_gate import ContextGateConfig, ContextGateEngine


def test_benign_mobility_suppressed_vs_mobility_override_jamming():
    hal = MockEdgeHAL(initial_channel=1)
    hal.set_mock_sensors(rtc_unix=1_735_276_000)
    gate = ContextGateEngine(ContextGateConfig(rf_prob_threshold=0.5), hal=hal)

    # Normal RSSI fade while moving -> suppress
    d_fade = gate.update(
        0.0,
        rf_anomaly_prob=0.89,
        imu_accel_var=0.06,
        imu_gyro_rms_dps=16.0,
        pir_state=0,
        packet_retry_rate=0.20,
        noise_rise_db=2.0,
        snr_drop_db=10.0,
    )
    assert d_fade.label == LABEL_DEVICE_MOBILITY
    assert d_fade.suppressed is True
    assert d_fade.mobility_override is False
    assert d_fade.triggered_mitigation is False

    # Simultaneous motion + broadband jamming (noise_rise >= 12, retry >= 0.45) -> override!
    d_override = gate.update(
        0.1,
        rf_anomaly_prob=0.96,
        imu_accel_var=0.06,
        imu_gyro_rms_dps=16.0,
        pir_state=0,
        packet_retry_rate=0.72,
        noise_rise_db=18.5,
        snr_drop_db=21.0,
        ch_scores={1: 12.0, 6: 95.0, 11: 60.0},
    )
    assert d_override.label == LABEL_CONFIRMED_JAMMING
    assert d_override.suppressed is False
    assert d_override.mobility_override is True
    assert d_override.triggered_mitigation is True
    assert d_override.ch_after == 6  # adaptive selection picked healthiest Ch 6!

    recs = hal.read_eeprom_records()
    assert len(recs) == 1
    assert recs[0].mobility_override is True
    assert verify_eeprom_chain(recs) == (True, -1)


def test_pir_anti_evasion_timeout_over_4_5s():
    hal = MockEdgeHAL(initial_channel=1)
    hal.set_mock_sensors(rtc_unix=1_735_276_100)
    gate = ContextGateEngine(ContextGateConfig(rf_prob_threshold=0.5, pir_timeout_s=4.5), hal=hal)

    by_t = {}
    for i in range(55):
        t = round(i * 0.1, 2)
        by_t[t] = gate.update(
            t,
            rf_anomaly_prob=0.94,
            imu_accel_var=0.001,
            imu_gyro_rms_dps=0.4,
            pir_state=1,
            packet_retry_rate=0.82,
            noise_rise_db=16.0,
            snr_drop_db=19.0,
            ch_scores={1: 10.0, 6: 60.0, 11: 91.0},
        )

    assert by_t[3.0].label == LABEL_HUMAN_SHADOWING and by_t[3.0].suppressed is True
    assert by_t[4.4].label == LABEL_HUMAN_SHADOWING and by_t[4.4].suppressed is True
    assert by_t[4.6].label == LABEL_CONFIRMED_JAMMING
    assert by_t[4.6].pir_timeout_override is True
    assert by_t[4.6].ch_after == 11
    assert verify_eeprom_chain(hal.read_eeprom_records()) == (True, -1)


def test_sensor_watchdog_frozen_imu_stuck_pir_and_degraded_fallback():
    hal = MockEdgeHAL(initial_channel=1)
    hal.set_mock_sensors(rtc_unix=1_735_276_200)
    wd = SensorWatchdog(frozen_imu_limit=20, pir_stuck_high_s=30.0)
    frozen = ImuSample(0.0, 0.0, 1.0, 0.0, 0.0, 0.0)

    # 22 identical IMU samples -> triggers imu_frozen fault
    status = None
    for i in range(23):
        status = wd.check(round(i * 0.1, 2), imu=frozen, pir_state=0, hal=hal)
    assert status is not None and status.degraded is True
    assert "imu_frozen" in status.fault_codes

    # Verify EVENT_SENSOR_FAULT written to EEPROM hash chain
    recs = hal.read_eeprom_records()
    assert any(r.event_code == EVENT_SENSOR_FAULT and r.sensor_degraded for r in recs)
    assert verify_eeprom_chain(recs) == (True, -1)

    # In degraded mode, ContextGate safely falls back to RF-conservative confirmation
    gate = ContextGateEngine(ContextGateConfig(rf_prob_threshold=0.5), hal=hal)
    d = gate.update(
        5.0,
        rf_anomaly_prob=0.91,
        imu_accel_var=0.05,
        imu_gyro_rms_dps=20.0,
        pir_state=1,
        sensor_degraded=True,
    )
    assert d.label == LABEL_CONFIRMED_JAMMING
    assert d.sensor_degraded is True
