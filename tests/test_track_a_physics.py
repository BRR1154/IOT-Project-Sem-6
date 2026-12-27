"""Unit tests for Track A Sionna RT physics simulation and NeMo Data Designer validation."""

from __future__ import annotations

import numpy as np
import pytest

from common.schema import (
    LABEL_CONFIRMED_JAMMING,
    LABEL_DEVICE_MOBILITY,
    LABEL_HUMAN_SHADOWING,
    LABEL_NORMAL_STATIC,
    validate_dataframe_schema,
    validate_physical_consistency,
)
from track_a_synthetic.sionna_rf_sim import (
    HALF_WAVELENGTH_M,
    IndoorRoomConfig,
    simulate_scenario,
)


def test_2412_mhz_half_wavelength():
    # 2.412 GHz half-wavelength ~ 6.22 cm
    assert 0.061 <= HALF_WAVELENGTH_M <= 0.063


def test_normal_static_vs_device_mobility_imu_coupling():
    static_df = simulate_scenario(
        IndoorRoomConfig(scenario_id="s_static", label=LABEL_NORMAL_STATIC, engine="analytic"),
        seed=7,
    )
    mob_df = simulate_scenario(
        IndoorRoomConfig(
            scenario_id="s_mob",
            label=LABEL_DEVICE_MOBILITY,
            walking_speed_mps=1.2,
            engine="analytic",
        ),
        seed=7,
    )
    ok_s, err_s = validate_dataframe_schema(static_df)
    ok_m, err_m = validate_dataframe_schema(mob_df)
    assert ok_s, err_s
    assert ok_m, err_m

    assert static_df["imu_accel_var"].mean() < 0.005
    assert mob_df["imu_accel_var"].mean() > 0.015
    assert mob_df["imu_gyro_rms_dps"].mean() > 8.0
    # Stationary gravity vector should average ~1.0 g
    assert abs(static_df["imu_accel_mag_g"].mean() - 1.0) < 0.02
    # Mobility produces stronger RSSI variance due to multipath fading
    assert mob_df["rssi_rolling_std"].mean() > static_df["rssi_rolling_std"].mean()


def test_human_shadowing_pir_coupling():
    shad_df = simulate_scenario(
        IndoorRoomConfig(
            scenario_id="s_shad",
            label=LABEL_HUMAN_SHADOWING,
            shadow_depth_db=11.0,
            pir_hold_s=3.0,
            duration_s=10.0,
            engine="analytic",
        ),
        seed=11,
    )
    ok, errs = validate_dataframe_schema(shad_df)
    assert ok, errs
    assert (shad_df["pir_state"] == 1).any()
    assert shad_df["delta_rssi_db"].min() <= -6.0
    # PIR active duration monotonically increments by 0.1 s inside pulses
    assert shad_df["pir_active_duration_s"].max() >= 2.0
    assert shad_df["imu_accel_var"].mean() < 0.005


@pytest.mark.parametrize("jtype", ["constant", "periodic", "reactive", "sweeping"])
def test_all_four_jammer_models_valid_and_bounded(jtype: str):
    jam_df = simulate_scenario(
        IndoorRoomConfig(
            scenario_id=f"s_jam_{jtype}",
            label=LABEL_CONFIRMED_JAMMING,
            jammer_type=jtype,
            jsr_db=10.0,
            duration_s=10.0,
            engine="analytic",
        ),
        seed=21,
    )
    ok, errs = validate_dataframe_schema(jam_df)
    assert ok, errs
    assert (jam_df["pir_state"] == 0).all()
    assert jam_df["imu_accel_var"].mean() < 0.005
    assert (jam_df["jammer_type"] == jtype).all()
    # Jammer elevates noise floor noticeably above thermal baseline (-92 dBm)
    assert jam_df["noise_floor_dbm"].max() > -80.0
    assert validate_physical_consistency(jam_df)["is_valid"].all()


def test_sionna_rt_native_cpu_smoke():
    df = simulate_scenario(
        IndoorRoomConfig(
            scenario_id="s_sionna_native",
            label=LABEL_NORMAL_STATIC,
            duration_s=2.0,
            engine="sionna",
        ),
        seed=99,
    )
    ok, errs = validate_dataframe_schema(df)
    assert ok, errs
    assert len(df) == 20
    assert np.all(np.isfinite(df["rssi_dbm"].to_numpy()))
