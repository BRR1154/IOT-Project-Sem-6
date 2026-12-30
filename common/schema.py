"""Unified multimodal feature schema and validation rules shared by Track A and Track B.

Sampling specification:
    - Synchronized 100 ms intervals (10 Hz).
    - 1-second sliding window = 10 consecutive samples.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

SAMPLE_RATE_HZ: float = 10.0
SAMPLE_PERIOD_S: float = 0.1
WINDOW_DURATION_S: float = 1.0
WINDOW_SAMPLES: int = 10

LABEL_NORMAL_STATIC: int = 0
LABEL_DEVICE_MOBILITY: int = 1
LABEL_HUMAN_SHADOWING: int = 2
LABEL_CONFIRMED_JAMMING: int = 3

CLASS_ID_TO_NAME: dict[int, str] = {
    LABEL_NORMAL_STATIC: "Normal_Static",
    LABEL_DEVICE_MOBILITY: "Device_Mobility",
    LABEL_HUMAN_SHADOWING: "Human_Shadowing",
    LABEL_CONFIRMED_JAMMING: "Confirmed_Jamming",
}

CLASS_NAME_TO_ID: dict[str, int] = {v: k for k, v in CLASS_ID_TO_NAME.items()}

CLASS_ACTION: dict[int, str] = {
    LABEL_NORMAL_STATIC: "Idle",
    LABEL_DEVICE_MOBILITY: "Suppress Alert",
    LABEL_HUMAN_SHADOWING: "Suppress Alert",
    LABEL_CONFIRMED_JAMMING: "Channel Hop (Ch 1 -> Ch 11) + AT24C32 EEPROM Log",
}

VALID_JAMMER_TYPES: tuple[str, ...] = (
    "none",
    "constant",
    "periodic",
    "reactive",
    "sweeping",
)

JammerType = Literal["none", "constant", "periodic", "reactive", "sweeping"]

RF_FEATURES: list[str] = [
    "rssi_dbm",
    "delta_rssi_db",
    "rssi_rolling_std",
    "noise_floor_dbm",
    "snr_db",
    "packet_retry_rate",
    "pdr",
    "jitter_ms",
]

# Room-invariant RF features used by Track B Stage-1 detector so models do not
# overfit to a single room's absolute baseline RSSI.
ROOM_INVARIANT_RF_FEATURES: list[str] = [
    "delta_rssi_db",
    "rssi_rolling_std",
    "snr_db",
    "packet_retry_rate",
    "pdr",
    "jitter_ms",
]

PHYSICAL_CONTEXT_FEATURES: list[str] = [
    "imu_accel_mag_g",
    "imu_accel_var",
    "imu_gyro_rms_dps",
    "pir_state",
    "pir_active_duration_s",
]

MULTIMODAL_FEATURE_COLUMNS: list[str] = RF_FEATURES + PHYSICAL_CONTEXT_FEATURES

METADATA_COLUMNS: list[str] = [
    "timestamp_s",
    "scenario_id",
    "jammer_type",
    "jsr_db",
    "label",
]

UNIFIED_SCHEMA_COLUMNS: list[str] = (
    RF_FEATURES + PHYSICAL_CONTEXT_FEATURES + METADATA_COLUMNS
)

# Physical plausibility bounds shared by NeMo Data Designer validators and tests.
IMU_STATIC_ACCEL_VAR_MAX: float = 0.015  # g^2 (stationary MEMS noise is typically < 0.004)
IMU_MOVING_ACCEL_VAR_MIN: float = 0.02   # g^2 threshold for motion detection
IMU_MOVING_GYRO_RMS_MIN: float = 8.0     # deg/s threshold for rotational motion
PIR_HOLD_MAX_S: float = 4.5              # s anti-evasion timeout for sustained anomalies
PIR_QUIET_CONFIRM_S: float = 1.5         # s both IMU and PIR must be quiet before confirming


class TelemetryRecord(BaseModel):
    """Strict Pydantic model representing one 100 ms synchronized sliding-window record."""

    model_config = ConfigDict(extra="forbid")

    # RF features
    rssi_dbm: float = Field(..., ge=-115.0, le=0.0)
    delta_rssi_db: float = Field(..., ge=-80.0, le=80.0)
    rssi_rolling_std: float = Field(..., ge=0.0, le=40.0)
    noise_floor_dbm: float = Field(..., ge=-115.0, le=-20.0)
    snr_db: float = Field(..., ge=-30.0, le=80.0)
    packet_retry_rate: float = Field(..., ge=0.0, le=1.0)
    pdr: float = Field(..., ge=0.0, le=1.0)
    jitter_ms: float = Field(..., ge=0.0, le=1000.0)

    # Physical context features
    imu_accel_mag_g: float = Field(..., ge=0.0, le=16.0)
    imu_accel_var: float = Field(..., ge=0.0, le=25.0)
    imu_gyro_rms_dps: float = Field(..., ge=0.0, le=2000.0)
    pir_state: int = Field(..., ge=0, le=1)
    pir_active_duration_s: float = Field(..., ge=0.0, le=3600.0)

    # Metadata & label
    timestamp_s: float = Field(..., ge=0.0)
    scenario_id: str = Field(..., min_length=1)
    jammer_type: JammerType
    jsr_db: float
    label: int = Field(..., ge=0, le=3)


def validate_dataframe_schema(df: pd.DataFrame) -> tuple[bool, list[str]]:
    """Validate that a DataFrame conforms to the unified multimodal schema and bounds."""
    errors: list[str] = []

    missing = [col for col in UNIFIED_SCHEMA_COLUMNS if col not in df.columns]
    if missing:
        errors.append(f"Missing required columns: {missing}")
        return False, errors

    if df.empty:
        errors.append("DataFrame is empty.")
        return False, errors

    numeric_cols = RF_FEATURES + PHYSICAL_CONTEXT_FEATURES + ["timestamp_s", "jsr_db", "label"]
    for col in numeric_cols:
        arr = df[col].to_numpy(dtype=np.float64, copy=False)
        if not np.all(np.isfinite(arr)):
            errors.append(f"Column '{col}' contains NaN or Inf values.")

    if not set(df["label"].unique()).issubset({0, 1, 2, 3}):
        errors.append(f"Invalid label values: {sorted(df['label'].unique().tolist())}")

    if not set(df["jammer_type"].astype(str).unique()).issubset(set(VALID_JAMMER_TYPES)):
        errors.append(
            f"Invalid jammer_type values: {sorted(df['jammer_type'].astype(str).unique().tolist())}"
        )

    if not set(df["pir_state"].unique()).issubset({0, 1}):
        errors.append(f"Invalid pir_state values: {sorted(df['pir_state'].unique().tolist())}")

    if (df["packet_retry_rate"] < 0.0).any() or (df["packet_retry_rate"] > 1.0).any():
        errors.append("packet_retry_rate must lie in [0, 1].")

    if (df["pdr"] < 0.0).any() or (df["pdr"] > 1.0).any():
        errors.append("pdr must lie in [0, 1].")

    return len(errors) == 0, errors


def validate_physical_consistency(
    df: pd.DataFrame,
    allow_compound: bool = False,
) -> pd.DataFrame:
    """Row-wise physics consistency check compatible with NeMo Data Designer validators.

    Returns a DataFrame containing `is_valid` (bool) and `violation_reason` (str).
    When `allow_compound=False` (default), enforces strict pure-scenario rules:
      - Normal_Static (0) with excessive IMU motion variance or active jamming.
      - Confirmed_Jamming (3) with active short-duration PIR pulse (< 4.0 s) or jammer_type == 'none'.
      - Human_Shadowing (2) with zero PIR trigger history or active jamming.
      - Device_Mobility (1) with near-zero IMU dynamics or active jamming.
    When `allow_compound=True`, permits realistic multi-state/compound attacks (PIR
    evasion, simultaneous mobility + jamming, benign PIR / desk-bump hard negatives).
    """
    reasons: list[str] = []
    valid_flags: list[bool] = []

    for row in df.itertuples(index=False):
        issues: list[str] = []
        label = int(row.label)
        accel_var = float(row.imu_accel_var)
        gyro_rms = float(row.imu_gyro_rms_dps)
        pir_state = int(row.pir_state)
        pir_dur = float(row.pir_active_duration_s)
        jammer_type = str(row.jammer_type)
        pdr = float(row.pdr)
        retry = float(row.packet_retry_rate)

        if not (0.0 <= pdr <= 1.0 and 0.0 <= retry <= 1.0):
            issues.append("pdr_or_retry_out_of_bounds")
        if pir_state not in (0, 1):
            issues.append("invalid_pir_state")
        if label == LABEL_NORMAL_STATIC:
            if accel_var > IMU_STATIC_ACCEL_VAR_MAX:
                issues.append("static_high_imu_var")
            if jammer_type != "none":
                issues.append("static_with_jammer")
        elif label == LABEL_DEVICE_MOBILITY:
            if accel_var < 0.005 and gyro_rms < 2.0:
                issues.append("mobility_no_imu_motion")
            if jammer_type != "none":
                issues.append("mobility_with_jammer")
        elif label == LABEL_HUMAN_SHADOWING:
            if not allow_compound and pir_state == 0 and pir_dur <= 0.0:
                issues.append("shadowing_without_pir")
            if jammer_type != "none":
                issues.append("shadowing_with_jammer")
        elif label == LABEL_CONFIRMED_JAMMING:
            if jammer_type == "none":
                issues.append("jamming_with_none_type")
            if not allow_compound:
                if pir_state == 1 and pir_dur < 4.0:
                    issues.append("jamming_during_short_pir_pulse")
                if accel_var > IMU_MOVING_ACCEL_VAR_MIN:
                    issues.append("jamming_with_high_imu_var")
        else:
            issues.append("unknown_label")

        valid_flags.append(len(issues) == 0)
        reasons.append(";".join(issues))

    return pd.DataFrame(
        {"is_valid": valid_flags, "violation_reason": reasons},
        index=df.index,
    )
