"""Anti-shortcut & physical-realism audit tests on Track A held-out test split.

Enforces 4 guarantees against synthetic cartoon separability:
  1. No trivial 3-line rule shortcut (`pir==1 -> 2; gyro>3.5 -> 1; burst>0.1 -> 3; else 0`)
     may achieve >= 0.85 accuracy.
  2. Mean `rssi_drop_db` during `Human_Shadowing` (2) and `Device_Mobility` (1) MUST be
     strictly positive (> +1.0 dB), confirming quiet 3 s lead-in baseline estimation.
  3. Non-zero class co-occurrence: `pir_state == 1` must appear in `Normal_Static` AND
     `Confirmed_Jamming` (not exclusively in `Human_Shadowing`); high `imu_accel_var`
     (>= 0.02 g^2) must appear in both `Device_Mobility` AND compound `Confirmed_Jamming`.
  4. Trained Track A Multimodal (`pytorch_mlp_onnx` and `lightgbm`) must beat the
     trivial 3-line rule by >= +0.10 accuracy with Mob+Shad FPR < 0.02.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd

from common.features import MULTIMODAL_TEMPORAL_FEATURES
from common.metrics import compute_multiclass_metrics
from common.schema import (
    IMU_MOVING_ACCEL_VAR_MIN,
    LABEL_CONFIRMED_JAMMING,
    LABEL_DEVICE_MOBILITY,
    LABEL_HUMAN_SHADOWING,
    LABEL_NORMAL_STATIC,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = REPO_ROOT / "track_a_synthetic" / "artifacts"
TEST_TEMPORAL_PATH = ARTIFACTS_DIR / "dataset_test_temporal.parquet"


def _trivial_3line_rule_predict(df: pd.DataFrame) -> np.ndarray:
    preds = np.full(len(df), LABEL_NORMAL_STATIC, dtype=np.int64)
    pir = df["pir_state"].to_numpy(dtype=np.int64)
    gyro = df["imu_gyro_rms_dps"].to_numpy(dtype=np.float64)
    burst = df["rf_burst_duty_3s"].to_numpy(dtype=np.float64)
    for i in range(len(df)):
        if pir[i] == 1:
            preds[i] = LABEL_HUMAN_SHADOWING
        elif gyro[i] > 3.5:
            preds[i] = LABEL_DEVICE_MOBILITY
        elif burst[i] > 0.1:
            preds[i] = LABEL_CONFIRMED_JAMMING
        else:
            preds[i] = LABEL_NORMAL_STATIC
    return preds


def test_no_trivial_3line_shortcut_on_track_a_test():
    df = pd.read_parquet(TEST_TEMPORAL_PATH)
    y_true = df["label"].to_numpy(dtype=np.int64)
    rule_pred = _trivial_3line_rule_predict(df)
    rule_acc = float((rule_pred == y_true).mean())
    print(f"Trivial 3-line rule accuracy = {rule_acc:.4f}")
    assert rule_acc < 0.85, f"Dataset has trivial shortcut: 3-line rule scored {rule_acc:.4f} >= 0.85"


def test_positive_fade_sign_after_quiet_lead_in():
    df = pd.read_parquet(TEST_TEMPORAL_PATH)
    shad_drop = float(df.loc[df["label"] == LABEL_HUMAN_SHADOWING, "rssi_drop_db"].mean())
    mob_drop = float(df.loc[df["label"] == LABEL_DEVICE_MOBILITY, "rssi_drop_db"].mean())
    print(f"Mean rssi_drop_db | Human_Shadowing={shad_drop:+.2f} dB | Device_Mobility={mob_drop:+.2f} dB")
    assert shad_drop > 1.0, f"Expected Human_Shadowing mean rssi_drop_db > +1.0 dB, got {shad_drop:.2f}"
    assert mob_drop > 1.0, f"Expected Device_Mobility mean rssi_drop_db > +1.0 dB, got {mob_drop:.2f}"


def test_nonzero_physical_feature_cooccurrence_across_classes():
    df = pd.read_parquet(TEST_TEMPORAL_PATH)
    pir_normal = int(((df["label"] == LABEL_NORMAL_STATIC) & (df["pir_state"] == 1)).sum())
    pir_jam = int(((df["label"] == LABEL_CONFIRMED_JAMMING) & (df["pir_state"] == 1)).sum())
    mob_high_imu = int(((df["label"] == LABEL_DEVICE_MOBILITY) & (df["imu_accel_var"] >= IMU_MOVING_ACCEL_VAR_MIN)).sum())
    jam_high_imu = int(((df["label"] == LABEL_CONFIRMED_JAMMING) & (df["imu_accel_var"] >= IMU_MOVING_ACCEL_VAR_MIN)).sum())
    print(
        f"Co-occurrence | pir==1: normal={pir_normal}, jam={pir_jam} | "
        f"high imu_accel_var: mob={mob_high_imu}, jam={jam_high_imu}"
    )
    assert pir_normal > 0, "Expected benign PIR triggers in Normal_Static"
    assert pir_jam > 0, "Expected compound PIR evasion rows in Confirmed_Jamming"
    assert mob_high_imu > 0, "Expected high imu_accel_var in Device_Mobility"
    assert jam_high_imu > 0, "Expected compound mobility+jamming rows in Confirmed_Jamming"


def test_multimodal_ml_beats_trivial_shortcut_with_low_fpr():
    df = pd.read_parquet(TEST_TEMPORAL_PATH)
    y_true = df["label"].to_numpy(dtype=np.int64)
    X = df[MULTIMODAL_TEMPORAL_FEATURES].to_numpy(dtype=np.float32)

    rule_acc = float((_trivial_3line_rule_predict(df) == y_true).mean())

    # LightGBM
    lgbm = joblib.load(ARTIFACTS_DIR / "track_a_lgbm.joblib")
    lgbm_pred = np.asarray(lgbm.predict(X), dtype=np.int64)
    lgbm_m = compute_multiclass_metrics(y_true, lgbm_pred)

    # PyTorch MLP ONNX
    scaler = joblib.load(ARTIFACTS_DIR / "track_a_scaler.joblib")
    sess = ort.InferenceSession(str(ARTIFACTS_DIR / "track_a_mlp.onnx"), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    Xs = scaler.transform(X).astype(np.float32)
    mlp_pred = np.argmax(sess.run(None, {in_name: Xs})[0], axis=1).astype(np.int64)
    mlp_m = compute_multiclass_metrics(y_true, mlp_pred)

    print(
        f"Rule={rule_acc:.4f} | LGBM Acc={lgbm_m['accuracy']:.4f} FPR={lgbm_m['fpr_mobility_and_shadowing']:.4f} | "
        f"MLP Acc={mlp_m['accuracy']:.4f} FPR={mlp_m['fpr_mobility_and_shadowing']:.4f}"
    )
    assert lgbm_m["accuracy"] - rule_acc >= 0.10
    assert mlp_m["accuracy"] - rule_acc >= 0.10
    assert lgbm_m["fpr_mobility_and_shadowing"] < 0.02
    assert mlp_m["fpr_mobility_and_shadowing"] < 0.02
