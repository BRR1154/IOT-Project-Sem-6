"""Unit tests for Split-Conformal Prediction Gate and empirical coverage on Track A test data."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd

from common.conformal import (
    ConformalDecisionGate,
    STATE_CONFIRMED_JAMMING,
    STATE_NORMAL,
    STATE_SUSPICIOUS_PROBE,
)
from common.features import MULTIMODAL_TEMPORAL_FEATURES

REPO_ROOT = Path(__file__).resolve().parent.parent
TRACK_A_DIR = REPO_ROOT / "track_a_synthetic" / "artifacts"


def test_conformal_3way_operational_states():
    gate = ConformalDecisionGate(q_hat=0.70, alpha=0.05)  # prob_threshold = 0.30

    # Benign unambiguous
    d_norm = gate.decide(np.array([0.85, 0.08, 0.05, 0.02]))
    assert d_norm.state == STATE_NORMAL
    assert d_norm.action == "IDLE"

    # Borderline (both benign and jamming in prediction set) -> SUSPICIOUS_PROBE
    d_susp = gate.decide(np.array([0.48, 0.02, 0.02, 0.48]))
    assert d_susp.state == STATE_SUSPICIOUS_PROBE
    assert 0 in d_susp.pred_set and 3 in d_susp.pred_set
    assert d_susp.action == "PROBE_SCAN_HOLD_1S"

    # Unambiguous jamming
    d_jam = gate.decide(np.array([0.03, 0.02, 0.02, 0.93]))
    assert d_jam.state == STATE_CONFIRMED_JAMMING
    assert d_jam.pred_set == [3]
    assert d_jam.action == "ALERT_CONTEXT_GATE"


def test_conformal_empirical_coverage_on_held_out_test_split():
    cal_path = TRACK_A_DIR / "conformal_calibration.json"
    test_path = TRACK_A_DIR / "dataset_test_temporal.parquet"
    assert cal_path.exists(), "Run track_a_synthetic.train_track_a first."
    assert test_path.exists(), "Run track_a_synthetic.train_track_a first."

    gate = ConformalDecisionGate.load(cal_path)
    df = pd.read_parquet(test_path)
    X_te = df[MULTIMODAL_TEMPORAL_FEATURES].to_numpy(dtype=np.float32)
    y_te = df["label"].to_numpy(dtype=np.int64)

    import json
    meta = json.loads((TRACK_A_DIR / "track_a_model_results.json").read_text(encoding="utf-8"))
    model_name = meta.get("conformal_model", meta["best_model"])

    if model_name == "pytorch_mlp_onnx":
        scaler = joblib.load(TRACK_A_DIR / "track_a_scaler.joblib")
        sess = ort.InferenceSession(str(TRACK_A_DIR / "track_a_mlp.onnx"), providers=["CPUExecutionProvider"])
        logits = sess.run(None, {"features": scaler.transform(X_te).astype(np.float32)})[0]
        shift = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(shift) / np.exp(shift).sum(axis=1, keepdims=True)
    elif model_name == "lightgbm":
        probs = np.asarray(joblib.load(TRACK_A_DIR / "track_a_lgbm.joblib").predict_proba(X_te), dtype=np.float64)
    else:
        probs = np.asarray(joblib.load(TRACK_A_DIR / "track_a_rf.joblib").predict_proba(X_te), dtype=np.float64)

    cov = gate.evaluate_coverage(probs, y_te)
    print(f"Conformal coverage={cov['empirical_coverage']:.4f} | q_hat={cov['q_hat']:.4f} | suspicious_pct={cov['suspicious_probe_pct']:.2f}%")
    assert cov["empirical_coverage"] >= 0.94
