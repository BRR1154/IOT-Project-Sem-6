"""Track A edge model training with room-invariant EWMA + 3 s causal temporal features.

Models trained & compared on the strict leak-free `scenario_id` split:
    1. Random Forest (compact depth/trees for edge deployment)
    2. LightGBM (compact multiclass model, also exported to C99 for ESP32 via m2cgen)
    3. Compact PyTorch MLP (exported to `.pt` and `.onnx` for Raspberry Pi 3)
    4. Secondary Jammer-Type Fingerprinting Classifier (`constant`, `periodic`, `reactive`, `sweeping`)

Raw `rssi_dbm` is strictly excluded from all model inputs.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from common.conformal import ConformalDecisionGate
from common.features import (
    JAMMER_3CLASS_ORDER,
    JAMMER_3CLASS_TO_ID,
    MULTIMODAL_TEMPORAL_FEATURES,
    STAGE1_RF_TEMPORAL_FEATURES,
    add_room_invariant_temporal_features,
    map_to_3class_jammer,
)
from common.metrics import benchmark_single_window_latency_ms, compute_multiclass_metrics
from common.schema import LABEL_CONFIRMED_JAMMING

logger = logging.getLogger(__name__)
DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
JAMMER_TYPE_ORDER: list[str] = ["constant", "periodic", "reactive", "sweeping"]
JAMMER_TYPE_TO_ID: dict[str, int] = {name: i for i, name in enumerate(JAMMER_TYPE_ORDER)}


class CompactMultimodalMLP(nn.Module):
    """Lightweight 4-class PyTorch MLP sized for < 15 ms CPU inference on Raspberry Pi 3."""

    def __init__(self, in_features: int, hidden1: int = 64, hidden2: int = 32, num_classes: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden1),
            nn.ReLU(),
            nn.Dropout(0.10),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_pytorch_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 32,
    batch_size: int = 128,
    lr: float = 2e-3,
    seed: int = 42,
) -> tuple[CompactMultimodalMLP, StandardScaler]:
    """Train the compact PyTorch MLP on CPU with best validation checkpoint."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train).astype(np.float32)
    X_va_s = scaler.transform(X_val).astype(np.float32)

    ds = TensorDataset(torch.from_numpy(X_tr_s), torch.from_numpy(y_train.astype(np.int64)))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    model = CompactMultimodalMLP(in_features=X_train.shape[1], num_classes=4)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    X_va_t = torch.from_numpy(X_va_s)
    y_va_t = torch.from_numpy(y_val.astype(np.int64))
    best_loss = float("inf")
    best_state = None

    for _epoch in range(epochs):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            va_loss = float(criterion(model(X_va_t), y_va_t).item())
            if va_loss < best_loss:
                best_loss = va_loss
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, scaler


def export_mlp_onnx(model: CompactMultimodalMLP, n_features: int, onnx_path: Path) -> None:
    """Export trained PyTorch MLP to ONNX for Raspberry Pi 3 onnxruntime."""
    dummy = torch.zeros(1, n_features, dtype=torch.float32)
    model.eval()
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["features"],
        output_names=["logits"],
        dynamic_axes={"features": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )


def compute_per_jammer_type_recall(
    test_df: pd.DataFrame,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute detection recall (predicted Confirmed_Jamming) broken down by jammer_type."""
    out: dict[str, float] = {}
    y_true = test_df["label"].to_numpy(dtype=np.int64)
    jtypes = test_df["jammer_type"].astype(str).to_numpy()
    for jtype in JAMMER_TYPE_ORDER:
        mask = (y_true == LABEL_CONFIRMED_JAMMING) & (jtypes == jtype)
        if mask.any():
            out[jtype] = float((y_pred[mask] == LABEL_CONFIRMED_JAMMING).mean())
    return out


def _add_jammer_shape_features(df: pd.DataFrame, window_ticks: int = 30) -> tuple[pd.DataFrame, list[str]]:
    """Compute strictly causal 3 s temporal-shape features for jammer fingerprinting."""
    shape_cols = [
        "noise_rise_min_3s",
        "noise_rise_std_3s",
        "noise_rise_iqr_3s",
        "noise_rise_cv_3s",
        "noise_rise_diff_abs_mean_3s",
        "noise_rise_diff_max_3s",
        "noise_rise_zero_frac_3s",
        "retry_std_3s",
        "snr_drop_diff_abs_mean_3s",
    ]
    frames: list[pd.DataFrame] = []
    for _sid, grp in df.groupby("scenario_id", sort=False):
        g = grp.sort_values("timestamp_s").copy()
        nr = pd.Series(g["noise_rise_db"].to_numpy(dtype=np.float64))
        rt = pd.Series(g["packet_retry_rate"].to_numpy(dtype=np.float64))
        sd = pd.Series(g["snr_drop_db"].to_numpy(dtype=np.float64))
        nr_abs_diff = nr.diff().abs().fillna(0.0)
        sd_abs_diff = sd.diff().abs().fillna(0.0)
        nr_mean = nr.rolling(window_ticks, min_periods=1).mean()
        nr_std = nr.rolling(window_ticks, min_periods=1).std(ddof=0).fillna(0.0)
        nr_q75 = nr.rolling(window_ticks, min_periods=1).quantile(0.75)
        nr_q25 = nr.rolling(window_ticks, min_periods=1).quantile(0.25)

        g["noise_rise_min_3s"] = nr.rolling(window_ticks, min_periods=1).min().to_numpy()
        g["noise_rise_std_3s"] = nr_std.to_numpy()
        g["noise_rise_iqr_3s"] = (nr_q75 - nr_q25).to_numpy()
        g["noise_rise_cv_3s"] = (nr_std / (nr_mean.abs() + 1.0)).to_numpy()
        g["noise_rise_diff_abs_mean_3s"] = nr_abs_diff.rolling(window_ticks, min_periods=1).mean().to_numpy()
        g["noise_rise_diff_max_3s"] = nr_abs_diff.rolling(window_ticks, min_periods=1).max().to_numpy()
        g["noise_rise_zero_frac_3s"] = (nr <= 2.0).astype(np.float64).rolling(window_ticks, min_periods=1).mean().to_numpy()
        g["retry_std_3s"] = rt.rolling(window_ticks, min_periods=1).std(ddof=0).fillna(0.0).to_numpy()
        g["snr_drop_diff_abs_mean_3s"] = sd_abs_diff.rolling(window_ticks, min_periods=1).mean().to_numpy()
        frames.append(g)
    return pd.concat(frames, ignore_index=False).sort_index(), shape_cols


def _train_jammer_type_classifier(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    artifacts_dir: Path,
    seed: int = 42,
) -> dict[str, Any]:
    """Train secondary 3-class LightGBM jammer-type fingerprinter on jamming windows.

    Merges `periodic` + `sweeping` into `intermittent_or_sweeping` on single-channel
    telemetry; `refine_sweeping_from_probe()` separates `sweeping` using multi-channel
    ESP32 probe sweeps across Ch 1 / 6 / 11.
    """
    tr_j = train_df[(train_df["label"] == LABEL_CONFIRMED_JAMMING) & (train_df["jammer_type"].isin(JAMMER_TYPE_ORDER))]
    va_j = val_df[(val_df["label"] == LABEL_CONFIRMED_JAMMING) & (val_df["jammer_type"].isin(JAMMER_TYPE_ORDER))]
    te_j = test_df[(test_df["label"] == LABEL_CONFIRMED_JAMMING) & (test_df["jammer_type"].isin(JAMMER_TYPE_ORDER))]

    tr_j, _ = _add_jammer_shape_features(tr_j)
    va_j, _ = _add_jammer_shape_features(va_j)
    te_j, _ = _add_jammer_shape_features(te_j)
    # Use JSR-invariant 3 s temporal shape features (no absolute level features like
    # noise_rise_db / noise_rise_min_3s / jitter_max_3s) so low-JSR reactive and
    # constant jammers generalize cleanly across unseen room baselines.
    feats = [
        "noise_rise_std_3s",
        "noise_rise_iqr_3s",
        "noise_rise_cv_3s",
        "noise_rise_diff_abs_mean_3s",
        "noise_rise_diff_max_3s",
        "noise_rise_zero_frac_3s",
        "rf_burst_duty_3s",
    ]

    X_tr = tr_j[feats].to_numpy(dtype=np.float32)
    y_tr = tr_j["jammer_type"].map(map_to_3class_jammer).map(JAMMER_3CLASS_TO_ID).to_numpy(dtype=np.int64)
    X_te = te_j[feats].to_numpy(dtype=np.float32)
    y_te = te_j["jammer_type"].map(map_to_3class_jammer).map(JAMMER_3CLASS_TO_ID).to_numpy(dtype=np.int64)

    clf = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=3,
        n_estimators=60,
        max_depth=3,
        num_leaves=7,
        learning_rate=0.08,
        random_state=seed,
        n_jobs=1,
        verbosity=-1,
    )
    clf.fit(X_tr, y_tr)
    y_pred = clf.predict(X_te)
    joblib.dump(clf, artifacts_dir / "track_a_jammer_type_lgbm.joblib")

    per_type_recall: dict[str, float] = {}
    for jname, jid in JAMMER_3CLASS_TO_ID.items():
        mask = y_te == jid
        per_type_recall[jname] = float((y_pred[mask] == jid).mean()) if mask.any() else 0.0

    return {
        "features": feats,
        "classes": JAMMER_3CLASS_ORDER,
        "test_rows": int(len(te_j)),
        "test_counts": {k: int((y_te == v).sum()) for k, v in JAMMER_3CLASS_TO_ID.items()},
        "accuracy": float(accuracy_score(y_te, y_pred)),
        "macro_f1": float(f1_score(y_te, y_pred, average="macro", zero_division=0)),
        "per_jammer_type_recall": per_type_recall,
        "confusion_matrix": confusion_matrix(y_te, y_pred, labels=[0, 1, 2]).tolist(),
        "latency": benchmark_single_window_latency_ms(clf.predict, X_te[:1]),
    }


def train_and_evaluate_track_a(
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    seed: int = 42,
) -> dict[str, Any]:
    """Train Random Forest, LightGBM, PyTorch MLP (ONNX), and jammer-type fingerprinter."""
    artifacts_dir = Path(artifacts_dir)
    raw_train = pd.read_parquet(artifacts_dir / "dataset_train.parquet")
    raw_val = pd.read_parquet(artifacts_dir / "dataset_val.parquet")
    raw_test = pd.read_parquet(artifacts_dir / "dataset_test.parquet")

    # Apply strictly causal, room-invariant 3 s temporal features independently per split
    # (and grouped by scenario_id inside the helper -> zero temporal/scenario leakage).
    train_df = add_room_invariant_temporal_features(raw_train, group_col="scenario_id", is_rf_only=False)
    val_df = add_room_invariant_temporal_features(raw_val, group_col="scenario_id", is_rf_only=False)
    test_df = add_room_invariant_temporal_features(raw_test, group_col="scenario_id", is_rf_only=False)

    # Save enriched feature tables for downstream ablation/parity harness
    train_df.to_parquet(artifacts_dir / "dataset_train_temporal.parquet", index=False)
    val_df.to_parquet(artifacts_dir / "dataset_val_temporal.parquet", index=False)
    test_df.to_parquet(artifacts_dir / "dataset_test_temporal.parquet", index=False)

    feat_cols = MULTIMODAL_TEMPORAL_FEATURES
    assert "rssi_dbm" not in feat_cols, "Raw rssi_dbm must NOT be in model features!"
    assert "noise_floor_dbm" not in feat_cols, "Raw noise_floor_dbm must NOT be in model features!"

    X_train = train_df[feat_cols].to_numpy(dtype=np.float32)
    y_train = train_df["label"].to_numpy(dtype=np.int64)
    X_val = val_df[feat_cols].to_numpy(dtype=np.float32)
    y_val = val_df["label"].to_numpy(dtype=np.int64)
    X_test = test_df[feat_cols].to_numpy(dtype=np.float32)
    y_test = test_df["label"].to_numpy(dtype=np.int64)

    sample = X_test[:1]
    results: dict[str, Any] = {
        "features": feat_cols,
        "uses_raw_rssi": False,
        "causal_window_s": 3.0,
        "models": {},
    }

    # 1. Random Forest (compact depth/trees)
    rf = RandomForestClassifier(
        n_estimators=60,
        max_depth=10,
        min_samples_leaf=2,
        random_state=seed,
        n_jobs=1,
    )
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_metrics = compute_multiclass_metrics(y_test, rf_pred)
    rf_metrics["per_jammer_type_recall"] = compute_per_jammer_type_recall(test_df, rf_pred)
    rf_metrics["latency"] = benchmark_single_window_latency_ms(rf.predict, sample)
    joblib.dump(rf, artifacts_dir / "track_a_rf.joblib")
    results["models"]["random_forest"] = rf_metrics

    # 2. LightGBM (compact so m2cgen C99 export fits easily on ESP32 Flash)
    lgbm = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=4,
        n_estimators=60,
        max_depth=5,
        num_leaves=15,
        learning_rate=0.09,
        min_child_samples=15,
        random_state=seed,
        n_jobs=1,
        verbosity=-1,
    )
    lgbm.fit(X_train, y_train)
    lgbm_pred = lgbm.predict(X_test)
    lgbm_metrics = compute_multiclass_metrics(y_test, lgbm_pred)
    lgbm_metrics["per_jammer_type_recall"] = compute_per_jammer_type_recall(test_df, lgbm_pred)
    lgbm_metrics["latency"] = benchmark_single_window_latency_ms(lgbm.predict, sample)
    joblib.dump(lgbm, artifacts_dir / "track_a_lgbm.joblib")
    results["models"]["lightgbm"] = lgbm_metrics

    # 3. Compact PyTorch MLP (export .pt and .onnx)
    mlp, scaler = train_pytorch_mlp(X_train, y_train, X_val, y_val, seed=seed)
    torch.save(
        {
            "state_dict": mlp.state_dict(),
            "in_features": len(feat_cols),
            "feature_columns": feat_cols,
        },
        artifacts_dir / "track_a_mlp.pt",
    )
    joblib.dump(scaler, artifacts_dir / "track_a_scaler.joblib")
    onnx_path = artifacts_dir / "track_a_mlp.onnx"
    export_mlp_onnx(mlp, len(feat_cols), onnx_path)

    X_test_s = scaler.transform(X_test).astype(np.float32)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_logits = sess.run(None, {"features": X_test_s})[0]
    mlp_pred = np.argmax(onnx_logits, axis=1)
    mlp_metrics = compute_multiclass_metrics(y_test, mlp_pred)
    mlp_metrics["per_jammer_type_recall"] = compute_per_jammer_type_recall(test_df, mlp_pred)

    def _ort_single(x: np.ndarray) -> np.ndarray:
        xs = scaler.transform(x).astype(np.float32)
        return sess.run(None, {"features": xs})[0]

    mlp_metrics["latency"] = benchmark_single_window_latency_ms(_ort_single, sample)
    results["models"]["pytorch_mlp_onnx"] = mlp_metrics

    # 4. Secondary Jammer-Type Fingerprinting Classifier
    results["jammer_type_classifier"] = _train_jammer_type_classifier(
        train_df, val_df, test_df, artifacts_dir=artifacts_dir, seed=seed
    )

    # 5. Split-Conformal Prediction Uncertainty Calibration (alpha=0.05) on validation split
    best_name = max(
        results["models"].keys(),
        key=lambda k: (
            round(results["models"][k]["macro_f1"], 4),
            round(results["models"][k]["jamming_recall"], 4),
            -results["models"][k]["latency"]["mean_ms"],
        ),
    )
    if best_name == "pytorch_mlp_onnx":
        va_logits = sess.run(None, {"features": scaler.transform(X_val).astype(np.float32)})[0]
        va_shift = va_logits - va_logits.max(axis=1, keepdims=True)
        val_probs = np.exp(va_shift) / np.exp(va_shift).sum(axis=1, keepdims=True)
        te_shift = onnx_logits - onnx_logits.max(axis=1, keepdims=True)
        test_probs = np.exp(te_shift) / np.exp(te_shift).sum(axis=1, keepdims=True)
    elif best_name == "lightgbm":
        val_probs = np.asarray(lgbm.predict_proba(X_val), dtype=np.float64)
        test_probs = np.asarray(lgbm.predict_proba(X_test), dtype=np.float64)
    else:
        val_probs = np.asarray(rf.predict_proba(X_val), dtype=np.float64)
        test_probs = np.asarray(rf.predict_proba(X_test), dtype=np.float64)

    conformal = ConformalDecisionGate.fit(val_probs, y_val, alpha=0.05)
    conformal.save(artifacts_dir / "conformal_calibration.json")
    results["conformal"] = conformal.evaluate_coverage(test_probs, y_test)
    results["conformal_model"] = best_name
    results["best_model"] = best_name
    (artifacts_dir / "track_a_model_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    logger.info(
        "Track A best model: %s (Macro-F1=%.4f, JamRecall=%.4f, Mob+Shad FPR=%.4f, ConfCov=%.4f)",
        best_name,
        results["models"][best_name]["macro_f1"],
        results["models"][best_name]["jamming_recall"],
        results["models"][best_name]["fpr_mobility_and_shadowing"],
        results["conformal"]["empirical_coverage"],
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train upgraded Track A multimodal models.")
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    res = train_and_evaluate_track_a(artifacts_dir=args.artifacts_dir, seed=args.seed)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
