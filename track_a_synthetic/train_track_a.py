"""Track A edge model training & comparison: Random Forest, LightGBM, and compact PyTorch MLP.

Exports Raspberry Pi 3 ready artifacts:
    - `track_a_rf.joblib`
    - `track_a_lgbm.joblib`
    - `track_a_mlp.pt` + `track_a_mlp.onnx` + `track_a_scaler.joblib`
    - `track_a_model_results.json`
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
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from common.metrics import benchmark_single_window_latency_ms, compute_multiclass_metrics
from common.schema import MULTIMODAL_FEATURE_COLUMNS

logger = logging.getLogger(__name__)
DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"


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
    epochs: int = 28,
    batch_size: int = 128,
    lr: float = 2e-3,
    seed: int = 42,
) -> tuple[CompactMultimodalMLP, StandardScaler]:
    """Train the compact PyTorch MLP on CPU with early-best checkpoint selection."""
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
            logits = model(xb)
            loss = criterion(logits, yb)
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
    """Export trained PyTorch MLP to ONNX (opset 18/legacy-safe) for Pi 3 onnxruntime."""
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


def train_and_evaluate_track_a(
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    seed: int = 42,
) -> dict[str, Any]:
    """Train Random Forest, LightGBM, and PyTorch MLP on Track A splits."""
    artifacts_dir = Path(artifacts_dir)
    train_df = pd.read_parquet(artifacts_dir / "dataset_train.parquet")
    val_df = pd.read_parquet(artifacts_dir / "dataset_val.parquet")
    test_df = pd.read_parquet(artifacts_dir / "dataset_test.parquet")

    feat_cols = MULTIMODAL_FEATURE_COLUMNS
    X_train = train_df[feat_cols].to_numpy(dtype=np.float32)
    y_train = train_df["label"].to_numpy(dtype=np.int64)
    X_val = val_df[feat_cols].to_numpy(dtype=np.float32)
    y_val = val_df["label"].to_numpy(dtype=np.int64)
    X_test = test_df[feat_cols].to_numpy(dtype=np.float32)
    y_test = test_df["label"].to_numpy(dtype=np.int64)

    sample = X_test[:1]
    results: dict[str, Any] = {"features": feat_cols, "models": {}}

    # 1. Random Forest (compact depth/trees for < 15 ms Pi 3 budget)
    rf = RandomForestClassifier(
        n_estimators=80,
        max_depth=12,
        min_samples_leaf=3,
        random_state=seed,
        n_jobs=1,
    )
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_metrics = compute_multiclass_metrics(y_test, rf_pred)
    rf_metrics["latency"] = benchmark_single_window_latency_ms(rf.predict, sample)
    joblib.dump(rf, artifacts_dir / "track_a_rf.joblib")
    results["models"]["random_forest"] = rf_metrics

    # 2. LightGBM
    lgbm = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=4,
        n_estimators=100,
        max_depth=6,
        num_leaves=23,
        learning_rate=0.08,
        random_state=seed,
        n_jobs=1,
        verbosity=-1,
    )
    lgbm.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(stopping_rounds=15, verbose=False)],
    )
    lgbm_pred = lgbm.predict(X_test)
    lgbm_metrics = compute_multiclass_metrics(y_test, lgbm_pred)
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

    def _ort_single(x: np.ndarray) -> np.ndarray:
        xs = scaler.transform(x).astype(np.float32)
        return sess.run(None, {"features": xs})[0]

    mlp_metrics["latency"] = benchmark_single_window_latency_ms(_ort_single, sample)
    results["models"]["pytorch_mlp_onnx"] = mlp_metrics

    best_name = max(
        results["models"].keys(),
        key=lambda k: results["models"][k]["macro_f1"],
    )
    results["best_model"] = best_name
    (artifacts_dir / "track_a_model_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    logger.info("Track A best model: %s (Macro-F1=%.4f)", best_name, results["models"][best_name]["macro_f1"])
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Track A multimodal models.")
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    res = train_and_evaluate_track_a(artifacts_dir=args.artifacts_dir, seed=args.seed)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
