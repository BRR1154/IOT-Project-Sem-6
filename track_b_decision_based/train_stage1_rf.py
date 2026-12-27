"""Track B Stage-1 RF-only anomaly detector with domain-aligned room-invariant 3 s features.

All Stage-1 models consume ONLY `STAGE1_RF_TEMPORAL_FEATURES` (NO raw `rssi_dbm`!):
    `rssi_drop_db`, `noise_rise_db`, `snr_drop_db`, `rssi_rolling_std`,
    `packet_retry_rate`, `pdr`, `jitter_ms`, plus strictly causal 3.0 s summaries.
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
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from common.features import (
    STAGE1_RF_TEMPORAL_FEATURES,
    add_room_invariant_temporal_features,
)
from common.metrics import benchmark_single_window_latency_ms, compute_binary_metrics

logger = logging.getLogger(__name__)
DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"


class Stage1RFMLP(nn.Module):
    """Lightweight binary RF anomaly MLP (logits output) for Raspberry Pi 3."""

    def __init__(self, in_features: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 48),
            nn.ReLU(),
            nn.Linear(48, 24),
            nn.ReLU(),
            nn.Linear(24, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class Stage1RFAutoencoder(nn.Module):
    """One-class benign RF autoencoder (reconstruction error -> anomaly score)."""

    def __init__(self, in_features: int, bottleneck: int = 6) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_features, 24),
            nn.ReLU(),
            nn.Linear(24, bottleneck),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck, 24),
            nn.ReLU(),
            nn.Linear(24, in_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def _train_rf_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    scaler: StandardScaler,
    seed: int = 42,
) -> Stage1RFMLP:
    torch.manual_seed(seed)
    X_tr_s = torch.from_numpy(scaler.transform(X_tr).astype(np.float32))
    y_tr_t = torch.from_numpy(y_tr.astype(np.float32))
    X_va_s = torch.from_numpy(scaler.transform(X_va).astype(np.float32))
    y_va_t = torch.from_numpy(y_va.astype(np.float32))

    loader = DataLoader(TensorDataset(X_tr_s, y_tr_t), batch_size=128, shuffle=True)
    model = Stage1RFMLP(in_features=X_tr.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()

    best_loss = float("inf")
    best_state = None
    for _ in range(30):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(loss_fn(model(X_va_s), y_va_t).item())
            if vl < best_loss:
                best_loss = vl
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
    if best_state:
        model.load_state_dict(best_state)
    model.eval()
    return model


def _train_rf_autoencoder(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    scaler: StandardScaler,
    seed: int = 42,
) -> tuple[Stage1RFAutoencoder, float]:
    torch.manual_seed(seed)
    X_benign = X_tr[y_tr == 0]
    X_tr_s = torch.from_numpy(scaler.transform(X_benign).astype(np.float32))
    loader = DataLoader(TensorDataset(X_tr_s), batch_size=128, shuffle=True)

    ae = Stage1RFAutoencoder(in_features=X_tr.shape[1], bottleneck=6)
    opt = torch.optim.Adam(ae.parameters(), lr=3e-3, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    for _ in range(35):
        ae.train()
        for (xb,) in loader:
            opt.zero_grad()
            loss = loss_fn(ae(xb), xb)
            loss.backward()
            opt.step()

    ae.eval()
    with torch.no_grad():
        val_benign = torch.from_numpy(scaler.transform(X_va[y_va == 0]).astype(np.float32))
        rec_err = ((ae(val_benign) - val_benign) ** 2).mean(dim=1).numpy()
        err_thresh = float(max(np.percentile(rec_err, 95), 1e-4))
    return ae, err_thresh


def train_stage1_models(
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    seed: int = 42,
) -> dict[str, Any]:
    """Train and calibrate Stage-1 RF-only anomaly detectors on room-invariant 3 s features."""
    artifacts_dir = Path(artifacts_dir)
    raw_tr = pd.read_parquet(artifacts_dir / "public_rf_train.parquet")
    raw_va = pd.read_parquet(artifacts_dir / "public_rf_val.parquet")
    raw_te = pd.read_parquet(artifacts_dir / "public_rf_test.parquet")

    train_df = add_room_invariant_temporal_features(raw_tr, group_col="scenario_id", is_rf_only=True)
    val_df = add_room_invariant_temporal_features(raw_va, group_col="scenario_id", is_rf_only=True)
    test_df = add_room_invariant_temporal_features(raw_te, group_col="scenario_id", is_rf_only=True)

    feats = STAGE1_RF_TEMPORAL_FEATURES
    assert "rssi_dbm" not in feats
    X_tr = train_df[feats].to_numpy(dtype=np.float32)
    y_tr = train_df["rf_anomaly"].to_numpy(dtype=np.int64)
    X_va = val_df[feats].to_numpy(dtype=np.float32)
    y_va = val_df["rf_anomaly"].to_numpy(dtype=np.int64)
    X_te = test_df[feats].to_numpy(dtype=np.float32)
    y_te = test_df["rf_anomaly"].to_numpy(dtype=np.int64)

    scaler = StandardScaler().fit(X_tr)
    joblib.dump(scaler, artifacts_dir / "stage1_scaler.joblib")
    sample = X_te[:1]

    results: dict[str, Any] = {
        "features": feats,
        "uses_raw_rssi": False,
        "causal_window_s": 3.0,
        "models": {},
    }

    def _record_metrics(name: str, probs: np.ndarray, latency_fn) -> None:
        preds = (probs >= 0.5).astype(np.int64)
        m = compute_binary_metrics(y_te, preds)
        m["roc_auc"] = float(roc_auc_score(y_te, probs)) if len(np.unique(y_te)) == 2 else 0.0
        m["brier_score"] = float(brier_score_loss(y_te, np.clip(probs, 0.0, 1.0)))
        m["latency"] = benchmark_single_window_latency_ms(latency_fn, sample)
        results["models"][name] = m

    # 1. Calibrated Random Forest
    rf_base = RandomForestClassifier(
        n_estimators=70, max_depth=10, min_samples_leaf=3, random_state=seed, n_jobs=1
    )
    rf_base.fit(X_tr, y_tr)
    rf_cal = CalibratedClassifierCV(FrozenEstimator(rf_base), method="sigmoid")
    rf_cal.fit(X_va, y_va)
    joblib.dump(rf_cal, artifacts_dir / "stage1_rf.joblib")
    _record_metrics("random_forest", rf_cal.predict_proba(X_te)[:, 1], rf_cal.predict_proba)

    # 2. Calibrated LightGBM
    lgbm_base = lgb.LGBMClassifier(
        n_estimators=80,
        max_depth=5,
        num_leaves=15,
        learning_rate=0.07,
        random_state=seed,
        n_jobs=1,
        verbosity=-1,
    )
    lgbm_base.fit(X_tr, y_tr)
    lgbm_cal = CalibratedClassifierCV(FrozenEstimator(lgbm_base), method="sigmoid")
    lgbm_cal.fit(X_va, y_va)
    joblib.dump(lgbm_cal, artifacts_dir / "stage1_lgbm.joblib")
    _record_metrics("lightgbm", lgbm_cal.predict_proba(X_te)[:, 1], lgbm_cal.predict_proba)

    # 3. PyTorch 1D-MLP (ONNX export)
    mlp = _train_rf_mlp(X_tr, y_tr, X_va, y_va, scaler, seed=seed)
    torch.save({"state_dict": mlp.state_dict(), "features": feats}, artifacts_dir / "stage1_mlp.pt")
    onnx_path = artifacts_dir / "stage1_mlp.onnx"
    torch.onnx.export(
        mlp,
        torch.zeros(1, len(feats), dtype=torch.float32),
        str(onnx_path),
        input_names=["rf_features"],
        output_names=["logits"],
        dynamic_axes={"rf_features": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    te_logits = sess.run(None, {"rf_features": scaler.transform(X_te).astype(np.float32)})[0]
    mlp_probs = 1.0 / (1.0 + np.exp(-np.clip(te_logits, -30.0, 30.0)))

    def _mlp_single(x: np.ndarray) -> np.ndarray:
        lg = sess.run(None, {"rf_features": scaler.transform(x).astype(np.float32)})[0]
        return 1.0 / (1.0 + np.exp(-np.clip(lg, -30.0, 30.0)))

    _record_metrics("pytorch_mlp_onnx", mlp_probs, _mlp_single)

    # 4. PyTorch Benign-Only Autoencoder
    ae, err_thresh = _train_rf_autoencoder(X_tr, y_tr, X_va, y_va, scaler, seed=seed)
    torch.save(
        {"state_dict": ae.state_dict(), "err_thresh": err_thresh, "features": feats},
        artifacts_dir / "stage1_autoencoder.pt",
    )
    with torch.no_grad():
        x_te_t = torch.from_numpy(scaler.transform(X_te).astype(np.float32))
        rec_err = ((ae(x_te_t) - x_te_t) ** 2).mean(dim=1).numpy()
        ae_probs = 1.0 / (1.0 + np.exp(-2.5 * ((rec_err / err_thresh) - 1.0)))

    def _ae_single(x: np.ndarray) -> float:
        with torch.no_grad():
            xt = torch.from_numpy(scaler.transform(x).astype(np.float32))
            e = float(((ae(xt) - xt) ** 2).mean().item())
        return float(1.0 / (1.0 + np.exp(-2.5 * ((e / err_thresh) - 1.0))))

    _record_metrics("pytorch_autoencoder", ae_probs, _ae_single)

    # Prefer fast, well-calibrated edge model (< 3 ms desktop latency)
    best_name = max(
        ("random_forest", "lightgbm", "pytorch_mlp_onnx"),
        key=lambda k: results["models"][k]["macro_f1"]
        - 0.1 * results["models"][k]["brier_score"]
        - (0.015 if results["models"][k]["latency"]["mean_ms"] > 5.0 else 0.0),
    )
    results["best_model"] = best_name
    (artifacts_dir / "stage1_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    logger.info(
        "Stage-1 best RF model: %s (AUC=%.4f, F1=%.4f, Latency=%.2f ms)",
        best_name,
        results["models"][best_name]["roc_auc"],
        results["models"][best_name]["macro_f1"],
        results["models"][best_name]["latency"]["mean_ms"],
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train upgraded Track B Stage-1 RF detectors.")
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    res = train_stage1_models(artifacts_dir=args.artifacts_dir, seed=args.seed)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
