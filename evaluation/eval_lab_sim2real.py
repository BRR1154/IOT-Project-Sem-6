"""Sim-to-Real evaluation harness comparing trained Track A models on captured `data/lab/*.csv`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from common.conformal import ConformalDecisionGate
from common.features import MULTIMODAL_TEMPORAL_FEATURES, add_room_invariant_temporal_features
from common.metrics import compute_multiclass_metrics

REPO_ROOT = Path(__file__).resolve().parent.parent


def evaluate_lab_dir(
    lab_dir: Path = REPO_ROOT / "data" / "lab",
    track_a_dir: Path = REPO_ROOT / "track_a_synthetic" / "artifacts",
) -> dict:
    lab_files = sorted(Path(lab_dir).glob("*.csv"))
    if not lab_files:
        raise FileNotFoundError(
            f"No lab CSV files found in {lab_dir}. Run `python -m edge.capture_lab_data` first."
        )
    raw = pd.concat([pd.read_csv(p) for p in lab_files], ignore_index=True)
    feat_df = add_room_invariant_temporal_features(raw, group_col="scenario_id")
    X = feat_df[MULTIMODAL_TEMPORAL_FEATURES].to_numpy(dtype=np.float32)
    y = feat_df["label"].to_numpy(dtype=np.int64)

    model = joblib.load(track_a_dir / "track_a_lgbm.joblib")
    y_pred = np.asarray(model.predict(X), dtype=np.int64)
    probs = np.asarray(model.predict_proba(X), dtype=np.float64)
    metrics = compute_multiclass_metrics(y, y_pred)

    conf_path = track_a_dir / "conformal_calibration.json"
    if conf_path.exists():
        gate = ConformalDecisionGate.load(conf_path)
        metrics["conformal"] = gate.evaluate_coverage(probs, y)
    metrics["files_evaluated"] = [p.name for p in lab_files]
    metrics["rows_evaluated"] = int(len(feat_df))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Sim-to-Real accuracy on captured lab CSVs.")
    parser.add_argument("--lab-dir", type=Path, default=REPO_ROOT / "data" / "lab")
    parser.add_argument("--track-a-dir", type=Path, default=REPO_ROOT / "track_a_synthetic" / "artifacts")
    args = parser.parse_args()
    print(json.dumps(evaluate_lab_dir(args.lab_dir, args.track_a_dir), indent=2))


if __name__ == "__main__":
    main()
