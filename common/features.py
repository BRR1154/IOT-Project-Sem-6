"""Sliding-window feature extraction (10 Hz, 1-second = 10-sample windows)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from common.schema import SAMPLE_PERIOD_S, WINDOW_SAMPLES


def compute_rolling_rf_features(
    rssi_dbm: np.ndarray,
    noise_floor_dbm: np.ndarray,
    baseline_rssi_dbm: float,
    window: int = WINDOW_SAMPLES,
) -> dict[str, np.ndarray]:
    """Compute relative, room-invariant RF metrics from raw 10 Hz RSSI and noise traces."""
    rssi = np.asarray(rssi_dbm, dtype=np.float64)
    noise = np.asarray(noise_floor_dbm, dtype=np.float64)

    delta_rssi_db = rssi - float(baseline_rssi_dbm)
    rssi_series = pd.Series(rssi)
    rssi_rolling_std = (
        rssi_series.rolling(window=window, min_periods=1)
        .std(ddof=0)
        .fillna(0.0)
        .to_numpy(dtype=np.float64)
    )
    snr_db = rssi - noise

    return {
        "rssi_dbm": rssi,
        "delta_rssi_db": delta_rssi_db,
        "rssi_rolling_std": rssi_rolling_std,
        "noise_floor_dbm": noise,
        "snr_db": snr_db,
    }


def compute_pir_active_duration(
    pir_state: np.ndarray,
    dt_s: float = SAMPLE_PERIOD_S,
) -> np.ndarray:
    """Compute cumulative active seconds for each contiguous HC-SR501 PIR high pulse."""
    pir = np.asarray(pir_state, dtype=np.int32)
    duration = np.zeros(len(pir), dtype=np.float64)
    running = 0.0
    for idx, state in enumerate(pir):
        if state == 1:
            running += dt_s
            duration[idx] = round(running, 4)
        else:
            running = 0.0
            duration[idx] = 0.0
    return duration


def group_train_val_test_split(
    df: pd.DataFrame,
    group_col: str = "scenario_id",
    label_col: str = "label",
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified group-based 70/15/15 split with zero `scenario_id` leakage across splits."""
    rng = np.random.default_rng(seed)
    group_labels = df.groupby(group_col)[label_col].first()

    train_groups: list[str] = []
    val_groups: list[str] = []
    test_groups: list[str] = []

    for cls in sorted(group_labels.unique()):
        cls_groups = group_labels[group_labels == cls].index.to_numpy()
        perm = rng.permutation(cls_groups)
        n = len(perm)
        n_train = max(1, int(round(n * train_frac)))
        n_val = max(1, int(round(n * val_frac))) if n >= 3 else 0
        if n_train + n_val >= n and n >= 3:
            n_train = max(1, n - 2)
            n_val = 1
        train_groups.extend(perm[:n_train].tolist())
        val_groups.extend(perm[n_train : n_train + n_val].tolist())
        test_groups.extend(perm[n_train + n_val :].tolist())

    train_df = df[df[group_col].isin(train_groups)].reset_index(drop=True)
    val_df = df[df[group_col].isin(val_groups)].reset_index(drop=True)
    test_df = df[df[group_col].isin(test_groups)].reset_index(drop=True)
    return train_df, val_df, test_df
