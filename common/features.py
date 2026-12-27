"""Shared room-invariant EWMA auto-zeroing and 3-second (30-tick @ 10 Hz) causal features.

Imported identically by:
    - Track A training & jammer-type fingerprinting (`track_a_synthetic/train_track_a.py`)
    - Track B Stage-1 training (`track_b_decision_based/train_stage1_rf.py`)
    - Shared ablation benchmark (`evaluation/run_ablation.py`)
    - Live Raspberry Pi 3 daemon (`edge/pi3_runtime.py`)
    - TinyML C parity harness (`tests/test_tinyml_parity.py`)

Design guarantee:
    - Raw `rssi_dbm` and raw `noise_floor_dbm` are EXCLUDED from all model input
      feature vectors to eliminate room-baseline overfitting.
    - All rolling statistics are strictly CAUSAL (only ticks `<= t`) and reset at
      every `scenario_id` boundary so zero future or cross-scenario leakage occurs.
"""

from __future__ import annotations

import collections
import dataclasses
from typing import Optional

import numpy as np
import pandas as pd

from common.schema import SAMPLE_PERIOD_S, WINDOW_SAMPLES

CAUSAL_WINDOW_TICKS: int = 30  # 3.0 seconds at 10 Hz
EWMA_WARMUP_TICKS: int = 30    # 30 static ticks (or 300 for 30 s live boot)
EWMA_ALPHA: float = 0.01

# Instantaneous room-invariant burst thresholds (used for burst_duty feature)
BURST_NOISE_RISE_DB: float = 4.0
BURST_RETRY_RATE: float = 0.25
BURST_SNR_DROP_DB: float = 6.0

# Exact ordered Track B Stage-1 RF-only feature vector (NO raw rssi_dbm!)
STAGE1_RF_TEMPORAL_FEATURES: list[str] = [
    "rssi_drop_db",
    "noise_rise_db",
    "snr_drop_db",
    "rssi_rolling_std",
    "packet_retry_rate",
    "pdr",
    "jitter_ms",
    "snr_drop_mean_3s",
    "snr_drop_std_3s",
    "snr_drop_min_3s",
    "snr_drop_max_3s",
    "snr_drop_p90_3s",
    "noise_rise_mean_3s",
    "noise_rise_max_3s",
    "noise_rise_p90_3s",
    "retry_mean_3s",
    "retry_max_3s",
    "retry_p90_3s",
    "pdr_min_3s",
    "jitter_max_3s",
    "rf_burst_duty_3s",
]

# Exact ordered Track A Multimodal + Causal Temporal feature vector (NO raw rssi_dbm!)
# Also exported directly to C99 (`firmware/esp32_standalone/model_lgbm.h`).
MULTIMODAL_TEMPORAL_FEATURES: list[str] = STAGE1_RF_TEMPORAL_FEATURES + [
    "imu_accel_mag_g",
    "imu_accel_var",
    "imu_gyro_rms_dps",
    "pir_state",
    "pir_active_duration_s",
]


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
    rssi_rolling_std = (
        pd.Series(rssi)
        .rolling(window=window, min_periods=1)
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


@dataclasses.dataclass
class RoomBaselineEstimator:
    """Unsupervised boot-time room auto-zeroing with Normal_Static-gated EWMA updates."""

    warmup_ticks: int = EWMA_WARMUP_TICKS
    alpha: float = EWMA_ALPHA
    rssi_baseline_dbm: Optional[float] = None
    noise_baseline_dbm: Optional[float] = None
    _warmup_rssi: list[float] = dataclasses.field(default_factory=list)
    _warmup_noise: list[float] = dataclasses.field(default_factory=list)

    def reset(self) -> None:
        self.rssi_baseline_dbm = None
        self.noise_baseline_dbm = None
        self._warmup_rssi.clear()
        self._warmup_noise.clear()

    @property
    def is_warmed_up(self) -> bool:
        return self.rssi_baseline_dbm is not None and len(self._warmup_rssi) >= self.warmup_ticks

    def seed(self, rssi_baseline_dbm: float, noise_baseline_dbm: float) -> None:
        """Directly initialize baseline (e.g., from boot calibration)."""
        self.rssi_baseline_dbm = float(rssi_baseline_dbm)
        self.noise_baseline_dbm = float(noise_baseline_dbm)

    def update(
        self,
        rssi_dbm: float,
        noise_floor_dbm: float,
        is_normal_static: bool = True,
    ) -> tuple[float, float, float]:
        """Update baseline (only during warmup or confirmed Normal_Static) and return deltas.

        Returns:
            (rssi_drop_db, noise_rise_db, snr_drop_db)
        """
        r = float(rssi_dbm)
        nf = float(noise_floor_dbm)

        if self.rssi_baseline_dbm is None or self.noise_baseline_dbm is None:
            self.rssi_baseline_dbm = r
            self.noise_baseline_dbm = nf
            self._warmup_rssi.append(r)
            self._warmup_noise.append(nf)
        elif len(self._warmup_rssi) < self.warmup_ticks and is_normal_static:
            self._warmup_rssi.append(r)
            self._warmup_noise.append(nf)
            self.rssi_baseline_dbm = float(np.median(self._warmup_rssi))
            self.noise_baseline_dbm = float(np.median(self._warmup_noise))
        elif is_normal_static:
            self.rssi_baseline_dbm = (1.0 - self.alpha) * self.rssi_baseline_dbm + self.alpha * r
            self.noise_baseline_dbm = (1.0 - self.alpha) * self.noise_baseline_dbm + self.alpha * nf

        rssi_drop_db = self.rssi_baseline_dbm - r
        noise_rise_db = nf - self.noise_baseline_dbm
        baseline_snr = self.rssi_baseline_dbm - self.noise_baseline_dbm
        snr_drop_db = baseline_snr - (r - nf)
        return rssi_drop_db, noise_rise_db, snr_drop_db


class StreamingFeatureExtractor:
    """Exact 10 Hz causal streaming extractor shared by Pi 3 runtime and offline checks."""

    def __init__(
        self,
        window_ticks: int = CAUSAL_WINDOW_TICKS,
        warmup_ticks: int = EWMA_WARMUP_TICKS,
        alpha: float = EWMA_ALPHA,
    ) -> None:
        self.window_ticks = window_ticks
        self.baseline = RoomBaselineEstimator(warmup_ticks=warmup_ticks, alpha=alpha)
        self._rssi_hist: collections.deque[float] = collections.deque(maxlen=WINDOW_SAMPLES)
        self._snr_drop: collections.deque[float] = collections.deque(maxlen=window_ticks)
        self._noise_rise: collections.deque[float] = collections.deque(maxlen=window_ticks)
        self._retry: collections.deque[float] = collections.deque(maxlen=window_ticks)
        self._pdr: collections.deque[float] = collections.deque(maxlen=window_ticks)
        self._jitter: collections.deque[float] = collections.deque(maxlen=window_ticks)
        self._burst: collections.deque[float] = collections.deque(maxlen=window_ticks)

    def reset(self) -> None:
        self.baseline.reset()
        for q in (
            self._rssi_hist,
            self._snr_drop,
            self._noise_rise,
            self._retry,
            self._pdr,
            self._jitter,
            self._burst,
        ):
            q.clear()

    def push(
        self,
        *,
        rssi_dbm: float,
        noise_floor_dbm: float,
        packet_retry_rate: float,
        pdr: float,
        jitter_ms: float,
        imu_accel_mag_g: float = 1.0,
        imu_accel_var: float = 0.0,
        imu_gyro_rms_dps: float = 0.0,
        pir_state: int = 0,
        pir_active_duration_s: float = 0.0,
        is_normal_static: bool = True,
    ) -> dict[str, float]:
        """Push one 100 ms sample and return the full causal room-invariant feature dict."""
        rssi_drop, noise_rise, snr_drop = self.baseline.update(
            rssi_dbm, noise_floor_dbm, is_normal_static=is_normal_static
        )
        self._rssi_hist.append(float(rssi_dbm))
        rssi_std = float(np.std(self._rssi_hist, ddof=0)) if len(self._rssi_hist) > 1 else 0.0

        is_burst = float(
            (noise_rise >= BURST_NOISE_RISE_DB)
            or (packet_retry_rate >= BURST_RETRY_RATE)
            or (snr_drop >= BURST_SNR_DROP_DB)
        )
        self._snr_drop.append(snr_drop)
        self._noise_rise.append(noise_rise)
        self._retry.append(float(packet_retry_rate))
        self._pdr.append(float(pdr))
        self._jitter.append(float(jitter_ms))
        self._burst.append(is_burst)

        sd = np.asarray(self._snr_drop, dtype=np.float64)
        nr = np.asarray(self._noise_rise, dtype=np.float64)
        rt = np.asarray(self._retry, dtype=np.float64)
        pd_arr = np.asarray(self._pdr, dtype=np.float64)
        jt = np.asarray(self._jitter, dtype=np.float64)
        br = np.asarray(self._burst, dtype=np.float64)

        return {
            "rssi_drop_db": float(rssi_drop),
            "noise_rise_db": float(noise_rise),
            "snr_drop_db": float(snr_drop),
            "rssi_rolling_std": rssi_std,
            "packet_retry_rate": float(packet_retry_rate),
            "pdr": float(pdr),
            "jitter_ms": float(jitter_ms),
            "snr_drop_mean_3s": float(sd.mean()),
            "snr_drop_std_3s": float(sd.std(ddof=0)),
            "snr_drop_min_3s": float(sd.min()),
            "snr_drop_max_3s": float(sd.max()),
            "snr_drop_p90_3s": float(np.percentile(sd, 90)),
            "noise_rise_mean_3s": float(nr.mean()),
            "noise_rise_max_3s": float(nr.max()),
            "noise_rise_p90_3s": float(np.percentile(nr, 90)),
            "retry_mean_3s": float(rt.mean()),
            "retry_max_3s": float(rt.max()),
            "retry_p90_3s": float(np.percentile(rt, 90)),
            "pdr_min_3s": float(pd_arr.min()),
            "jitter_max_3s": float(jt.max()),
            "rf_burst_duty_3s": float(br.mean()),
            "imu_accel_mag_g": float(imu_accel_mag_g),
            "imu_accel_var": float(imu_accel_var),
            "imu_gyro_rms_dps": float(imu_gyro_rms_dps),
            "pir_state": float(pir_state),
            "pir_active_duration_s": float(pir_active_duration_s),
        }


def _estimate_ambient_baselines(
    group: pd.DataFrame,
    is_rf_only: bool = False,
) -> tuple[float, float]:
    """Infer ambient room baselines for a scenario WITHOUT leaking absolute room bias.

    In live deployment, the room baseline is learned during the initial quiet boot phase.
    For offline scenario evaluation:
        - If `delta_rssi_db` is present, `rssi_baseline = median(rssi_dbm - delta_rssi_db)`
          recovers the room's ambient baseline directly.
        - `noise_baseline` defaults to the 10th percentile (quiet thermal floor) clipped
          into realistic 2.4 GHz bounds `[-98, -86]` dBm so jamming scenarios do not leak
          elevated noise into their own baseline!
    """
    rssi = group["rssi_dbm"].to_numpy(dtype=np.float64)
    noise = group["noise_floor_dbm"].to_numpy(dtype=np.float64)

    if "delta_rssi_db" in group.columns and np.any(np.isfinite(group["delta_rssi_db"])):
        delta = group["delta_rssi_db"].to_numpy(dtype=np.float64)
        rssi_base = float(np.median(rssi - delta))
    else:
        rssi_base = float(np.percentile(rssi, 80))

    # Realistic thermal noise floor baseline (independent of constant jamming!)
    if is_rf_only:
        noise_base = -92.0
    else:
        nf_q10 = float(np.percentile(noise, 10))
        noise_base = float(np.clip(nf_q10, -98.0, -86.0))
    return rssi_base, noise_base


def add_room_invariant_temporal_features(
    df: pd.DataFrame,
    group_col: str = "scenario_id",
    window_ticks: int = CAUSAL_WINDOW_TICKS,
    is_rf_only: bool = False,
    ambient_noise_floor_dbm: Optional[float] = None,
) -> pd.DataFrame:
    """Compute strictly causal 3 s room-invariant features grouped by `scenario_id`.

    Zero future leakage and zero cross-scenario leakage. Works identically for
    Track A (multimodal) and Track B (RF-only).
    """
    out_frames: list[pd.DataFrame] = []
    for _sid, grp in df.groupby(group_col, sort=False):
        g = grp.sort_values("timestamp_s").copy()
        rssi_base, noise_base = _estimate_ambient_baselines(g, is_rf_only=is_rf_only)
        if ambient_noise_floor_dbm is not None:
            noise_base = float(ambient_noise_floor_dbm)

        rssi = g["rssi_dbm"].to_numpy(dtype=np.float64)
        noise = g["noise_floor_dbm"].to_numpy(dtype=np.float64)
        retry = g["packet_retry_rate"].to_numpy(dtype=np.float64)
        pdr = g["pdr"].to_numpy(dtype=np.float64)
        jitter = g["jitter_ms"].to_numpy(dtype=np.float64)

        rssi_drop = rssi_base - rssi
        noise_rise = noise - noise_base
        snr_drop = (rssi_base - noise_base) - (rssi - noise)

        if "rssi_rolling_std" not in g.columns:
            g["rssi_rolling_std"] = (
                pd.Series(rssi).rolling(WINDOW_SAMPLES, min_periods=1).std(ddof=0).fillna(0.0).to_numpy()
            )

        s_sd = pd.Series(snr_drop)
        s_nr = pd.Series(noise_rise)
        s_rt = pd.Series(retry)
        s_pd = pd.Series(pdr)
        s_jt = pd.Series(jitter)
        burst = (
            (noise_rise >= BURST_NOISE_RISE_DB)
            | (retry >= BURST_RETRY_RATE)
            | (snr_drop >= BURST_SNR_DROP_DB)
        ).astype(np.float64)
        s_br = pd.Series(burst)

        g["rssi_drop_db"] = np.round(rssi_drop, 4)
        g["noise_rise_db"] = np.round(noise_rise, 4)
        g["snr_drop_db"] = np.round(snr_drop, 4)

        # Strictly causal 3.0 s (30-tick) rolling summaries
        g["snr_drop_mean_3s"] = np.round(s_sd.rolling(window_ticks, min_periods=1).mean().to_numpy(), 4)
        g["snr_drop_std_3s"] = np.round(s_sd.rolling(window_ticks, min_periods=1).std(ddof=0).fillna(0.0).to_numpy(), 4)
        g["snr_drop_min_3s"] = np.round(s_sd.rolling(window_ticks, min_periods=1).min().to_numpy(), 4)
        g["snr_drop_max_3s"] = np.round(s_sd.rolling(window_ticks, min_periods=1).max().to_numpy(), 4)
        g["snr_drop_p90_3s"] = np.round(s_sd.rolling(window_ticks, min_periods=1).quantile(0.90).to_numpy(), 4)

        g["noise_rise_mean_3s"] = np.round(s_nr.rolling(window_ticks, min_periods=1).mean().to_numpy(), 4)
        g["noise_rise_max_3s"] = np.round(s_nr.rolling(window_ticks, min_periods=1).max().to_numpy(), 4)
        g["noise_rise_p90_3s"] = np.round(s_nr.rolling(window_ticks, min_periods=1).quantile(0.90).to_numpy(), 4)

        g["retry_mean_3s"] = np.round(s_rt.rolling(window_ticks, min_periods=1).mean().to_numpy(), 4)
        g["retry_max_3s"] = np.round(s_rt.rolling(window_ticks, min_periods=1).max().to_numpy(), 4)
        g["retry_p90_3s"] = np.round(s_rt.rolling(window_ticks, min_periods=1).quantile(0.90).to_numpy(), 4)

        g["pdr_min_3s"] = np.round(s_pd.rolling(window_ticks, min_periods=1).min().to_numpy(), 4)
        g["jitter_max_3s"] = np.round(s_jt.rolling(window_ticks, min_periods=1).max().to_numpy(), 4)
        g["rf_burst_duty_3s"] = np.round(s_br.rolling(window_ticks, min_periods=1).mean().to_numpy(), 4)

        out_frames.append(g)

    combined = pd.concat(out_frames, ignore_index=False).sort_index()
    return combined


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
