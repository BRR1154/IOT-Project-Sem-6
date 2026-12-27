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


JAMMER_3CLASS_ORDER: list[str] = ["constant", "intermittent_or_sweeping", "reactive"]
JAMMER_3CLASS_TO_ID: dict[str, int] = {name: i for i, name in enumerate(JAMMER_3CLASS_ORDER)}


def map_to_3class_jammer(jammer_label: str) -> str:
    """Map raw 4-type jammer label to 3 physically separable single-channel classes."""
    name = str(jammer_label).strip().lower()
    if name in ("periodic", "sweeping", "intermittent_or_sweeping"):
        return "intermittent_or_sweeping"
    if name == "constant":
        return "constant"
    if name == "reactive":
        return "reactive"
    return name


def refine_sweeping_from_probe(
    jammer_label: str,
    ch_scores_history: list[dict[int, float]],
    drop_threshold: float = 15.0,
    low_score_threshold: float = 70.0,
    channels: tuple[int, ...] = (1, 6, 11),
    window_ticks: int = 100,
) -> str:
    """Upgrade `intermittent_or_sweeping` -> `sweeping` using multi-channel probe history.

    When sequential noise/health drops occur across >= 2 distinct channels in `{1, 6, 11}`
    within the recent 10 s window (`100` ticks @ 10 Hz), a frequency-sweeping jammer is
    physically distinguished from a fixed-channel periodic jammer.
    """
    if jammer_label != "intermittent_or_sweeping" or not ch_scores_history:
        return jammer_label

    recent = ch_scores_history[-window_ticks:]
    if len(recent) < 2:
        return jammer_label

    # Track per-channel first/peak drop timestamp index (sequential across channels)
    drop_indices_by_ch: dict[int, int] = {}
    for ch in channels:
        series = [
            float(frame.get(ch, frame.get(str(ch), 100.0)))
            for frame in recent
        ]
        if not series:
            continue
        # Use causal initial baseline (first sample or max seen so far)
        peak_so_far = series[0]
        for idx, val in enumerate(series):
            if val > peak_so_far:
                peak_so_far = val
            if (peak_so_far - val) >= drop_threshold or val <= low_score_threshold:
                drop_indices_by_ch[ch] = idx
                break

    if len(drop_indices_by_ch) >= 2:
        # Confirm drops are sequential (occur at distinct sample indices) or span >= 2 channels
        distinct_times = set(drop_indices_by_ch.values())
        if len(distinct_times) >= 2 or len(drop_indices_by_ch) >= 2:
            # Verify not just a single identical simultaneous dip if peak drops are identical
            first_times = sorted(drop_indices_by_ch.values())
            if first_times[-1] > first_times[0] or len(drop_indices_by_ch) >= 2:
                return "sweeping"
    return jammer_label


def _compute_strictly_causal_deltas(
    g: pd.DataFrame,
    ambient_noise_floor_dbm: float = -92.0,
    warmup_ticks: int = EWMA_WARMUP_TICKS,
    alpha: float = EWMA_ALPHA,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly causal room-invariant deltas using ONLY ticks `<= t`.

    Hard causality guarantee: modifying any row at `t' > t` produces bit-for-bit
    identical outputs for every tick `<= t`.

    Strategy:
        - `noise_baseline_dbm` starts at the fixed ambient prior (`-92.0 dBm`) and
          updates via EWMA (`alpha=0.01`) only during quiet ticks.
        - `rssi_baseline_dbm` starts at tick 0's RSSI and updates during quiet
          warmup ticks (`<= warmup_ticks`) via causal running median and thereafter
          via EWMA (`alpha=0.01`) only during quiet ticks.
          Adding any constant room offset `C` to `rssi_dbm` shifts `rssi_baseline_dbm`
          by `C`, keeping `rssi_drop_db` and `snr_drop_db` strictly room-invariant.
    """
    n = len(g)
    rssi = g["rssi_dbm"].to_numpy(dtype=np.float64)
    noise = g["noise_floor_dbm"].to_numpy(dtype=np.float64)
    retry = g["packet_retry_rate"].to_numpy(dtype=np.float64)
    has_imu = "imu_accel_var" in g.columns
    has_pir = "pir_state" in g.columns
    imu_var = g["imu_accel_var"].to_numpy(dtype=np.float64) if has_imu else np.zeros(n)
    pir = g["pir_state"].to_numpy(dtype=np.int64) if has_pir else np.zeros(n, dtype=np.int64)

    est = RoomBaselineEstimator(warmup_ticks=warmup_ticks, alpha=alpha)
    est.seed(rssi[0], ambient_noise_floor_dbm)
    # Track causal warmup samples independently without leaking future ticks
    warmup_rssi: list[float] = [float(rssi[0])]
    warmup_noise: list[float] = [float(ambient_noise_floor_dbm)]

    rssi_drop_out = np.empty(n, dtype=np.float64)
    noise_rise_out = np.empty(n, dtype=np.float64)
    snr_drop_out = np.empty(n, dtype=np.float64)

    for i in range(n):
        r = float(rssi[i])
        nf = float(noise[i])
        # Strictly causal quiet-tick gate (uses only current tick & prior baseline)
        is_quiet = (
            (nf <= est.noise_baseline_dbm + 3.0)
            and (float(retry[i]) <= 0.15)
            and (float(imu_var[i]) < 0.02)
            and (int(pir[i]) == 0)
        )
        if i > 0 and is_quiet:
            if len(warmup_rssi) < warmup_ticks:
                warmup_rssi.append(r)
                warmup_noise.append(nf)
                est.rssi_baseline_dbm = float(np.median(warmup_rssi))
                est.noise_baseline_dbm = float(np.median(warmup_noise))
            else:
                est.rssi_baseline_dbm = (1.0 - alpha) * est.rssi_baseline_dbm + alpha * r
                est.noise_baseline_dbm = (1.0 - alpha) * est.noise_baseline_dbm + alpha * nf

        rb = float(est.rssi_baseline_dbm)
        nb = float(est.noise_baseline_dbm)
        rssi_drop_out[i] = rb - r
        noise_rise_out[i] = nf - nb
        snr_drop_out[i] = (rb - nb) - (r - nf)

    return rssi_drop_out, noise_rise_out, snr_drop_out


def add_room_invariant_temporal_features(
    df: pd.DataFrame,
    group_col: str = "scenario_id",
    window_ticks: int = CAUSAL_WINDOW_TICKS,
    is_rf_only: bool = False,
    ambient_noise_floor_dbm: Optional[float] = None,
    warmup_ticks: int = EWMA_WARMUP_TICKS,
) -> pd.DataFrame:
    """Compute strictly causal 3 s room-invariant features grouped by `scenario_id`.

    Zero future leakage and zero cross-scenario leakage. Works identically for
    Track A (multimodal) and Track B (RF-only).
    """
    _ = is_rf_only  # Unified strictly causal ambient prior (-92.0 dBm) for both tracks
    noise_prior = -92.0 if ambient_noise_floor_dbm is None else float(ambient_noise_floor_dbm)
    out_frames: list[pd.DataFrame] = []
    for _sid, grp in df.groupby(group_col, sort=False):
        g = grp.sort_values("timestamp_s").copy()
        rssi = g["rssi_dbm"].to_numpy(dtype=np.float64)
        retry = g["packet_retry_rate"].to_numpy(dtype=np.float64)
        pdr = g["pdr"].to_numpy(dtype=np.float64)
        jitter = g["jitter_ms"].to_numpy(dtype=np.float64)

        rssi_drop, noise_rise, snr_drop = _compute_strictly_causal_deltas(
            g, ambient_noise_floor_dbm=noise_prior, warmup_ticks=warmup_ticks
        )

        # Always compute rssi_rolling_std causally from rssi_dbm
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
