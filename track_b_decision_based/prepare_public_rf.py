"""Public 802.11 / wireless jamming dataset loaders and room-invariant RF harmonizer.

Supported external dataset adapters (place downloaded CSV/NPZ/MAT files under `data/raw/`):
    1. Hanegraaf et al. (2026), IEEE 802.11 Weak-Jamming Dataset (arXiv:2505.19633)
       `data/raw/hanegraaf_2026/*.csv`
    2. Alhazbi et al. (2022), Indoor Wireless Jamming IQ Dataset (Zenodo 10.5281/zenodo.7119040)
       `data/raw/alhazbi_zenodo/*.csv` or `*.npy` (windowed IQ summary; avoids 118.5 GB dump)
    3. WiFiSpectralJam (2026), ath10k Spectral-Scan Dataset (arXiv:2608.15728)
       `data/raw/wifispectraljam/*.csv`
    4. Generic CSV RF jamming benchmarks
       `data/raw/generic_rf/*.csv`

Offline reproducibility:
    When `data/raw/` has no downloaded external files, this module explicitly logs that
    it is generating a clearly tagged `offline_rf_benchmark` dataset (zero synthetic
    IMU/PIR stitching!) using multi-environment statistical RF profiles so Track B
    Stage-1 training and benchmarking run cleanly end-to-end.

All outputs are harmonized to room-invariant RF features:
    `delta_rssi_db`, `rssi_rolling_std`, `snr_db`, `packet_retry_rate`, `pdr`, `jitter_ms`
with binary target `rf_anomaly` (`0 = Benign RF`, `1 = RF Anomaly / Jamming`), split
strictly by `scenario_id` (zero temporal window leakage).
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from common.features import compute_rolling_rf_features, group_train_val_test_split
from common.schema import ROOM_INVARIANT_RF_FEATURES, SAMPLE_PERIOD_S, WINDOW_SAMPLES

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = REPO_ROOT / "data" / "raw"
DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"

# Flexible column alias table for generic CSV RF jamming datasets
COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "rssi_dbm": ("rssi_dbm", "rssi", "signal_dbm", "signal_strength", "rx_power_dbm", "power_dbm"),
    "noise_floor_dbm": ("noise_floor_dbm", "noise_floor", "noise_dbm", "nf_dbm", "noise"),
    "snr_db": ("snr_db", "snr", "sinr_db", "sinr"),
    "packet_retry_rate": ("packet_retry_rate", "retry_rate", "retransmission_rate", "retry_ratio", "retries"),
    "pdr": ("pdr", "packet_delivery_ratio", "delivery_ratio", "success_rate"),
    "jitter_ms": ("jitter_ms", "jitter", "delay_var_ms", "iat_std_ms"),
    "label": ("rf_anomaly", "label", "is_jamming", "jammed", "attack", "target", "class"),
    "timestamp_s": ("timestamp_s", "timestamp", "time_s", "time", "t"),
    "scenario_id": ("scenario_id", "session_id", "capture_id", "run_id", "trace_id"),
    "jammer_type": ("jammer_type", "attack_type", "interference_type", "jam_type"),
}


def _find_col(df: pd.DataFrame, canonical: str) -> str | None:
    lower_map = {c.strip().lower(): c for c in df.columns}
    for alias in COLUMN_ALIASES.get(canonical, (canonical,)):
        if alias in lower_map:
            return lower_map[alias]
    return None


def _coerce_binary_label(series: pd.Series) -> np.ndarray:
    """Convert numeric or string jamming labels to {0, 1}."""
    if pd.api.types.is_numeric_dtype(series):
        return (series.to_numpy(dtype=np.float64) > 0).astype(np.int64)
    text = series.astype(str).str.strip().str.lower()
    benign_tokens = {"0", "benign", "normal", "silent", "no_jamming", "none", "clean", "false"}
    return (~text.isin(benign_tokens)).astype(np.int64)


def harmonize_generic_rf_dataframe(
    raw_df: pd.DataFrame,
    source_name: str,
    default_scenario_id: str,
) -> pd.DataFrame:
    """Map an arbitrary RF CSV/summary DataFrame into the Track B room-invariant schema."""
    n = len(raw_df)
    if n == 0:
        raise ValueError(f"Empty dataframe passed from source '{source_name}'.")

    rssi_col = _find_col(raw_df, "rssi_dbm")
    noise_col = _find_col(raw_df, "noise_floor_dbm")
    snr_col = _find_col(raw_df, "snr_db")
    retry_col = _find_col(raw_df, "packet_retry_rate")
    pdr_col = _find_col(raw_df, "pdr")
    jitter_col = _find_col(raw_df, "jitter_ms")
    label_col = _find_col(raw_df, "label")
    ts_col = _find_col(raw_df, "timestamp_s")
    scn_col = _find_col(raw_df, "scenario_id")
    jtype_col = _find_col(raw_df, "jammer_type")

    if label_col is None:
        raise ValueError(f"Source '{source_name}' is missing a recognizable label column.")

    y_bin = _coerce_binary_label(raw_df[label_col])

    # Baseline noise floor fallback: typical 2.4 GHz 20 MHz commodity NIC noise floor
    noise = (
        raw_df[noise_col].astype(float).to_numpy()
        if noise_col
        else np.full(n, -92.0, dtype=np.float64)
    )
    if rssi_col:
        rssi = raw_df[rssi_col].astype(float).to_numpy()
    elif snr_col:
        rssi = noise + raw_df[snr_col].astype(float).to_numpy()
    else:
        raise ValueError(f"Source '{source_name}' requires either RSSI or SNR column.")

    # Use benign median RSSI (or first-quantile fallback) as room baseline for delta_rssi_db
    benign_mask = y_bin == 0
    baseline_rssi = float(np.median(rssi[benign_mask])) if benign_mask.any() else float(np.median(rssi))
    rf = compute_rolling_rf_features(rssi, noise, baseline_rssi_dbm=baseline_rssi, window=WINDOW_SAMPLES)

    if snr_col:
        snr_db = raw_df[snr_col].astype(float).to_numpy()
    else:
        snr_db = rf["snr_db"]

    # Derive missing MAC columns conservatively from SNR if a PHY-only source omits them
    pdr_est = np.clip(1.0 / (1.0 + np.exp(-0.40 * (snr_db - 8.5))), 0.02, 0.998)
    if pdr_col:
        pdr = raw_df[pdr_col].astype(float).to_numpy()
        if pdr.max() > 1.5:  # percentage -> [0, 1]
            pdr = pdr / 100.0
        pdr = np.clip(pdr, 0.0, 1.0)
    else:
        pdr = pdr_est

    if retry_col:
        retry = raw_df[retry_col].astype(float).to_numpy()
        if retry.max() > 1.5:  # percentage -> [0, 1]
            retry = retry / 100.0
        retry = np.clip(retry, 0.0, 1.0)
    else:
        retry = np.clip(1.0 - pdr, 0.0, 1.0)

    if jitter_col:
        jitter = np.clip(raw_df[jitter_col].astype(float).to_numpy(), 0.0, 1000.0)
    else:
        jitter = np.clip(1.5 + 22.0 * retry + 65.0 * (retry**2), 0.3, 500.0)

    timestamps = (
        raw_df[ts_col].astype(float).to_numpy()
        if ts_col
        else np.round(np.arange(n, dtype=np.float64) * SAMPLE_PERIOD_S, 4)
    )
    scenario_ids = (
        raw_df[scn_col].astype(str).to_numpy()
        if scn_col
        else np.full(n, default_scenario_id, dtype=object)
    )
    jammer_types = (
        raw_df[jtype_col].astype(str).str.lower().to_numpy()
        if jtype_col
        else np.where(y_bin == 1, "unknown_rf", "none")
    )

    return pd.DataFrame(
        {
            "delta_rssi_db": np.round(rf["delta_rssi_db"], 4),
            "rssi_rolling_std": np.round(rf["rssi_rolling_std"], 4),
            "snr_db": np.round(snr_db, 4),
            "packet_retry_rate": np.round(retry, 4),
            "pdr": np.round(pdr, 4),
            "jitter_ms": np.round(jitter, 4),
            "rssi_dbm": np.round(rf["rssi_dbm"], 4),
            "noise_floor_dbm": np.round(rf["noise_floor_dbm"], 4),
            "timestamp_s": timestamps,
            "scenario_id": scenario_ids,
            "jammer_type": jammer_types,
            "rf_anomaly": y_bin,
            "source": source_name,
        }
    )


def extract_iq_windows_alhazbi(
    iq_complex: np.ndarray,
    label: int,
    scenario_id: str,
    samples_per_window: int = 1024,
    jammer_type: str = "constant",
    noise_floor_ref_dbm: float = -92.0,
) -> pd.DataFrame:
    """Convert raw complex IQ samples (Alhazbi et al., Zenodo 7119040) to 10 Hz RF features."""
    iq = np.asarray(iq_complex, dtype=np.complex128).ravel()
    n_win = len(iq) // samples_per_window
    if n_win == 0:
        raise ValueError("IQ trace shorter than one window.")
    reshaped = iq[: n_win * samples_per_window].reshape(n_win, samples_per_window)
    power = np.mean(np.abs(reshaped) ** 2, axis=1)
    # Estimate effective noise floor proxy via lower spectral quartile
    spec = np.abs(np.fft.fft(reshaped, axis=1)) ** 2 / samples_per_window
    nf_lin = np.percentile(spec, 25, axis=1)
    rssi_dbm = 10.0 * np.log10(np.maximum(power, 1e-12)) - 45.0
    noise_dbm = noise_floor_ref_dbm + 10.0 * np.log10(np.maximum(nf_lin / np.median(nf_lin + 1e-12), 1e-6))
    snr_db = np.clip(rssi_dbm - noise_dbm, -15.0, 50.0)
    raw_df = pd.DataFrame(
        {
            "rssi_dbm": rssi_dbm,
            "noise_floor_dbm": noise_dbm,
            "snr_db": snr_db,
            "label": np.full(n_win, int(label), dtype=np.int64),
            "scenario_id": scenario_id,
            "jammer_type": jammer_type if label else "none",
        }
    )
    return harmonize_generic_rf_dataframe(raw_df, "alhazbi_zenodo", scenario_id)


def load_hanegraaf_2026_adapter(raw_dir: Path) -> list[pd.DataFrame]:
    """Load CSV feature exports from Hanegraaf et al. (2026) IEEE 802.11 weak-jamming dataset."""
    folder = raw_dir / "hanegraaf_2026"
    if not folder.exists():
        return []
    frames = []
    for i, path in enumerate(sorted(folder.glob("*.csv"))):
        raw = pd.read_csv(path)
        frames.append(harmonize_generic_rf_dataframe(raw, "hanegraaf_2026", f"hanegraaf_{i:03d}"))
    return frames


def load_alhazbi_zenodo_adapter(raw_dir: Path) -> list[pd.DataFrame]:
    """Load Alhazbi et al. (Zenodo 7119040) summary CSVs or `.npy` IQ shards."""
    folder = raw_dir / "alhazbi_zenodo"
    if not folder.exists():
        return []
    frames = []
    for i, path in enumerate(sorted(folder.glob("*.csv"))):
        raw = pd.read_csv(path)
        frames.append(harmonize_generic_rf_dataframe(raw, "alhazbi_zenodo", f"alhazbi_{i:03d}"))
    for i, path in enumerate(sorted(folder.glob("*.npy"))):
        arr = np.load(path)
        iq = arr[:, 0] + 1j * arr[:, 1] if arr.ndim == 2 and arr.shape[1] == 2 else arr
        stem = path.stem.lower()
        is_jam = 0 if ("silent" in stem or "normal" in stem or "no_jam" in stem) else 1
        jtype = "tone" if "tone" in stem else ("constant" if is_jam else "none")
        frames.append(
            extract_iq_windows_alhazbi(iq, label=is_jam, scenario_id=f"alhazbi_iq_{i:03d}", jammer_type=jtype)
        )
    return frames


def load_wifispectraljam_adapter(raw_dir: Path) -> list[pd.DataFrame]:
    """Load WiFiSpectralJam (arXiv:2608.15728) derived spectral-summary CSVs."""
    folder = raw_dir / "wifispectraljam"
    if not folder.exists():
        return []
    frames = []
    for i, path in enumerate(sorted(folder.glob("*.csv"))):
        raw = pd.read_csv(path)
        frames.append(harmonize_generic_rf_dataframe(raw, "wifispectraljam", f"wsj_{i:03d}"))
    return frames


def load_generic_csv_adapter(raw_dir: Path) -> list[pd.DataFrame]:
    """Load any standard CSV RF jamming benchmark under `data/raw/generic_rf/`."""
    folder = raw_dir / "generic_rf"
    if not folder.exists():
        return []
    frames = []
    for i, path in enumerate(sorted(folder.glob("*.csv"))):
        raw = pd.read_csv(path)
        frames.append(harmonize_generic_rf_dataframe(raw, "generic_csv", f"gen_rf_{i:03d}"))
    return frames


def generate_offline_rf_benchmark(
    num_sessions: int = 120,
    samples_per_session: int = 80,
    seed: int = 101,
) -> pd.DataFrame:
    """Create an RF-only multi-environment fallback benchmark when `data/raw/` is empty.

    NOTE: This is intentionally independent of Track A (different RNG, room baselines,
    weak-jamming regimes, and NO IMU/PIR stitching) so Stage-1 RF generalization can
    be evaluated cleanly before external datasets are downloaded.
    """
    rng = np.random.default_rng(seed)
    frames: list[pd.DataFrame] = []
    jtypes = ["constant", "periodic", "reactive", "sweeping"]

    for sid in range(num_sessions):
        is_jam = int(sid >= num_sessions // 2)
        baseline_rssi = float(rng.uniform(-74.0, -44.0))
        base_noise = float(rng.uniform(-96.0, -87.0))
        t = np.round(np.arange(samples_per_session, dtype=np.float64) * SAMPLE_PERIOD_S, 4)

        if not is_jam:
            # Benign RF mixes static + realistic indoor multipath/shadowing dips
            # (crucial so Stage-1 represents real public RF variance!)
            sub_mode = sid % 3
            if sub_mode == 0:  # static clean
                rssi = baseline_rssi + rng.normal(0.0, 0.85, size=samples_per_session)
            elif sub_mode == 1:  # slow indoor fading
                rssi = (
                    baseline_rssi
                    + 3.5 * np.sin(0.8 * t + rng.uniform(0, 6.28))
                    + 1.8 * np.sin(2.4 * t + rng.uniform(0, 6.28))
                    + rng.normal(0.0, 1.1, size=samples_per_session)
                )
            else:  # transient blockage dip (benign RF, non-jamming!)
                tc = samples_per_session * SAMPLE_PERIOD_S * rng.uniform(0.3, 0.7)
                dip = rng.uniform(6.0, 13.0) * np.exp(-0.5 * ((t - tc) / 0.8) ** 2)
                rssi = baseline_rssi - dip + rng.normal(0.0, 0.9, size=samples_per_session)
            noise = np.full(samples_per_session, base_noise) + rng.normal(0.0, 0.4, size=samples_per_session)
            jam_factor = np.zeros(samples_per_session)
            jtype = "none"
        else:
            jtype = jtypes[sid % len(jtypes)]
            jsr = float(rng.uniform(-4.0, 15.0))
            rssi = baseline_rssi + rng.normal(0.0, 1.1, size=samples_per_session)
            if jtype == "constant":
                jam_factor = np.ones(samples_per_session)
            elif jtype == "periodic":
                duty = rng.uniform(0.35, 0.60)
                jam_factor = ((np.mod(t, 2.0) / 2.0) < duty).astype(np.float64)
            elif jtype == "reactive":
                jam_factor = np.where(rng.random(samples_per_session) < 0.80, 1.0, 0.25)
            else:  # sweeping
                f_mhz = 2400.0 + 83.5 * (np.mod(t, 2.2) / 2.2)
                jam_factor = np.exp(-0.5 * ((f_mhz - 2412.0) / 11.0) ** 2)
            p_jam_mw = 10.0 ** ((baseline_rssi + jsr) / 10.0)
            nf_mw = 10.0 ** (base_noise / 10.0)
            noise = 10.0 * np.log10(nf_mw + jam_factor * p_jam_mw) + rng.normal(0.0, 0.5, size=samples_per_session)

        snr_db = rssi - noise
        pdr = np.clip(
            (1.0 / (1.0 + np.exp(-0.40 * (snr_db - 8.2)))) * (1.0 - 0.30 * jam_factor)
            + rng.normal(0.0, 0.03, size=samples_per_session),
            0.02,
            0.995,
        )
        retry = np.clip(
            0.90 * (1.0 - pdr) + 0.09 * jam_factor + rng.normal(0.0, 0.03, size=samples_per_session),
            0.0,
            0.99,
        )
        jitter = np.clip(
            1.6 + 19.0 * retry + 72.0 * (retry**2) + 25.0 * jam_factor + rng.normal(0.0, 1.5, size=samples_per_session),
            0.3,
            450.0,
        )
        raw = pd.DataFrame(
            {
                "rssi_dbm": rssi,
                "noise_floor_dbm": noise,
                "snr_db": snr_db,
                "packet_retry_rate": retry,
                "pdr": pdr,
                "jitter_ms": jitter,
                "timestamp_s": t,
                "scenario_id": f"rf_bench_{sid:04d}",
                "jammer_type": jtype,
                "label": np.full(samples_per_session, is_jam, dtype=np.int64),
            }
        )
        frames.append(
            harmonize_generic_rf_dataframe(
                raw, source_name="offline_rf_benchmark", default_scenario_id=f"rf_bench_{sid:04d}"
            )
        )
    return pd.concat(frames, ignore_index=True)


def prepare_public_rf_dataset(
    raw_dir: Path = DEFAULT_RAW_DIR,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    allow_offline_fallback: bool = True,
    seed: int = 101,
) -> dict[str, Any]:
    """Ingest, harmonize, and group-split all available public RF jamming datasets."""
    raw_dir = Path(raw_dir)
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    frames: list[pd.DataFrame] = []
    for loader in (
        load_hanegraaf_2026_adapter,
        load_alhazbi_zenodo_adapter,
        load_wifispectraljam_adapter,
        load_generic_csv_adapter,
    ):
        frames.extend(loader(raw_dir))

    if not frames:
        if not allow_offline_fallback:
            raise FileNotFoundError(
                f"No public RF dataset files found under {raw_dir}. "
                "Place CSV/NPY exports under hanegraaf_2026/, alhazbi_zenodo/, "
                "wifispectraljam/, or generic_rf/."
            )
        logger.warning(
            "No external datasets staged under %s; generating clearly tagged "
            "'offline_rf_benchmark' RF-only fallback for reproducible Stage-1 training.",
            raw_dir,
        )
        full_df = generate_offline_rf_benchmark(seed=seed)
    else:
        full_df = pd.concat(frames, ignore_index=True)

    train_df, val_df, test_df = group_train_val_test_split(
        full_df,
        group_col="scenario_id",
        label_col="rf_anomaly",
        train_frac=0.70,
        val_frac=0.15,
        seed=seed,
    )
    assert len(set(train_df["scenario_id"]) & set(test_df["scenario_id"])) == 0
    assert len(set(train_df["scenario_id"]) & set(val_df["scenario_id"])) == 0

    for name, part in (("full", full_df), ("train", train_df), ("val", val_df), ("test", test_df)):
        part.to_parquet(artifacts_dir / f"public_rf_{name}.parquet", index=False)
        part.to_csv(artifacts_dir / f"public_rf_{name}.csv", index=False)

    stats = {
        "sources": sorted(full_df["source"].unique().tolist()),
        "features": ROOM_INVARIANT_RF_FEATURES,
        "total_rows": int(len(full_df)),
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "benign_rows": int((full_df["rf_anomaly"] == 0).sum()),
        "anomaly_rows": int((full_df["rf_anomaly"] == 1).sum()),
        "overlap_check_passed": True,
    }
    (artifacts_dir / "public_rf_stats.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Harmonize public RF jamming datasets for Track B.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--strict-external-only", action="store_true")
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    stats = prepare_public_rf_dataset(
        raw_dir=args.raw_dir,
        artifacts_dir=args.artifacts_dir,
        allow_offline_fallback=not args.strict_external_only,
        seed=args.seed,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
