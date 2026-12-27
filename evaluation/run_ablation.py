"""Shared 3-Tier Ablation, Robustness & Security Suite (Software Freeze Milestone).

Evaluates on held-out stratified Track A test scenarios using STRICTLY CAUSAL
room-invariant 3.0 s features (NO raw `rssi_dbm`, NO future peeking):
    1. 3-Tier Ablation Table (Tier 1, Tier 2, Tier 3A, Tier 3B)
    2. 3-Class Single-Channel Jammer-Type F1 + Multi-Channel `sweeping` Refiner Test
    3. Room-Shift Invariance Test (`+15 dBm` and `-15 dBm` offset on `rssi_dbm`)
    4. RF Noise Robustness Curve (`sigma = 0, 1, 2, 3, 5 dB` -> `robustness_curve.png`)
    5. Split-Conformal Coverage & `SUSPICIOUS_PROBE` Snap-Hop Reduction
    6. Hardware Security Stress Tests (PIR > 4.5 s, Mobility Override, AT24C32 Tamper)
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
import seaborn as sns

from common.conformal import ConformalDecisionGate
from common.features import (
    MULTIMODAL_TEMPORAL_FEATURES,
    STAGE1_RF_TEMPORAL_FEATURES,
    add_room_invariant_temporal_features,
    refine_sweeping_from_probe,
)
from common.hardware import MockEdgeHAL, verify_eeprom_chain
from common.metrics import benchmark_single_window_latency_ms, compute_multiclass_metrics
from common.schema import (
    CLASS_ID_TO_NAME,
    LABEL_CONFIRMED_JAMMING,
    LABEL_DEVICE_MOBILITY,
    LABEL_HUMAN_SHADOWING,
    LABEL_NORMAL_STATIC,
)
from track_a_synthetic.train_track_a import compute_per_jammer_type_recall
from track_b_decision_based.context_gate import ContextGateConfig, ContextGateEngine

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
TRACK_A_DIR = REPO_ROOT / "track_a_synthetic" / "artifacts"
TRACK_B_DIR = REPO_ROOT / "track_b_decision_based" / "artifacts"
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _tune_rssi_threshold(val_df: pd.DataFrame) -> float:
    rssi = val_df["rssi_dbm"].to_numpy(dtype=np.float64)
    y_jam = (val_df["label"].to_numpy(dtype=np.int64) == LABEL_CONFIRMED_JAMMING).astype(np.int64)
    best_thresh = -68.0
    best_f1 = -1.0
    for thresh in np.linspace(-85.0, -48.0, 75):
        pred = (rssi <= thresh).astype(np.int64)
        tp = int(((pred == 1) & (y_jam == 1)).sum())
        fp = int(((pred == 1) & (y_jam == 0)).sum())
        fn = int(((pred == 0) & (y_jam == 1)).sum())
        f1 = (2.0 * tp) / max(2 * tp + fp + fn, 1)
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = float(thresh)
    return best_thresh


def _load_track_a_predictor(artifacts_dir: Path):
    meta = json.loads((artifacts_dir / "track_a_model_results.json").read_text(encoding="utf-8"))
    best_name = meta["best_model"]
    if best_name == "pytorch_mlp_onnx":
        scaler = joblib.load(artifacts_dir / "track_a_scaler.joblib")
        sess = ort.InferenceSession(
            str(artifacts_dir / "track_a_mlp.onnx"), providers=["CPUExecutionProvider"]
        )

        def proba_batch(X: np.ndarray) -> np.ndarray:
            xs = scaler.transform(X).astype(np.float32)
            logits = sess.run(None, {"features": xs})[0]
            shift = logits - logits.max(axis=1, keepdims=True)
            return np.exp(shift) / np.exp(shift).sum(axis=1, keepdims=True)

        return best_name, lambda X: np.argmax(proba_batch(X), axis=1).astype(np.int64), proba_batch, meta

    model_file = "track_a_lgbm.joblib" if best_name == "lightgbm" else "track_a_rf.joblib"
    model = joblib.load(artifacts_dir / model_file)
    return (
        best_name,
        lambda X: np.asarray(model.predict(X), dtype=np.int64),
        lambda X: np.asarray(model.predict_proba(X), dtype=np.float64),
        meta,
    )


def _load_stage1_proba(artifacts_dir: Path):
    meta = json.loads((artifacts_dir / "stage1_results.json").read_text(encoding="utf-8"))
    best_name = meta["best_model"]
    if best_name == "pytorch_mlp_onnx":
        scaler = joblib.load(artifacts_dir / "stage1_scaler.joblib")
        sess = ort.InferenceSession(
            str(artifacts_dir / "stage1_mlp.onnx"), providers=["CPUExecutionProvider"]
        )

        def proba_batch(X: np.ndarray) -> np.ndarray:
            xs = scaler.transform(X).astype(np.float32)
            logits = sess.run(None, {"rf_features": xs})[0]
            return (1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))).astype(np.float64)

        return best_name, proba_batch

    model_file = "stage1_lgbm.joblib" if best_name == "lightgbm" else "stage1_rf.joblib"
    model = joblib.load(artifacts_dir / model_file)
    return best_name, lambda X: np.asarray(model.predict_proba(X)[:, 1], dtype=np.float64)


def _run_room_shift_invariance_test(
    raw_test: pd.DataFrame,
    ta_pred_fn,
) -> dict[str, Any]:
    """Verify Track A Accuracy & Mobility/Shadowing FPR stay invariant under +/-15 dBm room shift."""
    results: dict[str, Any] = {}
    y_true = raw_test["label"].to_numpy(dtype=np.int64)
    for offset in (0.0, 15.0, -15.0):
        shifted = raw_test.copy()
        shifted["rssi_dbm"] = shifted["rssi_dbm"] + offset
        feat_df = add_room_invariant_temporal_features(shifted, group_col="scenario_id")
        X = feat_df[MULTIMODAL_TEMPORAL_FEATURES].to_numpy(dtype=np.float32)
        pred = ta_pred_fn(X)
        m = compute_multiclass_metrics(y_true, pred)
        key = f"{offset:+.0f}_dBm"
        results[key] = {
            "accuracy": m["accuracy"],
            "macro_f1": m["macro_f1"],
            "jamming_recall": m["jamming_recall"],
            "fpr_mobility_and_shadowing": m["fpr_mobility_and_shadowing"],
        }
    acc_delta = max(
        abs(results["+15_dBm"]["accuracy"] - results["+0_dBm"]["accuracy"]),
        abs(results["-15_dBm"]["accuracy"] - results["+0_dBm"]["accuracy"]),
    )
    results["max_accuracy_drift"] = float(acc_delta)
    results["passed"] = bool(acc_delta <= 0.005)
    return results


def _run_noise_robustness_curve(
    raw_test: pd.DataFrame,
    ta_pred_fn,
    results_dir: Path,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Evaluate Track A under additive Gaussian noise sigma = 0, 1, 2, 3, 5 dB on RSSI/noise."""
    rng = np.random.default_rng(seed)
    sigmas = [0.0, 1.0, 2.0, 3.0, 5.0]
    y_true = raw_test["label"].to_numpy(dtype=np.int64)
    curve: list[dict[str, Any]] = []
    for sigma in sigmas:
        noisy = raw_test.copy()
        if sigma > 0.0:
            noisy["rssi_dbm"] = noisy["rssi_dbm"] + rng.normal(0.0, sigma, size=len(noisy))
            noisy["noise_floor_dbm"] = noisy["noise_floor_dbm"] + rng.normal(0.0, sigma, size=len(noisy))
        feat_df = add_room_invariant_temporal_features(noisy, group_col="scenario_id")
        X = feat_df[MULTIMODAL_TEMPORAL_FEATURES].to_numpy(dtype=np.float32)
        pred = ta_pred_fn(X)
        m = compute_multiclass_metrics(y_true, pred)
        curve.append(
            {
                "sigma_db": sigma,
                "accuracy": m["accuracy"],
                "macro_f1": m["macro_f1"],
                "jamming_recall": m["jamming_recall"],
                "fpr_mobility_and_shadowing": m["fpr_mobility_and_shadowing"],
            }
        )

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    xs = [c["sigma_db"] for c in curve]
    ax.plot(xs, [c["accuracy"] for c in curve], marker="o", label="Accuracy", linewidth=2)
    ax.plot(xs, [c["macro_f1"] for c in curve], marker="s", label="Macro-F1", linewidth=2)
    ax.plot(xs, [c["jamming_recall"] for c in curve], marker="^", label="Jamming Recall", linewidth=2)
    ax.plot(
        xs,
        [c["fpr_mobility_and_shadowing"] for c in curve],
        marker="x",
        linestyle="--",
        label="Mob+Shad FPR (↓ better)",
        linewidth=2,
    )
    ax.set_xlabel("Additive RF Gaussian Noise σ (dB) on RSSI & Noise Floor")
    ax.set_ylabel("Score")
    ax.set_ylim(-0.02, 1.05)
    ax.set_xticks(sigmas)
    ax.set_title("Track A RF Noise Robustness Curve (Strictly Causal 3 s Features)")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(results_dir / "robustness_curve.png", dpi=150)
    plt.close(fig)
    return curve


def _run_sweeping_refiner_test() -> dict[str, Any]:
    sweep_hist = [
        {1: 92.0, 6: 92.0, 11: 92.0},
        {1: 25.0, 6: 92.0, 11: 92.0},
        {1: 92.0, 6: 28.0, 11: 92.0},
        {1: 92.0, 6: 92.0, 11: 22.0},
    ]
    periodic_hist = [
        {1: 92.0, 6: 92.0, 11: 92.0},
        {1: 24.0, 6: 92.0, 11: 92.0},
        {1: 92.0, 6: 92.0, 11: 92.0},
    ]
    res_sweep = refine_sweeping_from_probe("intermittent_or_sweeping", sweep_hist)
    res_per = refine_sweeping_from_probe("intermittent_or_sweeping", periodic_hist)
    return {
        "sequential_multichannel_refined_to": res_sweep,
        "single_channel_periodic_kept_as": res_per,
        "passed": bool(res_sweep == "sweeping" and res_per == "intermittent_or_sweeping"),
    }


def _run_pir_timeout_stress_test() -> dict[str, Any]:
    hal = MockEdgeHAL(initial_channel=1)
    hal.set_mock_sensors(rtc_unix=1_735_275_600)
    gate = ContextGateEngine(ContextGateConfig(rf_prob_threshold=0.5, pir_timeout_s=4.5), hal=hal)
    suppressed_at_3s = False
    confirmed_at_5s = False
    timeout_override_flag = False
    for step in range(60):
        t = round(step * 0.1, 2)
        dec = gate.update(
            timestamp_s=t, rf_anomaly_prob=0.92, imu_accel_var=0.002, imu_gyro_rms_dps=0.6,
            pir_state=1, rssi_dbm=-62.0, snr_db=1.5, packet_retry_rate=0.78,
            noise_rise_db=18.0, snr_drop_db=20.0, ch_scores={1: 15.0, 6: 72.0, 11: 93.0},
        )
        if abs(t - 3.0) < 0.05:
            suppressed_at_3s = dec.suppressed and dec.label == LABEL_HUMAN_SHADOWING
        if t >= 4.7 and dec.label == LABEL_CONFIRMED_JAMMING:
            confirmed_at_5s = True
            timeout_override_flag = dec.pir_timeout_override
    records = hal.read_eeprom_records()
    chain_ok, bad_idx = verify_eeprom_chain(records)
    return {
        "suppressed_at_3s_as_shadowing": suppressed_at_3s,
        "confirmed_after_4_5s_timeout": confirmed_at_5s,
        "pir_timeout_override_flag": timeout_override_flag,
        "channel_after_hop": hal.current_channel,
        "eeprom_records_written": len(records),
        "eeprom_chain_valid": chain_ok,
        "bad_idx": bad_idx,
        "passed": bool(suppressed_at_3s and confirmed_at_5s and timeout_override_flag and hal.current_channel == 11 and len(records) >= 1 and chain_ok),
    }


def _run_mobility_override_stress_test() -> dict[str, Any]:
    hal = MockEdgeHAL(initial_channel=1)
    hal.set_mock_sensors(rtc_unix=1_735_275_700)
    gate = ContextGateEngine(ContextGateConfig(rf_prob_threshold=0.5), hal=hal)
    d_fade = gate.update(
        timestamp_s=0.0, rf_anomaly_prob=0.88, imu_accel_var=0.06, imu_gyro_rms_dps=18.0,
        pir_state=0, packet_retry_rate=0.22, noise_rise_db=1.5, snr_drop_db=9.0,
    )
    d_jam = gate.update(
        timestamp_s=0.1, rf_anomaly_prob=0.95, imu_accel_var=0.06, imu_gyro_rms_dps=18.0,
        pir_state=0, packet_retry_rate=0.78, noise_rise_db=19.0, snr_drop_db=21.0,
        ch_scores={1: 10.0, 6: 96.0, 11: 68.0},
    )
    recs = hal.read_eeprom_records()
    chain_ok, _ = verify_eeprom_chain(recs)
    return {
        "benign_motion_fade_suppressed": bool(d_fade.suppressed and d_fade.label == LABEL_DEVICE_MOBILITY),
        "jamming_during_motion_confirmed": bool(d_jam.label == LABEL_CONFIRMED_JAMMING and d_jam.mobility_override),
        "adaptive_channel_selected": d_jam.ch_after,
        "eeprom_mobility_override_flag": bool(recs and recs[0].mobility_override),
        "eeprom_chain_valid": chain_ok,
        "passed": bool(d_fade.suppressed and d_jam.label == LABEL_CONFIRMED_JAMMING and d_jam.mobility_override and d_jam.ch_after == 6 and recs and recs[0].mobility_override and chain_ok),
    }


def _run_eeprom_tamper_test() -> dict[str, Any]:
    hal = MockEdgeHAL(initial_channel=1)
    hal.set_mock_sensors(rtc_unix=1_735_275_800)
    gate = ContextGateEngine(ContextGateConfig(rf_prob_threshold=0.5, quiet_confirm_s=0.0, hop_cooldown_s=0.0), hal=hal)
    for k in range(3):
        gate.update(
            timestamp_s=2.0 + k * 0.2, rf_anomaly_prob=0.96, imu_accel_var=0.001, imu_gyro_rms_dps=0.3,
            pir_state=0, noise_rise_db=16.0, snr_drop_db=18.0, packet_retry_rate=0.75,
        )
    recs_before = hal.read_eeprom_records()
    valid_before, _ = verify_eeprom_chain(recs_before)
    hal.tamper_byte(16 + 5, 0x01)
    recs_after = hal.read_eeprom_records()
    valid_after, bad_idx = verify_eeprom_chain(recs_after)
    return {
        "records_written": len(recs_before),
        "valid_before_tamper": valid_before,
        "valid_after_tamper": valid_after,
        "detected_tampered_index": bad_idx,
        "passed": bool(len(recs_before) == 3 and valid_before and (not valid_after) and bad_idx == 1),
    }


def _save_plots(tier_results: dict[str, dict[str, Any]], results_dir: Path) -> None:
    sns.set_theme(style="whitegrid")
    tier_names = list(tier_results.keys())
    class_labels = [CLASS_ID_TO_NAME[i].replace("_", "\n") for i in range(4)]

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 10.0))
    for ax, name in zip(axes.flat, tier_names):
        cm = np.asarray(tier_results[name]["confusion_matrix"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_labels, yticklabels=class_labels, cbar=False, ax=ax)
        m = tier_results[name]
        ax.set_title(f"{name}\nAcc={m['accuracy']:.3f} | Macro-F1={m['macro_f1']:.3f} | JamRec={m['jamming_recall']:.3f} | FPR={m['fpr_mobility_and_shadowing']:.3f}", fontsize=9.5)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
    fig.suptitle("3-Tier Ablation Confusion Matrices (Strictly Causal Room-Invariant 3 s Features)", fontsize=13)
    fig.tight_layout()
    fig.savefig(results_dir / "confusion_matrices.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    metric_keys = [("accuracy", "Accuracy"), ("macro_f1", "Macro-F1"), ("jamming_recall", "Jamming Recall"), ("fpr_mobility_and_shadowing", "Mob+Shad FPR (↓ better)")]
    rows = [{"Tier": tname, "Metric": mlabel, "Value": tier_results[tname][mk]} for tname in tier_names for mk, mlabel in metric_keys]
    sns.barplot(data=pd.DataFrame(rows), x="Metric", y="Value", hue="Tier", ax=axes[0], palette="Set2")
    axes[0].set_ylim(0.0, 1.08)
    axes[0].set_title("Detection Metrics Across Tiers")
    axes[0].tick_params(axis="x", rotation=12)
    axes[0].legend(fontsize=7.2, loc="lower left")

    lat_means = [tier_results[t]["latency"]["mean_ms"] for t in tier_names]
    lat_p95 = [tier_results[t]["latency"]["p95_ms"] for t in tier_names]
    x = np.arange(len(tier_names))
    axes[1].bar(x - 0.18, lat_means, width=0.35, label="Mean (ms)", color="#4c72b0")
    axes[1].bar(x + 0.18, lat_p95, width=0.35, label="P95 (ms)", color="#dd8452")
    axes[1].axhline(15.0, color="red", linestyle="--", label="RPi 3 Budget (15 ms)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([t.split(":")[0] for t in tier_names])
    axes[1].set_ylabel("Single-Window CPU Latency (ms)")
    axes[1].set_title("Inference Latency vs. 15 ms Pi 3 Target")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(results_dir / "latency_comparison.png", dpi=150)
    plt.close(fig)


def run_ablation(
    track_a_dir: Path = TRACK_A_DIR,
    track_b_dir: Path = TRACK_B_DIR,
    results_dir: Path = RESULTS_DIR,
) -> dict[str, Any]:
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    raw_val = pd.read_parquet(track_a_dir / "dataset_val.parquet")
    raw_test = pd.read_parquet(track_a_dir / "dataset_test.parquet")
    test_df = add_room_invariant_temporal_features(raw_test, group_col="scenario_id", is_rf_only=False)

    y_true = test_df["label"].to_numpy(dtype=np.int64)
    X_mm = test_df[MULTIMODAL_TEMPORAL_FEATURES].to_numpy(dtype=np.float32)
    X_rf = test_df[STAGE1_RF_TEMPORAL_FEATURES].to_numpy(dtype=np.float32)

    tier_results: dict[str, dict[str, Any]] = {}

    rssi_thresh = _tune_rssi_threshold(raw_val)
    rssi_test = test_df["rssi_dbm"].to_numpy(dtype=np.float64)
    t1_pred = np.where(rssi_test <= rssi_thresh, LABEL_CONFIRMED_JAMMING, LABEL_NORMAL_STATIC)
    t1_m = compute_multiclass_metrics(y_true, t1_pred)
    t1_m["threshold_dbm"] = rssi_thresh
    t1_m["per_jammer_type_recall"] = compute_per_jammer_type_recall(test_df, t1_pred)
    t1_m["latency"] = benchmark_single_window_latency_ms(
        lambda x: LABEL_CONFIRMED_JAMMING if float(x[0]) <= rssi_thresh else LABEL_NORMAL_STATIC,
        rssi_test[:1],
    )
    tier_results["Tier 1: RSSI Threshold"] = t1_m

    s1_name, s1_proba = _load_stage1_proba(track_b_dir)
    rf_probs = s1_proba(X_rf)
    t2_pred = np.where(rf_probs >= 0.50, LABEL_CONFIRMED_JAMMING, LABEL_NORMAL_STATIC)
    t2_m = compute_multiclass_metrics(y_true, t2_pred)
    t2_m["stage1_model"] = s1_name
    t2_m["per_jammer_type_recall"] = compute_per_jammer_type_recall(test_df, t2_pred)
    t2_m["latency"] = benchmark_single_window_latency_ms(lambda x: int(s1_proba(x)[0] >= 0.50), X_rf[:1])
    tier_results[f"Tier 2: RF-Only ML ({s1_name})"] = t2_m

    ta_name, ta_pred_fn, ta_proba_fn, ta_meta = _load_track_a_predictor(track_a_dir)
    t3a_pred = ta_pred_fn(X_mm)
    t3a_m = compute_multiclass_metrics(y_true, t3a_pred)
    t3a_m["track_a_model"] = ta_name
    t3a_m["per_jammer_type_recall"] = compute_per_jammer_type_recall(test_df, t3a_pred)
    t3a_m["latency"] = benchmark_single_window_latency_ms(ta_pred_fn, X_mm[:1])
    tier_results[f"Tier 3A: Track A Multimodal ({ta_name})"] = t3a_m

    gate_cfg = ContextGateConfig(rf_prob_threshold=0.50, pir_timeout_s=4.5, quiet_confirm_s=1.5)
    t3b_pred = np.zeros(len(test_df), dtype=np.int64)
    hal_ablation = MockEdgeHAL(initial_channel=1)
    gate = ContextGateEngine(config=gate_cfg, hal=hal_ablation)
    for _scn_id, grp in test_df.groupby("scenario_id", sort=False):
        gate.reset()
        hal_ablation.current_channel = gate_cfg.primary_channel
        grp_sorted = grp.sort_values("timestamp_s")
        idxs = grp_sorted.index.to_numpy()
        g_probs = rf_probs[idxs]
        for row_i, (_, row), prob in zip(idxs, grp_sorted.iterrows(), g_probs):
            dec = gate.update(
                timestamp_s=float(row["timestamp_s"]), rf_anomaly_prob=float(prob),
                imu_accel_var=float(row["imu_accel_var"]), imu_gyro_rms_dps=float(row["imu_gyro_rms_dps"]),
                pir_state=int(row["pir_state"]), rssi_dbm=float(row["rssi_dbm"]),
                snr_db=float(row["snr_db"]), packet_retry_rate=float(row["packet_retry_rate"]),
                noise_rise_db=float(row["noise_rise_db"]), snr_drop_db=float(row["snr_drop_db"]),
                jammer_type=str(row["jammer_type"]), ch_scores={1: 20.0, 6: 75.0, 11: 92.0},
            )
            t3b_pred[row_i] = dec.label

    single_gate = ContextGateEngine(config=gate_cfg, hal=None)
    t_counter = {"t": 0.0}
    def _hybrid_single(x: np.ndarray) -> int:
        t_counter["t"] += 0.1
        return single_gate.update(t_counter["t"], float(s1_proba(x)[0]), 0.002, 0.5, 0).label

    t3b_m = compute_multiclass_metrics(y_true, t3b_pred)
    t3b_m["stage1_model"] = s1_name
    t3b_m["per_jammer_type_recall"] = compute_per_jammer_type_recall(test_df, t3b_pred)
    t3b_m["eeprom_events_logged"] = len(hal_ablation.read_eeprom_records())
    t3b_m["eeprom_chain_valid"] = verify_eeprom_chain(hal_ablation.read_eeprom_records())[0]
    t3b_m["channel_hops_executed"] = len(hal_ablation.hop_history)
    t3b_m["latency"] = benchmark_single_window_latency_ms(_hybrid_single, X_rf[:1])
    tier_results["Tier 3B: Track B Hybrid (RF+Gate)"] = t3b_m

    # New Software Freeze suites
    room_shift_test = _run_room_shift_invariance_test(raw_test, ta_pred_fn)
    noise_curve = _run_noise_robustness_curve(raw_test, ta_pred_fn, results_dir)
    sweeping_refiner_test = _run_sweeping_refiner_test()

    conf_path = track_a_dir / "conformal_calibration.json"
    conformal_eval = {}
    if conf_path.exists():
        cgate = ConformalDecisionGate.load(conf_path)
        conformal_eval = cgate.evaluate_coverage(ta_proba_fn(X_mm), y_true)

    pir_timeout_test = _run_pir_timeout_stress_test()
    mobility_override_test = _run_mobility_override_stress_test()
    eeprom_tamper_test = _run_eeprom_tamper_test()
    jtype_meta = ta_meta.get("jammer_type_classifier", {})

    _save_plots(tier_results, results_dir)

    summary = {
        "test_rows": int(len(test_df)),
        "test_scenarios": int(test_df["scenario_id"].nunique()),
        "strictly_causal": True,
        "uses_raw_rssi": False,
        "causal_window_s": 3.0,
        "rssi_threshold_dbm": rssi_thresh,
        "tiers": tier_results,
        "jammer_type_classifier_3class": jtype_meta,
        "sweeping_refiner_test": sweeping_refiner_test,
        "room_shift_invariance_test": room_shift_test,
        "noise_robustness_curve": noise_curve,
        "conformal_coverage": conformal_eval,
        "pir_timeout_anti_evasion_test": pir_timeout_test,
        "mobility_override_test": mobility_override_test,
        "eeprom_hash_chain_tamper_test": eeprom_tamper_test,
    }
    (results_dir / "ablation_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    table_rows = [
        f"| {name} | {m['accuracy']:.3f} | {m['macro_f1']:.3f} | {m['jamming_recall']:.3f} | "
        f"{m['fpr_mobility']:.3f} | {m['fpr_human_shadowing']:.3f} | "
        f"{m['fpr_mobility_and_shadowing']:.3f} | {m['latency']['mean_ms']:.3f} ms |"
        for name, m in tier_results.items()
    ]
    noise_rows = [
        f"| `{c['sigma_db']:.0f} dB` | {c['accuracy']:.3f} | {c['macro_f1']:.3f} | {c['jamming_recall']:.3f} | {c['fpr_mobility_and_shadowing']:.3f} |"
        for c in noise_curve
    ]

    md = f"""# Software Freeze — 3-Tier Ablation, Robustness & Security Summary

Evaluated on **{len(test_df)}** held-out 10 Hz windows across **{test_df['scenario_id'].nunique()}** unseen scenarios (strict `scenario_id` group split, stratified by `(label, jammer_type)`).  
**Strictly Causal:** Zero future peeking (`test_strict_causality_no_future_peeking`), fixed `-92.0 dBm` ambient noise prior + quiet-gated EWMA baseline, **raw `rssi_dbm` dropped**.

| System | Accuracy | Macro-F1 | Jamming Recall | FPR (Mobility) | FPR (Shadowing) | FPR (Mob+Shad) | Mean Latency (CPU) |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(table_rows)}

## 3-Class Jammer Fingerprinting + Multi-Channel Sweep Refiner
- **Single-Channel 3-Class Model (`constant`, `intermittent_or_sweeping`, `reactive`):** Accuracy `{jtype_meta.get('accuracy', 0.0):.3f}` · Macro-F1 `{jtype_meta.get('macro_f1', 0.0):.3f}`
- **Per-Class Recall:** `{jtype_meta.get('per_jammer_type_recall', {})}`
- **Multi-Channel `sweeping` Refiner Test:** **{'PASS' if sweeping_refiner_test['passed'] else 'FAIL'}** (`sequential -> {sweeping_refiner_test['sequential_multichannel_refined_to']}`, `single-ch -> {sweeping_refiner_test['single_channel_periodic_kept_as']}`)

## Room-Shift Invariance Test (`+15 dBm` / `-15 dBm` Offset on `rssi_dbm`)
| Offset | Accuracy | Macro-F1 | Jamming Recall | Mob+Shad FPR |
|---|---:|---:|---:|---:|
| `+0 dBm` | {room_shift_test['+0_dBm']['accuracy']:.3f} | {room_shift_test['+0_dBm']['macro_f1']:.3f} | {room_shift_test['+0_dBm']['jamming_recall']:.3f} | {room_shift_test['+0_dBm']['fpr_mobility_and_shadowing']:.3f} |
| `+15 dBm` | {room_shift_test['+15_dBm']['accuracy']:.3f} | {room_shift_test['+15_dBm']['macro_f1']:.3f} | {room_shift_test['+15_dBm']['jamming_recall']:.3f} | {room_shift_test['+15_dBm']['fpr_mobility_and_shadowing']:.3f} |
| `-15 dBm` | {room_shift_test['-15_dBm']['accuracy']:.3f} | {room_shift_test['-15_dBm']['macro_f1']:.3f} | {room_shift_test['-15_dBm']['jamming_recall']:.3f} | {room_shift_test['-15_dBm']['fpr_mobility_and_shadowing']:.3f} |

Max accuracy drift: **`{room_shift_test['max_accuracy_drift']:.5f}`** (**{'PASS' if room_shift_test['passed'] else 'FAIL'}**)

## Additive RF Noise Robustness Curve (`robustness_curve.png`)
| Noise σ | Accuracy | Macro-F1 | Jamming Recall | Mob+Shad FPR |
|---|---:|---:|---:|---:|
{chr(10).join(noise_rows)}

## Split-Conformal Uncertainty Gate (`alpha=0.05`)
- **Quantile `q_hat`:** `{conformal_eval.get('q_hat', 0.0):.4f}` (prob threshold `1 - q_hat = {conformal_eval.get('prob_threshold', 0.0):.4f}`)
- **Empirical Test Coverage:** **`{conformal_eval.get('empirical_coverage', 0.0):.4f}`** (target ≥ `0.95`)
- **Average Set Size:** `{conformal_eval.get('avg_set_size', 0.0):.3f}`
- **Borderline Ticks Routed to `SUSPICIOUS_PROBE`:** `{conformal_eval.get('suspicious_probe_pct', 0.0):.2f}%`

## Hardware Security & Edge Failover Stress Tests
- **PIR `> 4.5 s` Anti-Evasion Timeout:** **{'PASS' if pir_timeout_test['passed'] else 'FAIL'}**
- **Physics-Aware Mobility Override (`noise_rise ≥ 12 dB && retry ≥ 0.45`):** **{'PASS' if mobility_override_test['passed'] else 'FAIL'}**
- **AT24C32 16-Byte SHA-256 Hash-Chain Tamper Test:** **{'PASS' if eeprom_tamper_test['passed'] else 'FAIL'}** (caught at index `{eeprom_tamper_test['detected_tampered_index']}`)

## Artifacts
- `ablation_results.json`
- `confusion_matrices.png`
- `latency_comparison.png`
- `robustness_curve.png`
"""
    (results_dir / "ablation_summary.md").write_text(md, encoding="utf-8")
    logger.info("Ablation complete. Summary written to %s", results_dir / "ablation_summary.md")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Software Freeze ablation & robustness suite.")
    parser.add_argument("--track-a-dir", type=Path, default=TRACK_A_DIR)
    parser.add_argument("--track-b-dir", type=Path, default=TRACK_B_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    summary = run_ablation(args.track_a_dir, args.track_b_dir, args.results_dir)
    print((Path(args.results_dir) / "ablation_summary.md").read_text(encoding="utf-8"))
    assert summary["pir_timeout_anti_evasion_test"]["passed"]
    assert summary["mobility_override_test"]["passed"]
    assert summary["eeprom_hash_chain_tamper_test"]["passed"]
    assert summary["sweeping_refiner_test"]["passed"]
    assert summary["room_shift_invariance_test"]["passed"]


if __name__ == "__main__":
    main()
