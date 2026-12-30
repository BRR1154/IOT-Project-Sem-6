"""NVIDIA NeMo Data Designer orchestration & physics-validation pipeline for Track A.

Workflow:
    1. Build a declarative `DataDesignerConfigBuilder` schema using statistical
       `SamplerColumnConfig` columns for room geometry, baseline RSSI (-72 to -45 dBm),
       noise floor, walking speed, human shadowing depth, PIR hold time, and JSR
       (-5 to +15 dB) across all 4 operational classes.
    2. Chain into the Sionna RT physics simulator (`sionna_rf_sim.py`) via a
       `@dd.custom_column_generator` column that generates synchronized 10 Hz
       RF + MPU6050 + HC-SR501 scenarios and writes per-scenario Parquet shards.
    3. Attach a `ValidationColumnConfig` (`LocalCallableValidatorParams`) implementing
       physical consistency QA checks that automatically reject impossible rows
       (e.g., Normal_Static with high IMU variance, Confirmed_Jamming with short PIR
       pulse < 4.0 s, Human_Shadowing without PIR, Device_Mobility without motion).
    4. Expand validated scenarios into a balanced, leak-free 12,000+ row dataset split
       by `scenario_id` (70% train / 15% val / 15% test) and export Parquet + CSV +
       `dataset_audit.md` + diagnostic plots.
"""

from __future__ import annotations

import argparse
import json
import logging
import tempfile
from pathlib import Path
from typing import Any, Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import data_designer.config as dd
from data_designer.interface import DataDesigner

from common.features import group_train_val_test_split
from common.schema import (
    CLASS_ID_TO_NAME,
    CLASS_NAME_TO_ID,
    LABEL_CONFIRMED_JAMMING,
    LABEL_HUMAN_SHADOWING,
    MULTIMODAL_FEATURE_COLUMNS,
    UNIFIED_SCHEMA_COLUMNS,
    validate_dataframe_schema,
    validate_physical_consistency,
)
from track_a_synthetic.sionna_rf_sim import (
    IndoorRoomConfig,
    SIONNA_RT_AVAILABLE,
    SionnaIndoorSceneSolver,
    simulate_scenario,
)

logger = logging.getLogger(__name__)

DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"


def _make_scenario_generator(
    duration_s: float,
    engine: Literal["auto", "sionna", "analytic"],
    shard_dir: Path,
    base_seed: int,
):
    """Build an NDD custom column generator bound to a Sionna RT solver instance."""
    # Pre-initialize a single solver with caching so Sionna RT room solves are reused
    # across scenarios with matching geometry/material while remaining physically grounded.
    import threading

    solver = SionnaIndoorSceneSolver(prefer_sionna=(engine != "analytic"))
    counter = {"idx": 0}
    idx_lock = threading.Lock()

    @dd.custom_column_generator(
        required_columns=[
            "scenario_variant",
            "wall_material",
            "room_length_m",
            "room_width_m",
            "room_height_m",
            "baseline_rssi_dbm",
            "noise_floor_dbm",
            "walking_speed_mps",
            "shadow_depth_db",
            "pir_hold_s",
            "jsr_db",
            "jammer_type_raw",
            "duty_cycle",
            "imu_accel_noise_g",
            "imu_gyro_noise_dps",
            "rssi_noise_std_db",
        ]
    )
    def generate_physics_scenario(row: dict[str, Any]) -> dict[str, Any]:
        with idx_lock:
            idx = counter["idx"]
            counter["idx"] += 1
        variant = str(row["scenario_variant"])
        if variant in {"normal_clean", "benign_pir", "desk_bump"}:
            label = 0
        elif variant == "mobility_standard":
            label = 1
        elif variant == "shadowing_standard":
            label = 2
        else:
            label = LABEL_CONFIRMED_JAMMING
        scenario_id = f"scn_{label}_{idx:04d}"
        jammer_type = str(row["jammer_type_raw"]) if label == LABEL_CONFIRMED_JAMMING else "none"

        cfg = IndoorRoomConfig(
            scenario_id=scenario_id,
            label=label,
            jammer_type=jammer_type,
            room_length_m=float(row["room_length_m"]),
            room_width_m=float(row["room_width_m"]),
            room_height_m=float(row["room_height_m"]),
            wall_material=str(row["wall_material"]),
            baseline_rssi_dbm=float(row["baseline_rssi_dbm"]),
            noise_floor_dbm=float(row["noise_floor_dbm"]),
            jsr_db=float(row["jsr_db"]),
            duty_cycle=float(row["duty_cycle"]),
            walking_speed_mps=float(row["walking_speed_mps"]),
            shadow_depth_db=float(row["shadow_depth_db"]),
            pir_hold_s=float(row["pir_hold_s"]),
            imu_accel_noise_g=float(row["imu_accel_noise_g"]),
            imu_gyro_noise_dps=float(row["imu_gyro_noise_dps"]),
            rssi_noise_std_db=float(row["rssi_noise_std_db"]),
            duration_s=duration_s,
            engine=engine,
            scenario_variant=variant,
            lead_in_s=3.0,
        )

        # Keep FULL multi-state timeline including mandatory 3.0 s quiet lead-in!
        df = simulate_scenario(cfg, solver=solver, seed=base_seed + idx * 17)

        shard_path = shard_dir / f"{scenario_id}.parquet"
        df.to_parquet(shard_path, index=False)

        row["physics_scenario"] = {
            "scenario_id": scenario_id,
            "scenario_variant": variant,
            "shard_path": str(shard_path),
            "engine_used": solver.last_engine_used,
            "n_rows": int(len(df)),
            "label": int(label),
            "jammer_type": jammer_type,
            "mean_snr_db": round(float(df["snr_db"].mean()), 3),
            "mean_pdr": round(float(df["pdr"].mean()), 4),
            "mean_imu_var": round(float(df["imu_accel_var"].mean()), 6),
            "max_imu_var": round(float(df["imu_accel_var"].max()), 6),
            "pir_duty": round(float(df["pir_state"].mean()), 4),
        }
        return row

    return generate_physics_scenario


def _ndd_physics_validator(df: pd.DataFrame) -> pd.DataFrame:
    """NeMo Data Designer LocalCallableValidator checking each generated shard."""
    is_valid_list: list[bool] = []
    rejected_rows_list: list[int] = []
    reason_list: list[str] = []

    for payload in df["physics_scenario"]:
        if isinstance(payload, str):
            payload = json.loads(payload)
        shard_path = Path(payload["shard_path"])
        if not shard_path.exists():
            is_valid_list.append(False)
            rejected_rows_list.append(0)
            reason_list.append("missing_shard")
            continue
        shard_df = pd.read_parquet(shard_path)
        schema_ok, schema_errs = validate_dataframe_schema(shard_df)
        if not schema_ok:
            is_valid_list.append(False)
            rejected_rows_list.append(len(shard_df))
            reason_list.append(";".join(schema_errs))
            continue
        row_checks = validate_physical_consistency(shard_df, allow_compound=True)
        n_bad = int((~row_checks["is_valid"]).sum())
        valid_frac = 1.0 - (n_bad / max(len(shard_df), 1))
        is_valid_list.append(valid_frac >= 0.80)
        rejected_rows_list.append(n_bad)
        bad_reasons = sorted(set(r for r in row_checks["violation_reason"] if r))
        reason_list.append(",".join(bad_reasons[:3]))

    return pd.DataFrame(
        {
            "is_valid": is_valid_list,
            "rejected_rows": rejected_rows_list,
            "reason": reason_list,
        },
        index=df.index,
    )


def build_ndd_config(
    duration_s: float,
    engine: Literal["auto", "sionna", "analytic"],
    shard_dir: Path,
    seed: int = 42,
) -> dd.DataDesignerConfigBuilder:
    """Construct the declarative NVIDIA NeMo Data Designer configuration."""
    builder = dd.DataDesignerConfigBuilder()

    # Realistic multi-state scenario variants including hard negatives & compound attacks
    builder.add_column(
        dd.SamplerColumnConfig(
            name="scenario_variant",
            sampler_type=dd.SamplerType.CATEGORY,
            params=dd.CategorySamplerParams(
                values=[
                    "normal_clean",
                    "benign_pir",
                    "desk_bump",
                    "mobility_standard",
                    "shadowing_standard",
                    "jamming_standard",
                    "jamming_pir_evasion",
                    "jamming_mobility_compound",
                    "jamming_low_jsr_stealth",
                ],
                weights=[0.06, 0.10, 0.10, 0.16, 0.26, 0.10, 0.08, 0.07, 0.07],
            ),
        )
    )
    builder.add_column(
        dd.SamplerColumnConfig(
            name="wall_material",
            sampler_type=dd.SamplerType.CATEGORY,
            params=dd.CategorySamplerParams(
                values=["concrete", "plasterboard", "wood", "brick"],
                weights=[0.35, 0.30, 0.20, 0.15],
            ),
        )
    )
    builder.add_column(
        dd.SamplerColumnConfig(
            name="room_length_m",
            sampler_type=dd.SamplerType.UNIFORM,
            params=dd.UniformSamplerParams(low=4.5, high=10.0, decimal_places=2),
        )
    )
    builder.add_column(
        dd.SamplerColumnConfig(
            name="room_width_m",
            sampler_type=dd.SamplerType.UNIFORM,
            params=dd.UniformSamplerParams(low=4.0, high=8.0, decimal_places=2),
        )
    )
    builder.add_column(
        dd.SamplerColumnConfig(
            name="room_height_m",
            sampler_type=dd.SamplerType.UNIFORM,
            params=dd.UniformSamplerParams(low=2.6, high=3.6, decimal_places=2),
        )
    )
    # Diverse baseline RSSI (-72 to -45 dBm) prevents overfitting to one room!
    builder.add_column(
        dd.SamplerColumnConfig(
            name="baseline_rssi_dbm",
            sampler_type=dd.SamplerType.UNIFORM,
            params=dd.UniformSamplerParams(low=-72.0, high=-45.0, decimal_places=2),
        )
    )
    builder.add_column(
        dd.SamplerColumnConfig(
            name="noise_floor_dbm",
            sampler_type=dd.SamplerType.UNIFORM,
            params=dd.UniformSamplerParams(low=-96.0, high=-88.0, decimal_places=2),
        )
    )
    builder.add_column(
        dd.SamplerColumnConfig(
            name="walking_speed_mps",
            sampler_type=dd.SamplerType.UNIFORM,
            params=dd.UniformSamplerParams(low=0.4, high=1.6, decimal_places=2),
        )
    )
    builder.add_column(
        dd.SamplerColumnConfig(
            name="shadow_depth_db",
            sampler_type=dd.SamplerType.UNIFORM,
            params=dd.UniformSamplerParams(low=6.0, high=15.0, decimal_places=2),
        )
    )
    builder.add_column(
        dd.SamplerColumnConfig(
            name="pir_hold_s",
            sampler_type=dd.SamplerType.UNIFORM,
            params=dd.UniformSamplerParams(low=2.0, high=4.0, decimal_places=2),
        )
    )
    builder.add_column(
        dd.SamplerColumnConfig(
            name="jsr_db",
            sampler_type=dd.SamplerType.UNIFORM,
            params=dd.UniformSamplerParams(low=-5.0, high=15.0, decimal_places=2),
        )
    )
    builder.add_column(
        dd.SamplerColumnConfig(
            name="jammer_type_raw",
            sampler_type=dd.SamplerType.CATEGORY,
            params=dd.CategorySamplerParams(
                values=["constant", "periodic", "reactive", "sweeping"],
                weights=[0.25, 0.25, 0.25, 0.25],
            ),
        )
    )
    builder.add_column(
        dd.SamplerColumnConfig(
            name="duty_cycle",
            sampler_type=dd.SamplerType.UNIFORM,
            params=dd.UniformSamplerParams(low=0.30, high=0.60, decimal_places=2),
        )
    )
    builder.add_column(
        dd.SamplerColumnConfig(
            name="imu_accel_noise_g",
            sampler_type=dd.SamplerType.UNIFORM,
            params=dd.UniformSamplerParams(low=0.008, high=0.025, decimal_places=4),
        )
    )
    builder.add_column(
        dd.SamplerColumnConfig(
            name="imu_gyro_noise_dps",
            sampler_type=dd.SamplerType.UNIFORM,
            params=dd.UniformSamplerParams(low=0.4, high=1.4, decimal_places=3),
        )
    )
    builder.add_column(
        dd.SamplerColumnConfig(
            name="rssi_noise_std_db",
            sampler_type=dd.SamplerType.UNIFORM,
            params=dd.UniformSamplerParams(low=0.4, high=1.2, decimal_places=3),
        )
    )

    gen_fn = _make_scenario_generator(
        duration_s=duration_s,
        engine=engine,
        shard_dir=shard_dir,
        base_seed=seed,
    )
    builder.add_column(
        dd.CustomColumnConfig(
            name="physics_scenario",
            generator_function=gen_fn,
            storage_encoding="json",
        )
    )
    builder.add_column(
        dd.ValidationColumnConfig(
            name="physics_qa",
            target_columns=["physics_scenario"],
            validator_type=dd.ValidatorType.LOCAL_CALLABLE,
            validator_params=dd.LocalCallableValidatorParams(
                validation_function=_ndd_physics_validator
            ),
            batch_size=32,
        )
    )
    return builder


def _generate_plots_and_audit(
    full_df: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    stats: dict[str, Any],
    artifacts_dir: Path,
) -> None:
    """Emit dataset_audit.md, class distribution, correlation matrix, and timeline plots."""
    sns.set_theme(style="whitegrid")

    # 1. Class distribution plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    counts = full_df["label"].map(CLASS_ID_TO_NAME).value_counts()
    counts = counts.reindex([CLASS_ID_TO_NAME[i] for i in range(4)], fill_value=0)
    sns.barplot(x=counts.index, y=counts.values, ax=axes[0], palette="viridis", hue=counts.index, legend=False)
    axes[0].set_title("Track A Class Distribution (Validated Rows)")
    axes[0].set_ylabel("10 Hz Window Rows")
    axes[0].tick_params(axis="x", rotation=18)

    jam_counts = (
        full_df[full_df["label"] == LABEL_CONFIRMED_JAMMING]["jammer_type"]
        .value_counts()
        .reindex(["constant", "periodic", "reactive", "sweeping"], fill_value=0)
    )
    sns.barplot(x=jam_counts.index, y=jam_counts.values, ax=axes[1], palette="magma", hue=jam_counts.index, legend=False)
    axes[1].set_title("Jammer Model Breakdown (Confirmed_Jamming)")
    axes[1].set_ylabel("10 Hz Window Rows")
    fig.tight_layout()
    fig.savefig(artifacts_dir / "class_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Feature correlation heatmap
    corr_cols = MULTIMODAL_FEATURE_COLUMNS + ["label"]
    corr = full_df[corr_cols].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(10.5, 8.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax, annot_kws={"size": 7})
    ax.set_title("Track A Multimodal Feature Correlation Matrix")
    fig.tight_layout()
    fig.savefig(artifacts_dir / "feature_correlation.png", dpi=150)
    plt.close(fig)

    # 3. Sample synchronized time-series per class (RF + IMU + PIR)
    fig, axes = plt.subplots(4, 2, figsize=(12.5, 9.0), sharex="col")
    for cls_id in range(4):
        sub = full_df[full_df["label"] == cls_id]
        if sub.empty:
            continue
        scn_id = sub["scenario_id"].iloc[0]
        trace = sub[sub["scenario_id"] == scn_id].sort_values("timestamp_s")
        axes[cls_id, 0].plot(trace["timestamp_s"], trace["rssi_dbm"], label="RSSI (dBm)", color="#1f77b4")
        axes[cls_id, 0].plot(trace["timestamp_s"], trace["noise_floor_dbm"], label="Noise Floor (dBm)", color="#d62728", linestyle="--")
        axes[cls_id, 0].set_ylabel(f"{CLASS_ID_TO_NAME[cls_id]}\n(dBm)")
        if cls_id == 0:
            axes[cls_id, 0].legend(loc="best", fontsize=8)
            axes[cls_id, 0].set_title("Synchronized 2.412 GHz RF Trace")

        ax_imu = axes[cls_id, 1]
        ax_imu.plot(trace["timestamp_s"], trace["imu_accel_var"], label="IMU Accel Var (g²)", color="#2ca02c")
        ax_pir = ax_imu.twinx()
        ax_pir.step(trace["timestamp_s"], trace["pir_state"], where="post", label="PIR (0/1)", color="#ff7f0e", alpha=0.8)
        ax_pir.set_ylim(-0.1, 1.3)
        ax_pir.set_yticks([0, 1])
        ax_imu.set_ylabel("g²")
        if cls_id == 0:
            ax_imu.set_title("Coupled MPU6050 Variance & HC-SR501 PIR")
    axes[3, 0].set_xlabel("Time (s)")
    axes[3, 1].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(artifacts_dir / "sample_scenarios.png", dpi=150)
    plt.close(fig)

    # 4. Audit markdown report
    class_rows = "\n".join(
        f"| `{cid}` | `{CLASS_ID_TO_NAME[cid]}` | "
        f"{int((full_df['label'] == cid).sum())} | "
        f"{int((train_df['label'] == cid).sum())} | "
        f"{int((val_df['label'] == cid).sum())} | "
        f"{int((test_df['label'] == cid).sum())} |"
        for cid in range(4)
    )
    audit_md = f"""# Track A Dataset Audit Report

**Project:** Context-Aware Wi-Fi Jamming & RF Interference Detection on Raspberry Pi 3 (Team-14-AIM-B)  
**Generators:** NVIDIA Sionna RT (`sionna-rt` available: `{SIONNA_RT_AVAILABLE}`, active engine: `{stats['engines_used']}`) + NVIDIA NeMo Data Designer (`data-designer`)

## Summary
- **Scenarios Generated (NDD):** {stats['scenarios_total']}
- **Scenarios Passed QA Gate:** {stats['scenarios_passed']}
- **Raw 10 Hz Rows Before Physics Filtering:** {stats['raw_rows']}
- **Rows Rejected by Physics Validator:** {stats['rejected_rows']}
- **Final Clean Rows:** {len(full_df)}
- **Leak-Free Scenario Overlap Check (train/val/test):** `{stats['overlap_check_passed']}`
- **Split Sizes (70/15/15 grouped by `scenario_id`):** Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}

## Class Distribution
| Label | Class Name | Total | Train | Val | Test |
|---:|---|---:|---:|---:|---:|
{class_rows}

## Key Physical Coupling Verification
- `Device_Mobility` mean `imu_accel_var`: `{full_df.loc[full_df['label']==1, 'imu_accel_var'].mean():.5f} g²` (vs `Normal_Static`: `{full_df.loc[full_df['label']==0, 'imu_accel_var'].mean():.5f} g²`)
- `Human_Shadowing` PIR active fraction: `{full_df.loc[full_df['label']==2, 'pir_state'].mean():.3f}` (vs `Confirmed_Jamming`: `{full_df.loc[full_df['label']==3, 'pir_state'].mean():.3f}`)
- `Confirmed_Jamming` mean SNR: `{full_df.loc[full_df['label']==3, 'snr_db'].mean():.2f} dB` (vs `Normal_Static`: `{full_df.loc[full_df['label']==0, 'snr_db'].mean():.2f} dB`)
- Baseline RSSI span (room-invariance diversity): `[{full_df['rssi_dbm'].min():.1f}, {full_df['rssi_dbm'].max():.1f}] dBm`

## Diagnostic Plots
- `class_distribution.png`
- `feature_correlation.png`
- `sample_scenarios.png`
"""
    (artifacts_dir / "dataset_audit.md").write_text(audit_md, encoding="utf-8")


def run_track_a_pipeline(
    num_scenarios: int = 200,
    duration_s: float = 18.0,
    engine: Literal["auto", "sionna", "analytic"] = "auto",
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    seed: int = 42,
) -> dict[str, Any]:
    """Run the full NeMo Data Designer + Sionna RT Track A dataset pipeline."""
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="track_a_ndd_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        shard_dir = tmp_dir / "shards"
        shard_dir.mkdir(parents=True, exist_ok=True)
        ndd_artifacts = tmp_dir / "ndd_out"

        builder = build_ndd_config(
            duration_s=duration_s,
            engine=engine,
            shard_dir=shard_dir,
            seed=seed,
        )
        # Save declarative NDD config metadata for reproducibility
        (artifacts_dir / "ndd_config_summary.json").write_text(
            json.dumps(
                {
                    "num_scenarios": num_scenarios,
                    "duration_s": duration_s,
                    "lead_in_s": 3.0,
                    "engine": engine,
                    "sionna_rt_available": SIONNA_RT_AVAILABLE,
                    "seed": seed,
                    "columns": [c.name for c in builder.get_column_configs()],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        designer = DataDesigner(artifact_path=ndd_artifacts)
        logger.info(
            "Running NeMo Data Designer for %d scenarios (duration=%.1fs, engine=%s)...",
            num_scenarios,
            duration_s,
            engine,
        )
        results = designer.create(
            config_builder=builder,
            num_records=num_scenarios,
            dataset_name="track_a_scenarios",
        )
        scn_df = results.load_dataset()

        frames: list[pd.DataFrame] = []
        raw_rows = 0
        rejected_rows = 0
        scenarios_passed = 0
        engines_used: set[str] = set()
        scn_variant_map: dict[str, str] = {}

        for row in scn_df.itertuples(index=False):
            payload = row.physics_scenario
            if isinstance(payload, str):
                payload = json.loads(payload)
            qa = row.physics_qa
            if isinstance(qa, str):
                qa = json.loads(qa)
            engines_used.add(str(payload.get("engine_used", "unknown")))
            if not qa.get("is_valid", False):
                rejected_rows += int(payload.get("n_rows", 0))
                continue
            scenarios_passed += 1
            shard_df = pd.read_parquet(payload["shard_path"])
            raw_rows += len(shard_df)
            checks = validate_physical_consistency(shard_df, allow_compound=True)
            clean_df = shard_df[checks["is_valid"]].reset_index(drop=True)
            rejected_rows += len(shard_df) - len(clean_df)
            if not clean_df.empty:
                sid = str(payload["scenario_id"])
                scn_variant_map[sid] = str(payload.get("scenario_variant", "unknown"))
                frames.append(clean_df[UNIFIED_SCHEMA_COLUMNS])

    if not frames:
        raise RuntimeError("No valid scenarios survived NeMo Data Designer validation.")

    full_df = pd.concat(frames, ignore_index=True)

    # Strict schema check on final dataset
    ok, errs = validate_dataframe_schema(full_df)
    if not ok:
        raise ValueError(f"Final Track A dataset failed schema check: {errs}")

    # Leak-free 70/15/15 split grouped by scenario_id and stratified by scenario_variant
    # so EVERY split includes hard negatives, compound attacks, and low-JSR stealth jamming.
    full_df["_strata"] = full_df["scenario_id"].map(scn_variant_map).fillna("unknown")
    train_df, val_df, test_df = group_train_val_test_split(
        full_df,
        group_col="scenario_id",
        label_col="_strata",
        train_frac=0.70,
        val_frac=0.15,
        seed=seed,
    )
    variant_counts = (
        full_df.drop_duplicates("scenario_id")["_strata"].value_counts().sort_index().to_dict()
    )
    for part in (full_df, train_df, val_df, test_df):
        part.drop(columns=["_strata"], inplace=True)

    tr_s = set(train_df["scenario_id"].unique())
    va_s = set(val_df["scenario_id"].unique())
    te_s = set(test_df["scenario_id"].unique())
    overlap_ok = len(tr_s & va_s) == 0 and len(tr_s & te_s) == 0 and len(va_s & te_s) == 0
    assert overlap_ok, "Scenario leakage detected across train/val/test splits!"

    # Export Parquet + CSV
    for name, part in (
        ("full", full_df),
        ("train", train_df),
        ("val", val_df),
        ("test", test_df),
    ):
        part.to_parquet(artifacts_dir / f"dataset_{name}.parquet", index=False)
        part.to_csv(artifacts_dir / f"dataset_{name}.csv", index=False)

    stats = {
        "scenarios_total": int(len(scn_df)),
        "scenarios_passed": scenarios_passed,
        "raw_rows": raw_rows,
        "rejected_rows": rejected_rows,
        "clean_rows": int(len(full_df)),
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "overlap_check_passed": overlap_ok,
        "engines_used": sorted(engines_used),
        "scenario_variant_counts": {k: int(v) for k, v in variant_counts.items()},
        "class_counts": {
            CLASS_ID_TO_NAME[c]: int((full_df["label"] == c).sum()) for c in range(4)
        },
    }
    (artifacts_dir / "dataset_stats.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    _generate_plots_and_audit(full_df, train_df, val_df, test_df, stats, artifacts_dir)
    logger.info("Track A pipeline complete: %s", json.dumps(stats))
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Track A synthetic multimodal dataset via Sionna RT + NeMo Data Designer."
    )
    parser.add_argument("--num-scenarios", type=int, default=200)
    parser.add_argument("--duration-s", type=float, default=18.0)
    parser.add_argument(
        "--engine", choices=["auto", "sionna", "analytic"], default="auto"
    )
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    stats = run_track_a_pipeline(
        num_scenarios=args.num_scenarios,
        duration_s=args.duration_s,
        engine=args.engine,
        artifacts_dir=args.artifacts_dir,
        seed=args.seed,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
