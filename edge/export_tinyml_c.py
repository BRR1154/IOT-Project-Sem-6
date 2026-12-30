"""Export Track A LightGBM model to dependency-free C99 for Standalone ESP32.

Produces `firmware/esp32_standalone/model_lgbm.h` using `m2cgen`.
Features:
    - Exact ordered feature index comments & `MODEL_NUM_FEATURES`
    - Emits `CONFORMAL_Q_HAT` from `track_a_synthetic/artifacts/conformal_calibration.json`
      (`static constexpr double` in C++, `#define` in pure C99)
    - `--compact` trains a Flash-safe regularized LightGBM (`n_estimators=25`,
      `max_depth=4`, `num_leaves=10`, `learning_rate=0.15`) keeping compiled `.o`
      well below 180 KB while preserving >= 99.0% accuracy & 0.000 Mob+Shad FPR
    - Automatically runs `gcc -O2` parity & `.o` size check when `gcc` is installed
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
import tempfile
from pathlib import Path

import joblib
import lightgbm as lgb
import m2cgen as m2c
import numpy as np
import pandas as pd

from common.features import MULTIMODAL_TEMPORAL_FEATURES
from common.metrics import compute_multiclass_metrics

logger = logging.getLogger(__name__)
REPO_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = REPO_ROOT / "track_a_synthetic" / "artifacts"
DEFAULT_MODEL_PATH = ARTIFACTS_DIR / "track_a_lgbm.joblib"
COMPACT_MODEL_PATH = ARTIFACTS_DIR / "track_a_lgbm_compact.joblib"
DEFAULT_CONFORMAL_PATH = ARTIFACTS_DIR / "conformal_calibration.json"
DEFAULT_HEADER_PATH = REPO_ROOT / "firmware" / "esp32_standalone" / "model_lgbm.h"


def train_compact_lgbm(
    artifacts_dir: Path = ARTIFACTS_DIR,
    out_model_path: Path = COMPACT_MODEL_PATH,
    *,
    n_estimators: int = 25,
    max_depth: int = 4,
    num_leaves: int = 10,
    learning_rate: float = 0.15,
    seed: int = 42,
) -> tuple[Path, dict]:
    """Train a Flash-safe compact LightGBM model for ESP32 standalone deployment."""
    tr = pd.read_parquet(artifacts_dir / "dataset_train_temporal.parquet")
    te = pd.read_parquet(artifacts_dir / "dataset_test_temporal.parquet")
    X_tr = tr[MULTIMODAL_TEMPORAL_FEATURES].to_numpy(dtype=np.float32)
    y_tr = tr["label"].to_numpy(dtype=np.int64)
    X_te = te[MULTIMODAL_TEMPORAL_FEATURES].to_numpy(dtype=np.float32)
    y_te = te["label"].to_numpy(dtype=np.int64)

    clf = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=4,
        n_estimators=n_estimators,
        max_depth=max_depth,
        num_leaves=num_leaves,
        learning_rate=learning_rate,
        random_state=seed,
        n_jobs=1,
        verbosity=-1,
    )
    clf.fit(X_tr, y_tr)
    y_pred = np.asarray(clf.predict(X_te), dtype=np.int64)
    met = compute_multiclass_metrics(y_te, y_pred)

    out_model_path = Path(out_model_path)
    out_model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, out_model_path)

    return out_model_path, {
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "num_leaves": num_leaves,
        "learning_rate": learning_rate,
        "accuracy": float(met["accuracy"]),
        "macro_f1": float(met["macro_f1"]),
        "jamming_recall": float(met["jamming_recall"]),
        "fpr_mobility_and_shadowing": float(met["fpr_mobility_and_shadowing"]),
    }


def _load_conformal_q_hat(conformal_path: Path = DEFAULT_CONFORMAL_PATH) -> float:
    if conformal_path.exists():
        data = json.loads(conformal_path.read_text(encoding="utf-8"))
        return float(data["q_hat"])
    return 0.0008


def _measure_gcc_parity(model, header_path: Path, artifacts_dir: Path = ARTIFACTS_DIR) -> dict:
    """Compile header with `gcc -O2` and measure exact .o Flash size & 200-sample parity."""
    test_path = artifacts_dir / "dataset_test_temporal.parquet"
    if shutil.which("gcc") is None or not test_path.exists():
        return {}

    df = pd.read_parquet(test_path)
    rng = np.random.default_rng(42)
    idxs = rng.choice(len(df), size=min(200, len(df)), replace=False)
    X = df.iloc[idxs][MULTIMODAL_TEMPORAL_FEATURES].to_numpy(dtype=np.float64)
    py_preds = np.asarray(model.predict(X), dtype=np.int64)
    py_probs = np.asarray(model.predict_proba(X), dtype=np.float64)

    with tempfile.TemporaryDirectory(prefix="tinyml_export_chk_") as td:
        tdir = Path(td)
        runner_c = tdir / "runner.c"
        obj_file = tdir / "runner.o"
        bin_file = tdir / "runner"
        in_csv = tdir / "inputs.txt"
        np.savetxt(in_csv, X, delimiter=" ", fmt="%.10g")
        runner_c.write_text(
            f"""
#include <stdio.h>
#include "{header_path.resolve()}"

int main(void) {{
    double x[MODEL_NUM_FEATURES];
    double s[MODEL_NUM_CLASSES];
    while (1) {{
        int read_ok = 1;
        for (int i = 0; i < MODEL_NUM_FEATURES; ++i) {{
            if (scanf("%lf", &x[i]) != 1) {{ read_ok = 0; break; }}
        }}
        if (!read_ok) break;
        model_predict_scores(x, s);
        int cls = model_predict_class(x);
        printf("%d %.10f %.10f %.10f %.10f\\n", cls, s[0], s[1], s[2], s[3]);
    }}
    return 0;
}}
""",
            encoding="utf-8",
        )
        subprocess.run(["gcc", "-O2", "-c", str(runner_c), "-o", str(obj_file)], check=True)
        subprocess.run(["gcc", "-O2", str(runner_c), "-lm", "-o", str(bin_file)], check=True)
        obj_kb = obj_file.stat().st_size / 1024.0
        proc = subprocess.run(
            [str(bin_file)],
            stdin=in_csv.open("r", encoding="utf-8"),
            capture_output=True,
            text=True,
            check=True,
        )

    c_preds = []
    c_scores = []
    for line in proc.stdout.strip().splitlines():
        parts = line.split()
        c_preds.append(int(parts[0]))
        c_scores.append([float(v) for v in parts[1:5]])
    c_preds_arr = np.asarray(c_preds, dtype=np.int64)
    c_scores_arr = np.asarray(c_scores, dtype=np.float64)
    parity = float((c_preds_arr == py_preds).mean())
    max_diff = float(np.max(np.abs(c_scores_arr - py_probs)))
    return {
        "n_samples": int(len(py_preds)),
        "parity_pct": round(parity * 100.0, 4),
        "max_score_diff": float(f"{max_diff:.3e}"),
        "obj_size_kb": round(obj_kb, 2),
    }


def export_model_to_c_header(
    model_path: Path = DEFAULT_MODEL_PATH,
    header_path: Path = DEFAULT_HEADER_PATH,
    feature_names: list[str] | None = None,
    conformal_path: Path = DEFAULT_CONFORMAL_PATH,
    compact: bool = False,
) -> dict:
    compact_metrics: dict | None = None
    if compact:
        model_path, compact_metrics = train_compact_lgbm(ARTIFACTS_DIR, COMPACT_MODEL_PATH)

    model_path = Path(model_path)
    header_path = Path(header_path)
    header_path.parent.mkdir(parents=True, exist_ok=True)
    feats = feature_names or list(MULTIMODAL_TEMPORAL_FEATURES)
    q_hat = _load_conformal_q_hat(conformal_path)

    model = joblib.load(model_path)
    raw_c = m2c.export_to_c(model)
    raw_c = raw_c.replace("void score(", "static void lgbm_score(")

    feature_doc = "\n".join(f" *   [{i:2d}] {name}" for i, name in enumerate(feats))
    header = f"""/* Auto-generated by edge/export_tinyml_c.py via m2cgen — DO NOT EDIT MANUALLY.
 * Source model: {model_path.name}
 * Compact mode: {compact}
 * Feature order ({len(feats)} room-invariant + 3 s causal temporal features; NO raw rssi_dbm):
{feature_doc}
 */
#ifndef MODEL_LGBM_H
#define MODEL_LGBM_H

#include <stddef.h>
#include <math.h>

#ifdef __cplusplus
extern "C" {{
#endif

#define MODEL_NUM_FEATURES {len(feats)}
#define MODEL_NUM_CLASSES 4

#ifdef __cplusplus
static constexpr double CONFORMAL_Q_HAT = {q_hat:.12f};
#else
#define CONFORMAL_Q_HAT {q_hat:.12f}
#endif

{raw_c}

static inline void model_predict_scores(const double *features, double *out_scores) {{
    lgbm_score((double *)features, out_scores);
}}

static inline int model_predict_class(const double *features) {{
    double scores[MODEL_NUM_CLASSES];
    model_predict_scores(features, scores);
    int best = 0;
    double best_val = scores[0];
    for (int i = 1; i < MODEL_NUM_CLASSES; ++i) {{
        if (scores[i] > best_val) {{
            best_val = scores[i];
            best = i;
        }}
    }}
    return best;
}}

#ifdef __cplusplus
}}
#endif

#endif /* MODEL_LGBM_H */
"""
    header_path.write_text(header, encoding="utf-8")
    size_bytes = header_path.stat().st_size
    info: dict = {
        "model_path": str(model_path),
        "header_path": str(header_path),
        "compact": compact,
        "num_features": len(feats),
        "conformal_q_hat": q_hat,
        "header_bytes": size_bytes,
        "header_kb": round(size_bytes / 1024.0, 2),
    }
    if compact_metrics is not None:
        info["compact_metrics"] = compact_metrics
    parity_info = _measure_gcc_parity(model, header_path)
    if parity_info:
        info.update(parity_info)
    logger.info("Exported TinyML C99 header: %s (%.2f KB)", header_path, info["header_kb"])
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Track A LightGBM to C99 header for ESP32.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--header-path", type=Path, default=DEFAULT_HEADER_PATH)
    parser.add_argument("--conformal-path", type=Path, default=DEFAULT_CONFORMAL_PATH)
    parser.add_argument("--compact", action="store_true", help="Train Flash-safe compact LightGBM (<180 KB .o)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(
        json.dumps(
            export_model_to_c_header(
                model_path=args.model_path,
                header_path=args.header_path,
                conformal_path=args.conformal_path,
                compact=args.compact,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
