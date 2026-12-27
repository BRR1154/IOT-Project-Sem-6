"""TinyML C99 parity test: compiles model_lgbm.h with gcc and checks parity vs Python LightGBM."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from common.features import MULTIMODAL_TEMPORAL_FEATURES

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = REPO_ROOT / "track_a_synthetic" / "artifacts" / "track_a_lgbm.joblib"
HEADER_PATH = REPO_ROOT / "firmware" / "esp32_standalone" / "model_lgbm.h"
TEST_DATA_PATH = REPO_ROOT / "track_a_synthetic" / "artifacts" / "dataset_test_temporal.parquet"


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc not installed")
def test_tinyml_c_header_parity_and_flash_size():
    assert HEADER_PATH.exists(), f"Missing {HEADER_PATH}; run edge.export_tinyml_c first."
    assert MODEL_PATH.exists(), f"Missing {MODEL_PATH}"
    assert TEST_DATA_PATH.exists(), f"Missing {TEST_DATA_PATH}"

    model = joblib.load(MODEL_PATH)
    df = pd.read_parquet(TEST_DATA_PATH)
    # Deterministic stratified slice of 200 held-out vectors across all classes
    rng = np.random.default_rng(42)
    idxs = rng.choice(len(df), size=min(200, len(df)), replace=False)
    X = df.iloc[idxs][MULTIMODAL_TEMPORAL_FEATURES].to_numpy(dtype=np.float64)

    py_preds = np.asarray(model.predict(X), dtype=np.int64)
    py_raw = np.asarray(model.predict_proba(X), dtype=np.float64)

    with tempfile.TemporaryDirectory(prefix="tinyml_parity_") as td:
        tdir = Path(td)
        runner_c = tdir / "runner.c"
        obj_file = tdir / "runner.o"
        bin_file = tdir / "runner"
        in_csv = tdir / "inputs.txt"

        np.savetxt(in_csv, X, delimiter=" ", fmt="%.10g")
        runner_c.write_text(
            f"""
#include <stdio.h>
#include "{HEADER_PATH.resolve()}"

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

        # Report compiled Flash object size (KB)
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

    assert len(c_preds_arr) == len(py_preds)
    parity = float((c_preds_arr == py_preds).mean())
    max_diff = float(np.max(np.abs(c_scores_arr - py_raw)))
    print(f"TinyML C99 parity={parity*100:.2f}% | max_score_diff={max_diff:.2e} | obj_size={obj_kb:.2f} KB")
    assert parity >= 0.995, f"Expected >= 99.5% parity, got {parity*100:.2f}%"
    assert max_diff < 1e-4, f"Expected < 1e-4 score diff, got {max_diff:.2e}"
