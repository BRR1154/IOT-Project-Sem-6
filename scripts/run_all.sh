#!/usr/bin/env bash
set -euo pipefail

# One-command reproducible runner for Team-14-AIM-B (Software Freeze)
# Runs Track A + Track B + TinyML C99 export + Ablation/Robustness + Demos + Tests
# and persists console outputs/reports under evaluation/results/.
PY="${PYTHON:-.venv/bin/python}"
OUT_DIR="evaluation/results"
mkdir -p "$OUT_DIR"

echo "=== [1/8] Generating Track A synthetic dataset (Sionna RT + NeMo Data Designer, 200 x 18s) ==="
"$PY" -m track_a_synthetic.nemo_dd_pipeline --num-scenarios 200 --duration-s 18.0 --engine auto

echo "=== [2/8] Training Track A edge models (RF, LightGBM, PyTorch MLP -> ONNX, 3-class Jammer, Conformal) ==="
"$PY" -m track_a_synthetic.train_track_a | tee "$OUT_DIR/track_a_train_output.txt"

echo "=== [3/8] Exporting compact Flash-safe TinyML C99 header (model_lgbm.h) for Standalone ESP32 ==="
"$PY" -m edge.export_tinyml_c --compact | tee "$OUT_DIR/tinyml_export.json"

echo "=== [4/8] Checking public RF dataset staging & preparing/training Track B ==="
"$PY" -m track_b_decision_based.download_public_rf --skip-network | tee "$OUT_DIR/public_rf_staging.json"
"$PY" -m track_b_decision_based.prepare_public_rf
"$PY" -m track_b_decision_based.train_stage1_rf | tee "$OUT_DIR/track_b_train_output.txt"

echo "=== [5/8] Running shared 3-tier ablation, robustness, conformal & security benchmarks ==="
"$PY" -m evaluation.run_ablation | tee "$OUT_DIR/ablation_run_output.txt"

echo "=== [6/8] Running 1st-Review end-to-end software-only demo (5 scenarios + EEPROM tamper check) ==="
"$PY" -m edge.demo_review1 | tee "$OUT_DIR/demo_review1_output.txt"

echo "=== [7/8] Running Pi 3 runtime demo & held-out replay checks ==="
"$PY" -m edge.pi3_runtime --mode demo --ticks 80 --track hybrid > "$OUT_DIR/pi3_runtime_demo.json"
"$PY" -m edge.pi3_runtime --mode replay --ticks 120 --track hybrid > "$OUT_DIR/pi3_runtime_replay.json"

echo "=== [8/8] Running full pytest verification suite (including strict causality & gcc TinyML parity) ==="
"$PY" -m pytest -v -s | tee "$OUT_DIR/pytest_output.txt"

