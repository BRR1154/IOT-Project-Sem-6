#!/usr/bin/env bash
set -euo pipefail

# One-command reproducible runner for Team-14-AIM-B (Track A + Track B + Tests + Ablation)
PY="${PYTHON:-.venv/bin/python}"

echo "=== [1/5] Generating Track A synthetic dataset (Sionna RT + NeMo Data Designer) ==="
"$PY" -m track_a_synthetic.nemo_dd_pipeline --num-scenarios 160 --duration-s 12.0 --engine auto

echo "=== [2/5] Training Track A edge models (RF, LightGBM, PyTorch MLP -> ONNX) ==="
"$PY" -m track_a_synthetic.train_track_a

echo "=== [3/5] Preparing Track B RF dataset & training Stage-1 detectors ==="
"$PY" -m track_b_decision_based.prepare_public_rf
"$PY" -m track_b_decision_based.train_stage1_rf

echo "=== [4/5] Running shared 3-tier ablation & latency benchmarks ==="
"$PY" -m evaluation.run_ablation

echo "=== [5/5] Running pytest verification suite ==="
"$PY" -m pytest
