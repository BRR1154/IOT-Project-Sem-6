# Full End-to-End Execution Report (`scripts/run_all.sh`)

**Date (UTC):** 2026-12-27  
**Project:** Context-Aware Wi-Fi Jamming & RF Interference Detection (Team-14-AIM-B)  
**Environment:** Python `3.12.16` (CPU-only PyTorch `2.16.0+cpu`), `sionna-rt 2.2.1`, `data-designer 1.2.0`, `lightgbm 4.7.0`, `onnxruntime 1.32.0`, `m2cgen 0.10.0`, `gcc 13.3.0`, `pytest 9.2.0`.

## Pipeline Steps Executed & Persisted Artifacts

| Step | Command | Status | Persisted Output |
|---:|---|---|---|
| 1 | `track_a_synthetic.nemo_dd_pipeline --num-scenarios 160 --duration-s 12.0 --engine auto` | PASS (160/160 scenarios, **15,468** rows) | [`track_a_synthetic/artifacts/dataset_audit.md`](../../track_a_synthetic/artifacts/dataset_audit.md), CSV/Parquet splits & PNG plots |
| 2 | `track_a_synthetic.train_track_a` | PASS (`Acc=1.000`, 3-class jammer `F1=0.993`) | [`track_a_train_output.txt`](track_a_train_output.txt), [`track_a_synthetic/artifacts/track_a_model_results.json`](../../track_a_synthetic/artifacts/track_a_model_results.json) |
| 3 | `edge.export_tinyml_c` | PASS (`490.26 KB` C99 header, `100.00%` parity) | [`tinyml_export.json`](tinyml_export.json), [`firmware/esp32_standalone/model_lgbm.h`](../../firmware/esp32_standalone/model_lgbm.h) |
| 4 | `track_b_decision_based.download_public_rf --skip-network` + `prepare_public_rf` + `train_stage1_rf` | PASS (`offline_rf_benchmark`, 9,600 rows, `AUC=1.000`) | [`public_rf_staging.json`](public_rf_staging.json), [`track_b_train_output.txt`](track_b_train_output.txt), [`track_b_decision_based/artifacts/stage1_results.json`](../../track_b_decision_based/artifacts/stage1_results.json) |
| 5 | `evaluation.run_ablation` | PASS (all invariance & security checks PASS) | [`ablation_summary.md`](ablation_summary.md), [`ablation_results.json`](ablation_results.json), [`ablation_run_output.txt`](ablation_run_output.txt), PNG plots |
| 6 | `edge.demo_review1` | PASS (5/5 scenarios + 19-record chain + 1-bit tamper) | [`demo_review1_output.txt`](demo_review1_output.txt) |
| 7 | `edge.pi3_runtime --mode demo --ticks 80` & `--mode replay --ticks 120` | PASS (demo: hop `Ch 1 -> Ch 11`, 1 chained record) | [`pi3_runtime_demo.json`](pi3_runtime_demo.json), [`pi3_runtime_replay.json`](pi3_runtime_replay.json) |
| 8 | `pytest -v -s` | PASS (**33/33 passed**, `31.36 s`) | [`pytest_output.txt`](pytest_output.txt) |

## Note on Catching & Fixing Jammer-Type Overfitting
During full end-to-end regeneration (`15,468` rows), low-JSR `reactive` test recall (`scn_3_0016`, `JSR = -1.31 dB`) initially dropped from `0.942` to `0.100` because `_train_jammer_type_classifier()` included absolute level features (`noise_rise_db`, `noise_rise_min_3s`, `jitter_max_3s`). Switching to **7 JSR-invariant 3 s noise-floor temporal shape features** (`noise_rise_std_3s`, `noise_rise_iqr_3s`, `noise_rise_cv_3s`, `noise_rise_diff_abs_mean_3s`, `noise_rise_diff_max_3s`, `noise_rise_zero_frac_3s`, `rf_burst_duty_3s`) with a shallow regularized LightGBM (`max_depth=3`, `num_leaves=7`) raised held-out 3-class performance to:
- **Accuracy:** `0.993` (`Macro-F1: 0.993`)
- **Per-class recall:** `constant=1.000`, `intermittent_or_sweeping=0.992`, `reactive=0.983`

## Key Highlights
- **Tier 3A Track A Multimodal (`pytorch_mlp_onnx`):** Accuracy `1.000`, Macro-F1 `1.000`, Jamming Recall `1.000`, Mob+Shad FPR `0.000`, mean CPU latency `0.369 ms`.
- **Room-Shift Invariance (`±15 dBm`):** Max accuracy drift `0.00000` (**PASS**).
- **Noise Robustness:** `σ=0, 1 dB` → `1.000`, `σ=2 dB` → `0.999`, `σ=3 dB` → `0.998`, `σ=5 dB` → `0.895` (`JamRec=1.000`, `Mob+Shad FPR=0.000` at every `σ`).
- **Split-Conformal Gate (`alpha=0.05`):** `q_hat=0.0008`, empirical coverage `1.0000`.
- **TinyML C99 (`gcc -O2`):** `100.00%` prediction parity, max score diff `5.00e-11`, `.o` size `455.02 KB`.
- **Strict Causality:** `test_strict_causality_no_future_peeking` **PASSED**.
- **AT24C32 Hash-Chain Tamper Test:** **PASS** (1-bit flip detected in both `run_ablation` and `demo_review1`).

## Reproduction
```bash
bash scripts/run_all.sh
```
