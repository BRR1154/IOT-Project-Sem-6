# Full End-to-End Execution Report (`scripts/run_all.sh`)

**Date (UTC):** 2026-12-30  
**Project:** Context-Aware Wi-Fi Jamming & RF Interference Detection (Team-14-AIM-B)  
**Environment:** Python `3.12.16` (CPU-only PyTorch `2.16.0+cpu`), `sionna-rt 2.2.1`, `data-designer 1.2.0`, `lightgbm 4.7.0`, `onnxruntime 1.32.0`, `m2cgen 0.10.0`, `gcc 13.3.0`, `pytest 9.2.0`.

## Revision Pass Summary
1. **Verified Dual-I2C Standalone ESP32 (`firmware/esp32_standalone/src/main.cpp`):** `Wire` (`GPIO 21/19`) for ZS-042 (`DS3231 0x68` + `AT24C32 0x57`), `Wire1` (`GPIO 13/14`, avoiding `GPIO 12`) for GY-521 `MPU6050` (`0x68`, auto-fallback `0x69`), `GPIO 27` PIR. Added `SETTIME <unix_epoch>`, `SCAN`, and `DUMP`.
2. **Full Feature Parity on ESP32:** Callback-safe integer-only `csi_rx_cb`, split-conformal 3-way gate (`CONFORMAL_Q_HAT`), `SensorWatchdog` parity (I2C NACK, frozen IMU `> 20` ticks, stuck-HIGH PIR `> 30 s`, `30 s` cooldown), and 18-field 10 Hz JSONL output.
3. **Flash Safety (`huge_app.csv` + `--compact`):** Compact regularized LightGBM (`n_estimators=25`, `max_depth=4`, `num_leaves=10`, `learning_rate=0.15`) → **`111.76 KB` `.o`** (`< 180 KB` budget), **`124.69 KB` header**, **`100.00%` parity**, **`4.97e-11` max score diff**.
4. **Direct ESP32-Standalone Capture (`edge/capture_lab_data.py`):** `--mode esp32-standalone --port <PORT> --baud 921600`, auto-sends `SETTIME <unix_epoch>`, unit-tested in `tests/test_virtual_probe.py`.
5. **Tier 3B 4-Class Evaluation Fix (`track_b_decision_based/context_gate.py` & `evaluation/run_ablation.py`):** Below-threshold RF ticks now report physical context (`Device_Mobility` / `Human_Shadowing` / `Normal_Static`), raising Tier 3B from `Acc=0.414 / F1=0.338` → **`Acc=0.971 / F1=0.972`** (`JamRec=0.883`, `Mob+Shad FPR=0.000`).

## Pipeline Steps Executed & Persisted Artifacts

| Step | Command | Status | Persisted Output |
|---:|---|---|---|
| 1 | `track_a_synthetic.nemo_dd_pipeline --num-scenarios 160 --duration-s 12.0 --engine auto` | PASS (160/160 scenarios, **15,468** rows) | [`track_a_synthetic/artifacts/dataset_audit.md`](../../track_a_synthetic/artifacts/dataset_audit.md), CSV/Parquet splits & PNG plots |
| 2 | `track_a_synthetic.train_track_a` | PASS (`Acc=1.000`, 3-class jammer `F1=0.993`) | [`track_a_train_output.txt`](track_a_train_output.txt), [`track_a_synthetic/artifacts/track_a_model_results.json`](../../track_a_synthetic/artifacts/track_a_model_results.json) |
| 3 | `edge.export_tinyml_c --compact` | PASS (**`111.76 KB` `.o`**, `100.00%` parity, `CONFORMAL_Q_HAT` embedded) | [`tinyml_export.json`](tinyml_export.json), [`firmware/esp32_standalone/model_lgbm.h`](../../firmware/esp32_standalone/model_lgbm.h) |
| 4 | `track_b_decision_based.download_public_rf --skip-network` + `prepare_public_rf` + `train_stage1_rf` | PASS (`offline_rf_benchmark`, 9,600 rows, `AUC=1.000`) | [`public_rf_staging.json`](public_rf_staging.json), [`track_b_train_output.txt`](track_b_train_output.txt), [`track_b_decision_based/artifacts/stage1_results.json`](../../track_b_decision_based/artifacts/stage1_results.json) |
| 5 | `evaluation.run_ablation` | PASS (Tier 3B **0.971 / 0.972**, all invariance & security checks PASS) | [`ablation_summary.md`](ablation_summary.md), [`ablation_results.json`](ablation_results.json), [`ablation_run_output.txt`](ablation_run_output.txt), PNG plots |
| 6 | `edge.demo_review1` | PASS (5/5 scenarios + 19-record chain + 1-bit tamper) | [`demo_review1_output.txt`](demo_review1_output.txt) |
| 7 | `edge.pi3_runtime --mode demo --ticks 80` & `--mode replay --ticks 120` | PASS (demo: hop `Ch 1 -> Ch 11`, 1 chained record) | [`pi3_runtime_demo.json`](pi3_runtime_demo.json), [`pi3_runtime_replay.json`](pi3_runtime_replay.json) |
| 8 | `pytest -v -s` | PASS (**34/34 passed**, `12.33 s`) | [`pytest_output.txt`](pytest_output.txt) |

## Key Metrics (`2,438` Held-Out Windows, `25` Unseen Scenarios)
- **Tier 3A Track A Multimodal (`pytorch_mlp_onnx`):** Accuracy `1.000`, Macro-F1 `1.000`, Jamming Recall `1.000`, Mob+Shad FPR `0.000`, mean CPU latency `0.530 ms`.
- **Tier 3B Track B Hybrid (RF+Gate, 4-Class):** Accuracy **`0.971`**, Macro-F1 **`0.972`**, Jamming Recall `0.883`, Mob+Shad FPR `0.000`, mean CPU latency `0.443 ms`.
- **3-Class Jammer Fingerprinting (JSR-invariant):** Accuracy `0.993`, Macro-F1 `0.993` (`constant=1.000`, `intermittent_or_sweeping=0.992`, `reactive=0.983`).
- **Room-Shift Invariance (`±15 dBm`):** Max accuracy drift `0.00000` (**PASS**).
- **Noise Robustness:** `σ=0, 1 dB` → `1.000`, `σ=2 dB` → `0.999`, `σ=3 dB` → `0.998`, `σ=5 dB` → `0.895` (`JamRec=1.000`, `Mob+Shad FPR=0.000` at every `σ`).
- **Split-Conformal Gate (`alpha=0.05`):** `q_hat=0.0008`, empirical coverage `1.0000`.
- **TinyML C99 Compact (`gcc -O2`):** `100.00%` prediction parity, max score diff `4.97e-11`, `.o` size `111.76 KB` (`< 180 KB`).
- **Hardware Security Stress Tests:** PIR `> 4.5 s` timeout **PASS**, Mobility Override **PASS**, AT24C32 1-bit tamper test **PASS**.

## Reproduction
```bash
bash scripts/run_all.sh
```
