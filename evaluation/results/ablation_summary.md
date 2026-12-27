# 3-Tier Ablation & Benchmark Summary (Team-14-AIM-B)

Evaluated on **2351** held-out 10 Hz windows across **24** unseen scenarios (strict `scenario_id` group split).

| System | Accuracy | Macro-F1 | Jamming Recall | FPR (Mobility) | FPR (Shadowing) | FPR (Mob+Shad) | Mean Latency (CPU) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tier 1: RSSI Threshold | 0.145 | 0.066 | 0.704 | 0.887 | 0.993 | 0.927 | 0.000 ms |
| Tier 2: RF-Only ML (random_forest) | 0.419 | 0.299 | 0.571 | 0.050 | 0.028 | 0.042 | 10.640 ms |
| Tier 3A: Track A Multimodal (lightgbm) | 0.949 | 0.945 | 0.769 | 0.000 | 0.000 | 0.000 | 1.250 ms |
| Tier 3B: Track B Hybrid (RF+Gate) | 0.419 | 0.324 | 0.473 | 0.000 | 0.000 | 0.000 | 10.450 ms |

> **Notes for Project Guide Review:**
> - **Tier 1 (`rssi_dbm <= -48.00 dBm`)** and **Tier 2** are RF-only binary detectors (predicting `Confirmed_Jamming` vs `Normal_Static`), so their `Macro-F1` reflects inability to classify `Device_Mobility` or `Human_Shadowing`, while their high Mobility/Shadowing FPR highlights the false-alarm problem solved by multimodal fusion.
> - **Tier 3B (Track B Hybrid)** runs a cross-domain Stage-1 RF detector (trained on `offline_rf_benchmark`, not Track A) plus the deterministic IMU/PIR gate (`1.5 s` quiet hysteresis + `4.5 s` PIR anti-evasion timeout). Because the gate only routes to `Device_Mobility` / `Human_Shadowing` when Stage-1 flags an RF anomaly, benign mobility/shadowing windows with normal RF stay `Normal_Static`, keeping **Mobility & Shadowing Jamming FPR at `0.000`** while confirming jamming after `1.5 s` quiet verification (which accounts for the lower per-window recall during the initial `1.5 s` of each scenario).
> - **Tier 3A (Track A Multimodal)** trains directly on the 4-class synchronized Sionna RT + NeMo Data Designer features and achieves **Macro-F1 (`0.945`)**, **Jamming Recall (`0.769`)**, **`0.000` Mobility/Shadowing FPR**, and **`1.25 ms` mean CPU latency**.

## Stage-2 Anti-Evasion PIR Timeout Stress Test (> 4.5 s)
- Suppressed at `t = 3.0 s` as `Human_Shadowing`: `True`
- Confirmed after `4.5 s` timeout override: `True`
- Channel hopped `wlan0`: `Ch 1 -> Ch 11`
- 16-byte AT24C32 EEPROM forensic records written: `1`
- Result: **PASS**

## Artifacts
- `ablation_results.json`
- `confusion_matrices.png`
- `latency_comparison.png`
