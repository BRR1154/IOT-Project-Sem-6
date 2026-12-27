# Track A Dataset Audit Report

**Project:** Context-Aware Wi-Fi Jamming & RF Interference Detection on Raspberry Pi 3 (Team-14-AIM-B)  
**Generators:** NVIDIA Sionna RT (`sionna-rt` available: `True`, active engine: `['sionna-rt']`) + NVIDIA NeMo Data Designer (`data-designer`)

## Summary
- **Scenarios Generated (NDD):** 160
- **Scenarios Passed QA Gate:** 160
- **Raw 10 Hz Rows Before Physics Filtering:** 15727
- **Rows Rejected by Physics Validator:** 0
- **Final Clean Rows:** 15727
- **Leak-Free Scenario Overlap Check (train/val/test):** `True`
- **Split Sizes (70/15/15 grouped by `scenario_id`):** Train=10992, Val=2384, Test=2351

## Class Distribution
| Label | Class Name | Total | Train | Val | Test |
|---:|---|---:|---:|---:|---:|
| `0` | `Normal_Static` | 4200 | 2880 | 600 | 720 |
| `1` | `Device_Mobility` | 4920 | 3480 | 720 | 720 |
| `2` | `Human_Shadowing` | 3487 | 2472 | 584 | 431 |
| `3` | `Confirmed_Jamming` | 3120 | 2160 | 480 | 480 |

## Key Physical Coupling Verification
- `Device_Mobility` mean `imu_accel_var`: `0.05478 g²` (vs `Normal_Static`: `0.00003 g²`)
- `Human_Shadowing` PIR active fraction: `1.000` (vs `Confirmed_Jamming`: `0.000`)
- `Confirmed_Jamming` mean SNR: `5.03 dB` (vs `Normal_Static`: `33.65 dB`)
- Baseline RSSI span (room-invariance diversity): `[-103.8, -29.7] dBm`

## Diagnostic Plots
- `class_distribution.png`
- `feature_correlation.png`
- `sample_scenarios.png`
