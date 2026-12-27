# Track A Dataset Audit Report

**Project:** Context-Aware Wi-Fi Jamming & RF Interference Detection on Raspberry Pi 3 (Team-14-AIM-B)  
**Generators:** NVIDIA Sionna RT (`sionna-rt` available: `True`, active engine: `['sionna-rt']`) + NVIDIA NeMo Data Designer (`data-designer`)

## Summary
- **Scenarios Generated (NDD):** 160
- **Scenarios Passed QA Gate:** 160
- **Raw 10 Hz Rows Before Physics Filtering:** 15468
- **Rows Rejected by Physics Validator:** 0
- **Final Clean Rows:** 15468
- **Leak-Free Scenario Overlap Check (train/val/test):** `True`
- **Split Sizes (70/15/15 grouped by `scenario_id`):** Train=10721, Val=2309, Test=2438

## Class Distribution
| Label | Class Name | Total | Train | Val | Test |
|---:|---|---:|---:|---:|---:|
| `0` | `Normal_Static` | 3240 | 2280 | 480 | 480 |
| `1` | `Device_Mobility` | 4200 | 2880 | 600 | 720 |
| `2` | `Human_Shadowing` | 3708 | 2561 | 509 | 638 |
| `3` | `Confirmed_Jamming` | 4320 | 3000 | 720 | 600 |

## Key Physical Coupling Verification
- `Device_Mobility` mean `imu_accel_var`: `0.05671 g²` (vs `Normal_Static`: `0.00004 g²`)
- `Human_Shadowing` PIR active fraction: `1.000` (vs `Confirmed_Jamming`: `0.000`)
- `Confirmed_Jamming` mean SNR: `4.79 dB` (vs `Normal_Static`: `34.11 dB`)
- Baseline RSSI span (room-invariance diversity): `[-99.3, -25.0] dBm`

## Diagnostic Plots
- `class_distribution.png`
- `feature_correlation.png`
- `sample_scenarios.png`
