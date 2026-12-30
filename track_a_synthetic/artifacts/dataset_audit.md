# Track A Dataset Audit Report

**Project:** Context-Aware Wi-Fi Jamming & RF Interference Detection on Raspberry Pi 3 (Team-14-AIM-B)  
**Generators:** NVIDIA Sionna RT (`sionna-rt` available: `True`, active engine: `['sionna-rt']`) + NVIDIA NeMo Data Designer (`data-designer`)

## Summary
- **Scenarios Generated (NDD):** 200
- **Scenarios Passed QA Gate:** 200
- **Raw 10 Hz Rows Before Physics Filtering:** 36000
- **Rows Rejected by Physics Validator:** 0
- **Final Clean Rows:** 36000
- **Leak-Free Scenario Overlap Check (train/val/test):** `True`
- **Split Sizes (70/15/15 grouped by `scenario_id`):** Train=25020, Val=5220, Test=5760

## Class Distribution
| Label | Class Name | Total | Train | Val | Test |
|---:|---|---:|---:|---:|---:|
| `0` | `Normal_Static` | 15661 | 10873 | 2318 | 2470 |
| `1` | `Device_Mobility` | 6300 | 4350 | 900 | 1050 |
| `2` | `Human_Shadowing` | 6389 | 4547 | 952 | 890 |
| `3` | `Confirmed_Jamming` | 7650 | 5250 | 1050 | 1350 |

## Key Physical Coupling Verification
- `Device_Mobility` mean `imu_accel_var`: `0.02825 g²` (vs `Normal_Static`: `0.00018 g²`)
- `Human_Shadowing` PIR active fraction: `0.760` (vs `Confirmed_Jamming`: `0.258`)
- `Confirmed_Jamming` mean SNR: `2.15 dB` (vs `Normal_Static`: `33.91 dB`)
- Baseline RSSI span (room-invariance diversity): `[-100.2, -25.0] dBm`

## Diagnostic Plots
- `class_distribution.png`
- `feature_correlation.png`
- `sample_scenarios.png`
