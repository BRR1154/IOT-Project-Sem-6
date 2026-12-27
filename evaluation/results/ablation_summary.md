# 3-Tier Ablation & Security Verification Summary (Team-14-AIM-B)

Evaluated on **2351** held-out 10 Hz windows across **24** unseen scenarios (strict `scenario_id` group split, stratified by `(label, jammer_type)`).  
**Features:** Room-invariant EWMA deltas + strictly causal `3.0 s` (`30`-tick) temporal summaries (**raw `rssi_dbm` dropped**).

| System | Accuracy | Macro-F1 | Jamming Recall | FPR (Mobility) | FPR (Shadowing) | FPR (Mob+Shad) | Mean Latency (CPU) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tier 1: RSSI Threshold | 0.205 | 0.089 | 1.000 | 0.887 | 0.993 | 0.927 | 0.000 ms |
| Tier 2: RF-Only ML (pytorch_mlp_onnx) | 0.510 | 0.389 | 1.000 | 0.001 | 0.000 | 0.001 | 0.578 ms |
| Tier 3A: Track A Multimodal (pytorch_mlp_onnx) | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.502 ms |
| Tier 3B: Track B Hybrid (RF+Gate) | 0.487 | 0.374 | 0.883 | 0.000 | 0.000 | 0.000 | 0.368 ms |

## Per-Jammer-Type Recall (Detection & Fingerprinting)
| Jammer Type | Tier 3A Detection Recall | Tier 3B Detection Recall | Jammer-Type Classifier Recall |
|---|---:|---:|---:|
| `constant` | 1.000 | 0.883 | 1.000 |
| `periodic` | 1.000 | 0.883 | 1.000 |
| `reactive` | 1.000 | 0.883 | 0.942 |
| `sweeping` | 1.000 | 0.883 | 0.000 |

- **Secondary Jammer-Type Classifier (`track_a_jammer_type_lgbm.joblib`):** Accuracy `0.735` · Macro-F1 `0.645`

## Before vs. After Phase 1 Upgrade Highlights
- **Track A Jamming Recall:** `0.769` (snapshot w/ raw RSSI) → **`1.000`** (room-invariant 3 s causal, no raw RSSI)
- **Track B Cross-Domain Jamming Recall:** `0.473` → **`0.883`** (domain-aligned room-invariant 3 s causal)
- **Mobility & Shadowing FPR (Tier 3A & Tier 3B):** **`0.000`**

## Hardware Security & Edge Failover Stress Tests
- **PIR `> 4.5 s` Anti-Evasion Timeout:** **PASS** (suppressed at `3.0 s`, confirmed after `4.5 s`, adaptive hop `Ch 1 → Ch 11`, SHA-256 chain valid: `True`)
- **Physics-Aware Mobility Override (`noise_rise ≥ 12 dB && retry ≥ 0.45`):** **PASS** (benign fade suppressed: `True`, jamming during motion confirmed: `True`, adaptive channel selected: `Ch 6`)
- **AT24C32 16-Byte SHA-256 Hash-Chain Tamper Test:** **PASS** (valid before: `True`, valid after 1-bit flip: `False`, caught at index `1`)

## Artifacts
- `ablation_results.json`
- `confusion_matrices.png`
- `latency_comparison.png`
