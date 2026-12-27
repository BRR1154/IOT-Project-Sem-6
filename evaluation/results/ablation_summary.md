# Software Freeze — 3-Tier Ablation, Robustness & Security Summary

Evaluated on **2351** held-out 10 Hz windows across **24** unseen scenarios (strict `scenario_id` group split, stratified by `(label, jammer_type)`).  
**Strictly Causal:** Zero future peeking (`test_strict_causality_no_future_peeking`), fixed `-92.0 dBm` ambient noise prior + quiet-gated EWMA baseline, **raw `rssi_dbm` dropped**.

| System | Accuracy | Macro-F1 | Jamming Recall | FPR (Mobility) | FPR (Shadowing) | FPR (Mob+Shad) | Mean Latency (CPU) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tier 1: RSSI Threshold | 0.205 | 0.089 | 1.000 | 0.887 | 0.993 | 0.927 | 0.000 ms |
| Tier 2: RF-Only ML (pytorch_mlp_onnx) | 0.510 | 0.389 | 1.000 | 0.000 | 0.000 | 0.000 | 0.391 ms |
| Tier 3A: Track A Multimodal (pytorch_mlp_onnx) | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.400 ms |
| Tier 3B: Track B Hybrid (RF+Gate) | 0.487 | 0.373 | 0.883 | 0.000 | 0.000 | 0.000 | 0.378 ms |

## 3-Class Jammer Fingerprinting + Multi-Channel Sweep Refiner
- **Single-Channel 3-Class Model (`constant`, `intermittent_or_sweeping`, `reactive`):** Accuracy `0.985` · Macro-F1 `0.982`
- **Per-Class Recall:** `{'constant': 1.0, 'intermittent_or_sweeping': 1.0, 'reactive': 0.9416666666666667}`
- **Multi-Channel `sweeping` Refiner Test:** **PASS** (`sequential -> sweeping`, `single-ch -> intermittent_or_sweeping`)

## Room-Shift Invariance Test (`+15 dBm` / `-15 dBm` Offset on `rssi_dbm`)
| Offset | Accuracy | Macro-F1 | Jamming Recall | Mob+Shad FPR |
|---|---:|---:|---:|---:|
| `+0 dBm` | 1.000 | 1.000 | 1.000 | 0.000 |
| `+15 dBm` | 1.000 | 1.000 | 1.000 | 0.000 |
| `-15 dBm` | 1.000 | 1.000 | 1.000 | 0.000 |

Max accuracy drift: **`0.00000`** (**PASS**)

## Additive RF Noise Robustness Curve (`robustness_curve.png`)
| Noise σ | Accuracy | Macro-F1 | Jamming Recall | Mob+Shad FPR |
|---|---:|---:|---:|---:|
| `0 dB` | 1.000 | 1.000 | 1.000 | 0.000 |
| `1 dB` | 1.000 | 1.000 | 1.000 | 0.000 |
| `2 dB` | 1.000 | 1.000 | 1.000 | 0.000 |
| `3 dB` | 0.977 | 0.982 | 1.000 | 0.000 |
| `5 dB` | 0.801 | 0.819 | 1.000 | 0.000 |

## Split-Conformal Uncertainty Gate (`alpha=0.05`)
- **Quantile `q_hat`:** `0.0004` (prob threshold `1 - q_hat = 0.9996`)
- **Empirical Test Coverage:** **`1.0000`** (target ≥ `0.95`)
- **Average Set Size:** `1.000`
- **Borderline Ticks Routed to `SUSPICIOUS_PROBE`:** `0.00%`

## Hardware Security & Edge Failover Stress Tests
- **PIR `> 4.5 s` Anti-Evasion Timeout:** **PASS**
- **Physics-Aware Mobility Override (`noise_rise ≥ 12 dB && retry ≥ 0.45`):** **PASS**
- **AT24C32 16-Byte SHA-256 Hash-Chain Tamper Test:** **PASS** (caught at index `1`)

## Artifacts
- `ablation_results.json`
- `confusion_matrices.png`
- `latency_comparison.png`
- `robustness_curve.png`
