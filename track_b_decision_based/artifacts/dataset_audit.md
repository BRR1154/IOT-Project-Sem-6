# Track B Dataset Audit Report

**Sources:** `['offline_rf_benchmark']`  
**Total Rows:** 9600 (`Benign=4800`, `Anomaly=4800`)  
**Split Sizes (70/15/15 grouped by `scenario_id`):** Train=6720, Val=1440, Test=1440  
**Scenario Overlap Check:** `True` (zero temporal leakage across splits)  
**Null Values:** `0`

## Room-Invariant Feature Summary
| Feature | Benign Mean | Anomaly Mean | Min | Max |
|---|---:|---:|---:|---:|
| `delta_rssi_db` | -0.403 | -0.009 | -12.548 | 7.358 |
| `rssi_rolling_std` | 1.057 | 0.984 | 0.000 | 2.906 |
| `snr_db` | 31.693 | 3.865 | -18.133 | 56.894 |
| `packet_retry_rate` | 0.025 | 0.711 | 0.000 | 0.990 |
| `pdr` | 0.980 | 0.275 | 0.020 | 0.995 |
| `jitter_ms` | 2.291 | 79.494 | 0.300 | 121.763 |

## Plot
- `rf_distribution.png`
