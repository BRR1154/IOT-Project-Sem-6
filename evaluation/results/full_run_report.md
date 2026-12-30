# Full End-to-End Execution Report — Deep Pipeline Repair (`scripts/run_all.sh`)

**Date (UTC):** 2026-12-30  
**Project:** Context-Aware Wi-Fi Jamming & RF Interference Detection (Team-14-AIM-B)  
**Environment:** Python `3.12.16` (CPU-only PyTorch `2.16.0+cpu`), `sionna-rt 2.2.1`, `data-designer 1.2.0`, `lightgbm 4.7.0`, `onnxruntime 1.32.0`, `m2cgen 0.10.0`, `gcc 13.3.0`, `pytest 9.2.0`.

## Pipeline Defects Repaired
1. **Multi-State & Compound Scenario Rebuild (`200 × 18.0 s = 36,000` rows):** Mandatory `3.0 s` quiet lead-in, hard negatives (`benign_pir`, `desk_bump`), Compound Attack A (`jamming_pir_evasion`), Compound Attack B (`jamming_mobility_compound`), low-JSR stealth jamming (`-3 to +4 dB`), realistic `1–2 dB` RF noise + PIR bounce.
2. **Anti-Shortcut Verification (`tests/test_no_trivial_shortcuts.py`):**
   - Trivial 3-line rule shortcut accuracy: **`0.7611`** (`< 0.85` **PASS**)
   - Positive fade signs: `Human_Shadowing = +4.27 dB`, `Device_Mobility = +1.33 dB` (**PASS**)
   - Co-occurrence: `pir==1` in `Normal_Static` (`154`) & `Confirmed_Jamming` (`380`); high `imu_accel_var` in `Device_Mobility` (`458`) & `Confirmed_Jamming` (`254`) (**PASS**)
   - ML beats shortcut: LightGBM **`0.9825`** (`+0.2214`), PyTorch MLP ONNX **`0.9604`** (`+0.1993`), both `Mob+Shad FPR = 0.0000` (**PASS**)
3. **Fixed `refine_sweeping_from_probe()` tautological `or` bug (`common/features.py`):** Now requires `>= 2` dropped channels **AND** strictly sequential distinct timestamps (`max > min`). Negative simultaneous wideband test **PASS**.
4. **Fixed ESP32 standalone fabricated jitter (`firmware/esp32_standalone/src/main.cpp`):** Replaced `2.0f + 50.0f * retry * retry` with real passive 802.11 beacon inter-arrival time std (`0.0f` fallback when `< 2` beacons).
5. **Fixed Split-Conformal ambiguity routing (`common/conformal.py` & `esp32_standalone/src/main.cpp`):** Empty-set borderline predictions (`max_prob < 1 - q_hat = 0.9101`) now return top-2 candidates and route to **`SUSPICIOUS_PROBE` (`4.11%` of test ticks, empirical coverage `0.9934`, avg set size `1.041`)** instead of forcing an overconfident singleton argmax.

## Key Metrics (`5,760` Held-Out Windows, `32` Unseen Scenarios)
- **Tier 3A Track A Multimodal (`lightgbm`):** Accuracy **`0.982`**, Macro-F1 **`0.980`**, Jamming Recall **`1.000`**, Mob+Shad FPR **`0.000`**, mean CPU latency `1.246 ms`.
- **Tier 3B Track B Hybrid (RF+Gate, 4-Class):** Accuracy **`0.875`**, Macro-F1 **`0.859`**, Jamming Recall **`0.824`**, Mob+Shad FPR **`0.000`**, mean CPU latency `0.373 ms`.
- **3-Class Jammer Fingerprinting (JSR-invariant):** Accuracy **`0.970`**, Macro-F1 **`0.967`** (`constant=0.962`, `intermittent_or_sweeping=0.980`, `reactive=0.976`).
- **Room-Shift Invariance (`±15 dBm`):** Max accuracy drift **`0.00000`** (**PASS**).
- **Noise Robustness (`σ = 0, 1, 2, 3, 5 dB`):** `0.982 / 0.958 / 0.908 / 0.834 / 0.476` (`JamRec=1.000` at every `σ`).
- **Compact TinyML C99 (`model_lgbm.h`):** `n_estimators=15`, `max_depth=3`, `num_leaves=7` → `98.33%` acc / `1.000` JamRec / `0.000` FPR, `100.00%` parity, max score diff `4.99e-11`, **`.o` size `65.08 KB`** (`< 180 KB`, header `49.48 KB`).
- **Tests & Demo:** **`38/38 passed`** (`11.65 s`), `demo_review1` **PASS** (5/5 scenarios + 19-record chain + 1-bit tamper check).
- **Hardware Bench Photo:** [`docs/assets/esp32_dual_i2c_bench.png`](../../docs/assets/esp32_dual_i2c_bench.png).
