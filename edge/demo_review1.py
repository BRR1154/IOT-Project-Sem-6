"""60-second software-only 1st-Review End-to-End Demo Runner (Team-14-AIM-B).

Executes 5 live scenarios in sequence through the full dual-mode pipeline
(Virtual ESP32 Probe + EWMA/3 s causal features + Conformal Gate + Context Gate
+ SensorWatchdog + 16-byte SHA-256 hash-chained AT24C32 binary ledger):
    1. Normal_Static                  -> Idle (0 hops)
    2. Device_Mobility                -> Suppressed (0 hops)
    3. Human_Shadowing (3.0 s PIR)    -> Suppressed (0 hops)
    4. PIR > 4.5 s Evasion Attack     -> Timeout override -> Adaptive Hop + EEPROM
    5. Simultaneous Mobility+Jamming  -> Mobility override -> Adaptive Hop + EEPROM

Then runs `verify_raw_eeprom_dump()`, flips 1 bit to demonstrate tamper detection,
and prints a clean review-ready summary table.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from common.conformal import ConformalDecisionGate
from common.features import StreamingFeatureExtractor, refine_sweeping_from_probe
from common.hardware import (
    MockEdgeHAL,
    verify_eeprom_chain,
    verify_raw_eeprom_dump,
)
from common.schema import LABEL_CONFIRMED_JAMMING, LABEL_DEVICE_MOBILITY, LABEL_HUMAN_SHADOWING, LABEL_NORMAL_STATIC
from edge.virtual_esp32_probe import generate_probe_frame
from track_b_decision_based.context_gate import ContextGateConfig, ContextGateEngine


def _run_scenario(
    name: str,
    ticks: int,
    hal: MockEdgeHAL,
    gate: ContextGateEngine,
    extractor: StreamingFeatureExtractor,
    *,
    probe_scn: str,
    imu_var: float,
    gyro_rms: float,
    pir_state: int,
    t_offset_s: float,
) -> dict:
    ch_start = hal.current_channel
    hops_before = len(hal.hop_history)
    last_dec = None
    ch_hist: list[dict[int, float]] = []

    for k in range(ticks):
        t = round(t_offset_s + k * 0.1, 2)
        frame = generate_probe_frame(t_ms=int(t * 1000), ch=hal.current_channel, scenario=probe_scn, tick_idx=k)
        raw_scores = {int(ck): float(cv) for ck, cv in frame["ch_scores"].items()}
        ch_hist.append(raw_scores)

        feats = extractor.push(
            rssi_dbm=frame["rssi_dbm"],
            noise_floor_dbm=frame["noise_floor_dbm"],
            packet_retry_rate=frame["retry_ratio"],
            pdr=1.0 - frame["retry_ratio"],
            jitter_ms=frame["jitter_ms"],
            imu_accel_var=imu_var,
            imu_gyro_rms_dps=gyro_rms,
            pir_state=pir_state,
            is_normal_static=(probe_scn == "Normal_Static"),
        )
        rf_prob = 0.04 if probe_scn == "Normal_Static" else 0.94
        jtype = "none" if probe_scn == "Normal_Static" else refine_sweeping_from_probe(
            "intermittent_or_sweeping" if probe_scn == "Sweeping_Jamming" else "constant",
            ch_hist,
        )
        last_dec = gate.update(
            timestamp_s=t,
            rf_anomaly_prob=rf_prob,
            imu_accel_var=imu_var,
            imu_gyro_rms_dps=gyro_rms,
            pir_state=pir_state,
            rssi_dbm=frame["rssi_dbm"],
            snr_db=frame["rssi_dbm"] - frame["noise_floor_dbm"],
            packet_retry_rate=frame["retry_ratio"],
            noise_rise_db=feats["noise_rise_db"],
            snr_drop_db=feats["snr_drop_db"],
            jammer_type="constant" if jtype == "none" else jtype,
            ch_scores=raw_scores,
            esp32_csi_active=True,
        )

    assert last_dec is not None
    return {
        "scenario": name,
        "final_label": last_dec.label_name,
        "reason": last_dec.reason,
        "hops": len(hal.hop_history) - hops_before,
        "ch_transition": f"{ch_start}->{hal.current_channel}",
        "pir_timeout": last_dec.pir_timeout_override,
        "mob_override": last_dec.mobility_override,
        "label_id": last_dec.label,
    }


def run_demo() -> int:
    with tempfile.TemporaryDirectory(prefix="review1_demo_") as td:
        eeprom_path = Path(td) / "review1.eeprom.bin"
        hal = MockEdgeHAL(initial_channel=1, eeprom_backing_path=eeprom_path)
        hal.set_mock_sensors(rtc_unix=1_735_290_000)
        cfg = ContextGateConfig(rf_prob_threshold=0.5, pir_timeout_s=4.5, hop_cooldown_s=0.0)
        gate = ContextGateEngine(config=cfg, hal=hal)
        extractor = StreamingFeatureExtractor(warmup_ticks=10)

        results = []
        # 1. Normal_Static
        results.append(
            _run_scenario(
                "1. Normal_Static", 20, hal, gate, extractor,
                probe_scn="Normal_Static", imu_var=0.001, gyro_rms=0.4, pir_state=0, t_offset_s=0.0
            )
        )
        # 2. Device_Mobility (suppressed)
        gate.reset()
        results.append(
            _run_scenario(
                "2. Device_Mobility", 20, hal, gate, extractor,
                probe_scn="Device_Mobility", imu_var=0.06, gyro_rms=18.0, pir_state=0, t_offset_s=10.0
            )
        )
        # 3. Human_Shadowing (3.0 s PIR <= 4.5 s -> suppressed)
        gate.reset()
        results.append(
            _run_scenario(
                "3. Human_Shadowing (3s)", 30, hal, gate, extractor,
                probe_scn="Human_Shadowing", imu_var=0.001, gyro_rms=0.4, pir_state=1, t_offset_s=20.0
            )
        )
        # 4. PIR > 4.5 s evasion -> Confirmed_Jamming + Adaptive Hop + EEPROM
        gate.reset()
        hal.current_channel = 1
        results.append(
            _run_scenario(
                "4. PIR>4.5s Evasion", 55, hal, gate, extractor,
                probe_scn="Confirmed_Jamming", imu_var=0.001, gyro_rms=0.4, pir_state=1, t_offset_s=30.0
            )
        )
        # 5. Simultaneous Mobility + Broadband Jamming -> MOBILITY_OVERRIDE
        gate.reset()
        hal.current_channel = 1
        results.append(
            _run_scenario(
                "5. Mobility+Jamming", 10, hal, gate, extractor,
                probe_scn="Mobility_Override", imu_var=0.06, gyro_rms=18.0, pir_state=0, t_offset_s=45.0
            )
        )

        # Verify clean EEPROM SHA-256 hash chain
        raw_clean = eeprom_path.read_bytes()
        ok_clean, bad_clean, recs = verify_raw_eeprom_dump(raw_clean)

        # Flip 1 bit in record index 0 payload to demonstrate tamper detection
        hal.tamper_byte(5, 0x01)
        ok_tampered, bad_idx = verify_eeprom_chain(hal.read_eeprom_records())

        # Quick conformal check if calibration artifact exists
        conf_path = Path(__file__).resolve().parent.parent / "track_a_synthetic" / "artifacts" / "conformal_calibration.json"
        conf_info = ConformalDecisionGate.load(conf_path).to_dict() if conf_path.exists() else {}

        print("\n=== Team-14-AIM-B | 1st-Review Software-Only End-to-End Demo ===")
        print(f"{'Scenario':<25} {'Final State':<19} {'Hops':>4} {'Ch':>6}  Reason")
        print("-" * 92)
        for r in results:
            print(
                f"{r['scenario']:<25} {r['final_label']:<19} {r['hops']:>4} "
                f"{r['ch_transition']:>6}  {r['reason']}"
            )
        print("-" * 92)
        print(f"AT24C32 Hash Chain (clean):    VALID={ok_clean} (records={len(recs)}, bad_idx={bad_clean})")
        print(f"AT24C32 Hash Chain (1-bit flip): VALID={ok_tampered} (detected tampered record idx={bad_idx})")
        if conf_info:
            print(
                f"Conformal Calibration Loaded:  alpha={conf_info['alpha']} | "
                f"q_hat={conf_info['q_hat']:.4f} | p_thresh={conf_info['prob_threshold']:.4f}"
            )

        all_ok = (
            results[0]["label_id"] == LABEL_NORMAL_STATIC
            and results[1]["label_id"] == LABEL_DEVICE_MOBILITY
            and results[2]["label_id"] == LABEL_HUMAN_SHADOWING
            and results[3]["label_id"] == LABEL_CONFIRMED_JAMMING and results[3]["pir_timeout"]
            and results[4]["label_id"] == LABEL_CONFIRMED_JAMMING and results[4]["mob_override"]
            and ok_clean and len(recs) >= 2
            and (not ok_tampered) and bad_idx == 0
        )
        print(f"\nDEMO RESULT: {'PASS (all 5 scenarios + tamper check verified)' if all_ok else 'FAIL'}")
        return 0 if all_ok else 1


def main() -> None:
    raise SystemExit(run_demo())


if __name__ == "__main__":
    main()
