"""Tests for VirtualEsp32ProbeClient, multi-channel sweeping refiner, and hybrid runtime integration."""

from __future__ import annotations

from common.features import refine_sweeping_from_probe
from edge.pi3_runtime import run_runtime
from edge.virtual_esp32_probe import VirtualEsp32ProbeClient, generate_probe_frame


def test_sweeping_refiner_upgrades_sequential_multichannel_drops():
    # Sequential drop across Ch 1 -> Ch 6 -> Ch 11 upgrades to "sweeping"
    sweep_hist = [
        {1: 92.0, 6: 92.0, 11: 92.0},
        {1: 30.0, 6: 92.0, 11: 92.0},
        {1: 92.0, 6: 25.0, 11: 92.0},
        {1: 92.0, 6: 92.0, 11: 28.0},
    ]
    assert refine_sweeping_from_probe("intermittent_or_sweeping", sweep_hist) == "sweeping"

    # Fixed single-channel periodic drop stays "intermittent_or_sweeping"
    periodic_hist = [
        {1: 92.0, 6: 92.0, 11: 92.0},
        {1: 22.0, 6: 92.0, 11: 92.0},
        {1: 92.0, 6: 92.0, 11: 92.0},
        {1: 24.0, 6: 92.0, 11: 92.0},
    ]
    assert refine_sweeping_from_probe("intermittent_or_sweeping", periodic_hist) == "intermittent_or_sweeping"

    # Constant or reactive labels are untouched
    assert refine_sweeping_from_probe("constant", sweep_hist) == "constant"
    assert refine_sweeping_from_probe("reactive", sweep_hist) == "reactive"


def test_virtual_esp32_probe_drives_pi3_runtime():
    probe = VirtualEsp32ProbeClient(
        scenario_schedule=[
            ("Normal_Static", 15),
            ("Confirmed_Jamming", 25),
        ],
        seed=7,
    )
    frame = generate_probe_frame(t_ms=0, ch=1, scenario="Sweeping_Jamming", tick_idx=0)
    assert set(frame.keys()) >= {"rssi_dbm", "noise_floor_dbm", "retry_ratio", "deauth_cnt", "csi_var", "ch_scores"}

    logs = run_runtime(mode="demo", ticks=40, track="hybrid", probe_override=probe)
    assert len(logs) == 40
    # Verify final stage ran through normal demo path without error
    assert logs[-1]["label"] in {"Normal_Static", "Device_Mobility", "Human_Shadowing", "Confirmed_Jamming"}
