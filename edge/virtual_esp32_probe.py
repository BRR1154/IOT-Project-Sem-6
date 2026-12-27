"""Virtual ESP32 passive Wi-Fi CSI & promiscuous probe simulator (software-only).

Replays realistic 10 Hz ESP32 probe JSONL frames matching `firmware/esp32_probe/src/main.cpp`:
    `rssi_dbm`, `rssi_min`, `noise_floor_dbm`, `retry_ratio`, `deauth_cnt`,
    `jitter_ms`, `csi_var`, and `ch_scores: {1, 6, 11}`

Enables full end-to-end Hybrid Mode 1 testing of `edge/pi3_runtime.py` over an
in-memory queue/pipe without physical ESP32 hardware.
100% legal offline simulation only.
"""

from __future__ import annotations

import json
import queue
from typing import Any, Iterator, Optional

import numpy as np


def generate_probe_frame(
    *,
    t_ms: int,
    ch: int = 1,
    scenario: str = "Normal_Static",
    rng: Optional[np.random.Generator] = None,
    tick_idx: int = 0,
) -> dict[str, Any]:
    """Generate a single passive ESP32 probe JSON telemetry dict."""
    g = rng if rng is not None else np.random.default_rng(tick_idx)
    deauth_cnt = 0
    ch_scores = {1: 92.0, 6: 94.0, 11: 93.0}

    if scenario == "Normal_Static":
        rssi = -58.0 + float(g.normal(0.0, 0.7))
        nf = -92.0 + float(g.normal(0.0, 0.4))
        retry = float(np.clip(0.03 + g.normal(0.0, 0.01), 0.0, 1.0))
        jitter = float(max(0.4, 2.0 + g.normal(0.0, 0.4)))
        csi_var = float(max(0.005, 0.04 + g.normal(0.0, 0.008)))
    elif scenario == "Device_Mobility":
        fade = 9.0 * (0.5 + 0.5 * np.sin(0.9 * tick_idx * 0.1))
        rssi = -58.0 - fade + float(g.normal(0.0, 1.2))
        nf = -92.0 + float(g.normal(0.0, 0.5))
        retry = float(np.clip(0.14 + g.normal(0.0, 0.03), 0.0, 1.0))
        jitter = float(max(1.0, 7.5 + g.normal(0.0, 1.5)))
        csi_var = float(max(0.02, 0.28 + g.normal(0.0, 0.04)))
    elif scenario == "Human_Shadowing":
        rssi = -69.5 + float(g.normal(0.0, 0.9))
        nf = -92.0 + float(g.normal(0.0, 0.4))
        retry = float(np.clip(0.12 + g.normal(0.0, 0.025), 0.0, 1.0))
        jitter = float(max(1.0, 6.0 + g.normal(0.0, 1.2)))
        csi_var = float(max(0.02, 0.19 + g.normal(0.0, 0.03)))
    elif scenario in ("Confirmed_Jamming", "Constant_Jamming", "Mobility_Override"):
        rssi = -60.5 + float(g.normal(0.0, 1.0))
        nf = -67.0 + float(g.normal(0.0, 0.8))  # +25 dB noise rise!
        retry = float(np.clip(0.82 + g.normal(0.0, 0.04), 0.0, 1.0))
        jitter = float(max(5.0, 88.0 + g.normal(0.0, 8.0)))
        csi_var = float(max(0.05, 0.62 + g.normal(0.0, 0.06)))
        ch_scores = {1: 12.0, 6: 91.0, 11: 93.0}
    elif scenario == "Sweeping_Jamming":
        # Sequentially degrades Ch 1 -> Ch 6 -> Ch 11 every ~1.5 s (15 ticks)
        phase = (tick_idx // 15) % 3
        active_ch = (1, 6, 11)[phase]
        ch_scores = {1: 92.0, 6: 92.0, 11: 92.0}
        ch_scores[active_ch] = 28.0
        on_home = active_ch == ch
        rssi = -60.0 + float(g.normal(0.0, 1.0))
        nf = (-69.0 if on_home else -91.5) + float(g.normal(0.0, 0.8))
        retry = float(np.clip((0.78 if on_home else 0.05) + g.normal(0.0, 0.03), 0.0, 1.0))
        jitter = float(max(1.0, (75.0 if on_home else 2.5) + g.normal(0.0, 4.0)))
        csi_var = float(max(0.01, (0.55 if on_home else 0.05) + g.normal(0.0, 0.03)))
    else:
        raise ValueError(f"Unknown virtual probe scenario: '{scenario}'")

    return {
        "t_ms": int(t_ms),
        "ch": int(ch),
        "rssi_dbm": round(rssi, 2),
        "rssi_min": round(rssi - abs(float(g.normal(2.5, 0.8))), 2),
        "noise_floor_dbm": round(nf, 2),
        "retry_ratio": round(retry, 4),
        "deauth_cnt": int(deauth_cnt),
        "jitter_ms": round(jitter, 2),
        "csi_var": round(csi_var, 5),
        "ch_scores": {str(k): round(float(v), 1) for k, v in ch_scores.items()},
    }


class VirtualEsp32ProbeClient:
    """Drop-in queue/pipe simulator matching `Esp32ProbeClient.read_latest()`."""

    def __init__(
        self,
        scenario_schedule: Optional[list[tuple[str, int]]] = None,
        seed: int = 42,
    ) -> None:
        self._rng = np.random.default_rng(seed)
        self._queue: queue.Queue[str] = queue.Queue()
        self._last_frame: Optional[dict[str, Any]] = None
        self.home_channel: int = 1
        self.scan_requests: int = 0
        self._tick: int = 0

        if scenario_schedule:
            t_ms = 0
            for scn_name, n_ticks in scenario_schedule:
                for _ in range(n_ticks):
                    frame = generate_probe_frame(
                        t_ms=t_ms, ch=self.home_channel, scenario=scn_name, rng=self._rng, tick_idx=self._tick
                    )
                    self._queue.put(json.dumps(frame))
                    t_ms += 100
                    self._tick += 1

    def enqueue_jsonl(self, line: str) -> None:
        self._queue.put(line)

    def read_latest(self) -> Optional[dict[str, Any]]:
        if not self._queue.empty():
            raw = self._queue.get_nowait()
            parsed = json.loads(raw)
            self._last_frame = parsed
            return parsed
        return self._last_frame

    def iter_frames(self, scenario: str, count: int) -> Iterator[str]:
        for i in range(count):
            yield json.dumps(
                generate_probe_frame(
                    t_ms=i * 100, ch=self.home_channel, scenario=scenario, rng=self._rng, tick_idx=i
                )
            )

    def request_scan(self) -> None:
        self.scan_requests += 1

    def close(self) -> None:
        pass
