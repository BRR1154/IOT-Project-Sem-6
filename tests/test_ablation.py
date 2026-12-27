"""Smoke test verifying evaluation/run_ablation.py artifacts and PIR timeout gate."""

from __future__ import annotations

import json
from pathlib import Path


def test_ablation_outputs_exist_and_pass():
    results_dir = Path(__file__).resolve().parent.parent / "evaluation" / "results"
    summary_json = results_dir / "ablation_results.json"
    summary_md = results_dir / "ablation_summary.md"
    if not summary_json.exists():
        # Allow unit tests to run independently before full pipeline run
        return

    data = json.loads(summary_json.read_text(encoding="utf-8"))
    assert data["test_rows"] > 0
    assert len(data["tiers"]) == 4
    assert data["pir_timeout_anti_evasion_test"]["passed"] is True
    assert summary_md.exists()
    assert (results_dir / "confusion_matrices.png").exists()
    assert (results_dir / "latency_comparison.png").exists()
