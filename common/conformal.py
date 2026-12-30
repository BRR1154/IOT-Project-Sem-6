"""Split-conformal prediction uncertainty gate for 3-way operational jamming decisions.

Calibrates on a held-out validation split using non-conformity score `s_i = 1 - p_hat(y_i)`
at miscoverage rate `alpha = 0.05` (target empirical coverage >= 95%):
    - `NORMAL`:            no jamming class in calibrated prediction set `C(x)`.
    - `SUSPICIOUS_PROBE`:  `C(x)` contains both benign and jamming classes (`|C(x)| > 1`)
                           -> triggers an active ESP32 `SCAN` / 1 s confirmation hold
                           instead of a blind channel hop.
    - `CONFIRMED_JAMMING`: jamming (`3`) is the unambiguous alert class in `C(x)`
                           (subject to Stage-2 context gate + mobility override + PIR timeout).
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from common.schema import LABEL_CONFIRMED_JAMMING

STATE_NORMAL: str = "NORMAL"
STATE_SUSPICIOUS_PROBE: str = "SUSPICIOUS_PROBE"
STATE_CONFIRMED_JAMMING: str = "CONFIRMED_JAMMING"


@dataclasses.dataclass(frozen=True)
class ConformalDecision:
    """3-way uncertainty-aware operational decision returned by `ConformalDecisionGate`."""

    state: str
    pred_set: list[int]
    predicted_class: int
    max_prob: float
    prob_threshold: float
    action: str


class ConformalDecisionGate:
    """Lightweight split-conformal prediction wrapper for Raspberry Pi 3 edge inference."""

    def __init__(
        self,
        q_hat: float,
        alpha: float = 0.05,
        n_cal: int = 0,
        jamming_class_id: int = LABEL_CONFIRMED_JAMMING,
    ) -> None:
        self.q_hat = float(max(0.0, min(1.0, q_hat)))
        self.alpha = float(alpha)
        self.n_cal = int(n_cal)
        self.jamming_class_id = int(jamming_class_id)

    @property
    def prob_threshold(self) -> float:
        """Minimum class probability `1 - q_hat` required for inclusion in `C(x)`."""
        return float(max(0.0, 1.0 - self.q_hat))

    @classmethod
    def fit(
        cls,
        val_probs: np.ndarray,
        val_labels: np.ndarray,
        alpha: float = 0.05,
        jamming_class_id: int = LABEL_CONFIRMED_JAMMING,
    ) -> "ConformalDecisionGate":
        """Compute finite-sample split-conformal quantile `q_hat` on validation split."""
        probs = np.asarray(val_probs, dtype=np.float64)
        y = np.asarray(val_labels, dtype=np.int64)
        if probs.ndim != 2 or len(probs) != len(y) or len(y) == 0:
            raise ValueError("val_probs must be (N, C) matching non-empty val_labels (N,).")

        n = len(y)
        true_probs = probs[np.arange(n), y]
        scores = np.sort(1.0 - np.clip(true_probs, 0.0, 1.0))
        # Finite-sample conformal quantile: ceil((n + 1) * (1 - alpha)) / n
        k = int(math.ceil((n + 1) * (1.0 - alpha)))
        k_idx = min(max(k - 1, 0), n - 1)
        q_hat = float(scores[k_idx])
        return cls(q_hat=q_hat, alpha=alpha, n_cal=n, jamming_class_id=jamming_class_id)

    def prediction_set(self, probs: np.ndarray) -> list[int]:
        """Return calibrated prediction set `C(x)` for a single probability vector.

        When no single class clears `1 - q_hat` (high epistemic uncertainty / borderline
        sample), includes the top-2 candidate classes so the downstream gate triggers
        `SUSPICIOUS_PROBE` instead of forcing an overconfident single-class argmax.
        """
        p = np.asarray(probs, dtype=np.float64).ravel()
        thresh = self.prob_threshold
        cset = [int(i) for i, val in enumerate(p) if val >= thresh]
        if not cset:
            top2 = np.argsort(p)[-2:][::-1]
            cset = [int(i) for i in top2]
        return cset

    def decide(self, probs: np.ndarray) -> ConformalDecision:
        """Return 3-way operational state (`NORMAL`, `SUSPICIOUS_PROBE`, `CONFIRMED_JAMMING`)."""
        p = np.asarray(probs, dtype=np.float64).ravel()
        cset = self.prediction_set(p)
        pred_cls = int(np.argmax(p))
        max_prob = float(p[pred_cls])
        has_jam = self.jamming_class_id in cset
        has_benign = any(c != self.jamming_class_id for c in cset)

        if len(cset) > 1 or (has_jam and has_benign):
            return ConformalDecision(
                state=STATE_SUSPICIOUS_PROBE,
                pred_set=cset,
                predicted_class=pred_cls,
                max_prob=max_prob,
                prob_threshold=self.prob_threshold,
                action="PROBE_SCAN_HOLD_1S",
            )
        if has_jam and not has_benign:
            return ConformalDecision(
                state=STATE_CONFIRMED_JAMMING,
                pred_set=cset,
                predicted_class=pred_cls,
                max_prob=max_prob,
                prob_threshold=self.prob_threshold,
                action="ALERT_CONTEXT_GATE",
            )
        return ConformalDecision(
            state=STATE_NORMAL,
            pred_set=cset,
            predicted_class=pred_cls,
            max_prob=max_prob,
            prob_threshold=self.prob_threshold,
            action="IDLE",
        )

    def evaluate_coverage(self, test_probs: np.ndarray, test_labels: np.ndarray) -> dict[str, Any]:
        """Compute empirical coverage and 3-way routing breakdown on held-out test split."""
        probs = np.asarray(test_probs, dtype=np.float64)
        y = np.asarray(test_labels, dtype=np.int64)
        covered = 0
        set_sizes: list[int] = []
        state_counts = {
            STATE_NORMAL: 0,
            STATE_SUSPICIOUS_PROBE: 0,
            STATE_CONFIRMED_JAMMING: 0,
        }
        for i in range(len(y)):
            dec = self.decide(probs[i])
            if int(y[i]) in dec.pred_set:
                covered += 1
            set_sizes.append(len(dec.pred_set))
            state_counts[dec.state] += 1
        n = max(len(y), 1)
        return {
            "alpha": self.alpha,
            "q_hat": self.q_hat,
            "prob_threshold": self.prob_threshold,
            "n_test": int(len(y)),
            "empirical_coverage": float(covered / n),
            "avg_set_size": float(np.mean(set_sizes)) if set_sizes else 0.0,
            "state_counts": state_counts,
            "suspicious_probe_pct": float(100.0 * state_counts[STATE_SUSPICIOUS_PROBE] / n),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "q_hat": self.q_hat,
            "prob_threshold": self.prob_threshold,
            "n_cal": self.n_cal,
            "jamming_class_id": self.jamming_class_id,
        }

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "ConformalDecisionGate":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            q_hat=float(data["q_hat"]),
            alpha=float(data.get("alpha", 0.05)),
            n_cal=int(data.get("n_cal", 0)),
            jamming_class_id=int(data.get("jamming_class_id", LABEL_CONFIRMED_JAMMING)),
        )
