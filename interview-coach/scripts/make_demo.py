"""Sabit tohumlu demo oturumu: 5 soru, yaklaşık 150 sn, stres tepesi ve toparlanma."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.metrics_calculator import confidence_score, stress_index

OUT = ROOT / "assets" / "demo_session.json"
DURATIONS = [30, 30, 30, 30, 30]
CALM = np.array([0.02, 0.01, 0.04, 0.16, 0.68, 0.05, 0.04], dtype=float)
PEAK = np.array([0.00, 0.00, 0.95, 0.01, 0.01, 0.02, 0.01], dtype=float)


def _mix(t: float) -> float:
    knots = [
        (0.0, 0.02),
        (16.0, 0.06),
        (30.0, 0.20),
        (38.0, 1.00),
        (56.0, 0.95),
        (68.0, 0.04),
        (100.0, 0.08),
        (114.0, 1.00),
        (128.0, 0.70),
        (142.0, 0.05),
        (150.0, 0.04),
    ]
    if t <= knots[0][0]:
        return knots[0][1]
    for (t0, v0), (t1, v1) in zip(knots, knots[1:]):
        if t <= t1:
            span = t1 - t0
            if span <= 0:
                return v1
            return v0 + (v1 - v0) * ((t - t0) / span)
    return knots[-1][1]


def build_rows(dt: float = 0.5) -> list[dict]:
    rng = np.random.default_rng(7)
    rows = []
    t = 0.0
    while t < 150.0 - 1e-9:
        alpha = float(np.clip(_mix(t), 0.0, 1.0))
        probs = (1.0 - alpha) * CALM + alpha * PEAK
        probs = probs / probs.sum()
        probs = np.clip(probs + rng.normal(0.0, 0.004, size=7), 1e-6, None)
        probs = probs / probs.sum()
        q_idx = min(int(t // 30), 4)
        eye = float(np.clip(0.84 - 0.55 * alpha + float(rng.normal(0, 0.02)), 0.05, 0.98))
        row = {
            "t": round(t, 3),
            "q_idx": q_idx,
            "confidence": confidence_score(probs),
            "stress": stress_index(probs),
            "eye_contact": eye,
        }
        for name, value in zip(
            ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"], probs
        ):
            row[name] = float(value)
        rows.append(row)
        t += dt
    return rows


def write_demo(path: Path = OUT) -> Path:
    payload = {"seed": 7, "durations": DURATIONS, "rows": build_rows()}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


if __name__ == "__main__":
    target = write_demo()
    print(target)
