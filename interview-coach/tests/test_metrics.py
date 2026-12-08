"""Metrik ve soru sözleşmesi."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.metrics_calculator import (
    coaching_tips,
    confidence_score,
    make_row,
    resilience_seconds,
    session_summary,
    stress_index,
)
from src.questions import JOBS, LEVELS, PRESSURE_AT, PRESSURE_PROMPTS, QUESTIONS


def test_otuz_soru():
    assert len(JOBS) == 3
    assert LEVELS == ["Standart", "Stres"]
    assert PRESSURE_AT == 25
    assert len(PRESSURE_PROMPTS) >= 3
    total = 0
    for job in JOBS:
        for level in LEVELS:
            items = QUESTIONS[job][level]
            assert len(items) == 5
            for item in items:
                assert item["text"] and item["hint"]
                assert 45 <= item["duration"] <= 60
                total += 1
    assert total == 30


def test_skorlar_aralikta():
    rng = np.random.default_rng(1)
    for _ in range(20):
        raw = rng.random(7)
        assert 0 <= confidence_score(raw) <= 100
        assert 0 <= stress_index(raw) <= 100
    neutral = [0, 0, 0, 0, 1, 0, 0]
    assert confidence_score(neutral) == pytest.approx(100)
    assert stress_index(neutral) == pytest.approx(0)


def _frame(ts, stress, eye=0.8):
    rows = []
    for t, value in zip(ts, stress):
        # Stres sütununu doğrudan yaz; olasılıklar özet testinde kullanılmıyor.
        row = make_row(t, 0, [0, 0, 0, 0, 1, 0, 0], eye)
        row["stress"] = float(value)
        rows.append(row)
    return pd.DataFrame(rows)


def test_dayaniklilik_uc_durum():
    recovered = resilience_seconds([0, 1, 2, 3, 4, 5, 6, 7, 8], [30, 40, 70, 80, 55, 40, 40, 40, 40])
    assert recovered == pytest.approx(3.0)
    assert resilience_seconds([0, 1, 2], [10, 20, 30]) is None
    assert resilience_seconds([0, 1, 2, 3, 4], [70, 80, 75, 70, 65]) is None

    ok = session_summary(_frame([0, 1, 2, 3, 4, 5, 6, 7, 8], [30, 40, 70, 80, 55, 40, 40, 40, 40]), [])
    assert ok["recovered"] is True and ok["stable"] is False

    calm = session_summary(_frame([0, 1, 2], [10, 20, 30]), [])
    assert calm["resilience_s"] is None and calm["stable"] is True and calm["recovered"] is False

    stuck = session_summary(_frame([0, 1, 2, 3, 4], [70, 80, 75, 70, 65]), [])
    assert stuck["resilience_s"] is None and stuck["stable"] is False and stuck["recovered"] is False


def test_koc_onerisi_turkce():
    summary = session_summary(_frame([0, 1, 2, 3], [80, 85, 82, 70]), [{"t": 1, "type": "pressure"}])
    tips = coaching_tips(summary, "Stres")
    assert 1 <= len(tips) <= 8
    assert any("Nefes" in tip or "Baskı" in tip for tip in tips)
