"""PDF karne: iki sayfa ve Türkçe glifler."""

import re
from pathlib import Path

import pandas as pd
import pytest

from src.metrics_calculator import coaching_tips, make_row, session_summary
from src.pdf_generator import build_report


def test_iki_sayfa_turkce():
    font = Path(__file__).resolve().parents[1] / "assets" / "DejaVuSans.ttf"
    if not font.is_file():
        pytest.skip("DejaVuSans.ttf yok")
    rows = [make_row(float(i), i // 5, [0.02, 0.01, 0.2, 0.1, 0.5, 0.1, 0.07], 0.7) for i in range(10)]
    df = pd.DataFrame(rows)
    summary = session_summary(df, [])
    tips = coaching_tips(summary, "Standart")
    pdf = build_report(
        summary,
        df,
        tips,
        {
            "job": "Yazılım Mühendisliği",
            "level": "Stres",
            "mode": "Demo",
            "date": "2026-12-08",
            "questions": ["Değerlendirme ışığı ve görüş"],
            "events": [],
        },
    )
    assert pdf.startswith(b"%PDF")
    text = pdf.decode("latin-1", errors="ignore")
    pages = re.findall(r"/Type\s*/Page(?!s)", text)
    assert len(pages) == 2
    assert "DejaVu" in text
