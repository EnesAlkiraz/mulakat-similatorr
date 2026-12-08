"""İki sayfalık Türkçe PDF karne. Dosyaya yazılmaz."""

from __future__ import annotations

import sys
from io import BytesIO
from pathlib import Path

import pandas as pd
from fpdf import FPDF

from src.metrics_calculator import resilience_label

_FONT = Path(__file__).resolve().parent.parent / "assets" / "DejaVuSans.ttf"


def _prepare_matplotlib():
    import matplotlib

    if "matplotlib.pyplot" not in sys.modules:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _chart_png(df: pd.DataFrame, events: list) -> bytes:
    plt = _prepare_matplotlib()
    fig, ax = plt.subplots(figsize=(7.4, 2.8), dpi=120)
    ax.plot(df["t"], df["stress"], color="#C2364A", label="Stres", linewidth=1.6)
    ax.plot(df["t"], df["confidence"], color="#2F5BEA", label="Özgüven", linewidth=1.6)
    ax.plot(df["t"], df["eye_contact"] * 100.0, color="#16805C", label="Göz teması", linewidth=1.6)
    if not df.empty:
        for q_idx in sorted(df["q_idx"].unique())[1:]:
            boundary = float(df.loc[df["q_idx"] == q_idx, "t"].iloc[0])
            ax.axvline(boundary, color="#172033", linestyle=":", linewidth=0.8)
    for event in events or []:
        if event.get("type") == "pressure":
            ax.axvline(float(event["t"]), color="#B76E00", linestyle="--", linewidth=0.9)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Saniye")
    ax.set_ylabel("Skor")
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    fig.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def _score_line(summary: dict) -> list[tuple[str, str]]:
    peak = summary.get("pressure_peak")
    peak_text = "—" if peak is None else f"{float(peak):.0f}"
    return [
        ("Özgüven", f"{float(summary.get('confidence', 0)):.0f}"),
        ("Stres", f"{float(summary.get('stress', 0)):.0f}"),
        ("Göz teması", f"{float(summary.get('eye_contact', 0)):.0f}"),
        ("Dayanıklılık", resilience_label(summary)),
        ("Baskı sonrası tepe stres", peak_text),
    ]


class _Report(FPDF):
    def footer(self):
        self.set_y(-12)
        self.set_font("DejaVu", size=8)
        self.set_text_color(80, 90, 110)
        self.cell(0, 8, "Koçluk belgesidir. Tanı koymaz. Duygu tahmini kesin değildir.", align="L")


def build_report(summary: dict, df: pd.DataFrame, tips: list[str], meta: dict) -> bytes:
    if not _FONT.is_file():
        raise FileNotFoundError("assets/DejaVuSans.ttf eksik. Türkçe karakterler için bu font gerekli.")
    pdf = _Report(format="A4")
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.add_font("DejaVu", "", str(_FONT))
    pdf.set_text_color(23, 32, 51)

    pdf.add_page()
    pdf.set_font("DejaVu", size=18)
    pdf.cell(0, 12, "Mülakat karnesi", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("DejaVu", size=11)
    pdf.multi_cell(
        0,
        7,
        (
            f"Meslek: {meta.get('job', '—')}\n"
            f"Seviye: {meta.get('level', '—')}    Mod: {meta.get('mode', '—')}\n"
            f"Tarih: {meta.get('date', '—')}"
        ),
    )
    pdf.ln(2)
    pdf.set_font("DejaVu", size=12)
    pdf.cell(0, 8, "Skorlar", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("DejaVu", size=11)
    for label, value in _score_line(summary):
        pdf.set_fill_color(245, 247, 250)
        pdf.cell(120, 8, label, border=0, fill=True)
        pdf.cell(60, 8, value, border=0, fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)
    pdf.set_font("DejaVu", size=12)
    pdf.cell(0, 8, "Genel yorum", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("DejaVu", size=11)
    pdf.multi_cell(0, 7, str(summary.get("comment") or "Yorum yok."))
    pdf.ln(2)
    pdf.multi_cell(
        0,
        7,
        "Etik not: Değerlendirme ışığı bir tanıdır. Görüş, İş ve kişisel veri saklanmaz; "
        "sonuç koçluk içindir, klinik veya işe alım kararı değildir.",
    )

    pdf.add_page()
    pdf.set_font("DejaVu", size=14)
    pdf.cell(0, 10, "Soru bazlı özet", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("DejaVu", size=9)
    questions = list(meta.get("questions") or [])
    headers = ["Soru", "Özgüven", "Stres", "Göz"]
    widths = [110, 25, 25, 25]
    for header, width in zip(headers, widths):
        pdf.cell(width, 7, header, border=1)
    pdf.ln()
    for item in summary.get("questions") or []:
        q_idx = int(item["q_idx"])
        title = questions[q_idx] if q_idx < len(questions) else f"Soru {q_idx + 1}"
        title = title.replace("\n", " ")
        if len(title) > 70:
            title = title[:67] + "..."
        pdf.cell(widths[0], 7, f"{q_idx + 1}. {title}", border=1)
        pdf.cell(widths[1], 7, f"{item['confidence']:.0f}", border=1)
        pdf.cell(widths[2], 7, f"{item['stress']:.0f}", border=1)
        pdf.cell(widths[3], 7, f"{item['eye_contact']:.0f}", border=1, new_x="LMARGIN", new_y="NEXT")
    if df is not None and not df.empty:
        png = _chart_png(df, list(meta.get("events") or []))
        pdf.ln(4)
        pdf.image(BytesIO(png), w=180)
    pdf.ln(4)
    pdf.set_x(pdf.l_margin)
    pdf.set_font("DejaVu", size=12)
    pdf.cell(pdf.epw, 8, "Koç önerileri", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("DejaVu", size=11)
    for tip in tips:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, 7, f"- {tip}")
    return bytes(pdf.output())
