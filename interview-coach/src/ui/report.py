"""Rapor sekmesi."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.metrics_calculator import empty_frame, resilience_label, session_summary
from src.metrics_calculator import coaching_tips
from src.pdf_generator import build_report
from src.questions import QUESTIONS
from src.ui.common import init_state, reset_session


def _frame() -> pd.DataFrame:
    rows = st.session_state.rows
    if not rows:
        return empty_frame()
    return pd.DataFrame(rows)


def _figure(df: pd.DataFrame, events: list) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["t"], y=df["stress"], name="Stres", line={"color": "#C2364A"}))
    fig.add_trace(go.Scatter(x=df["t"], y=df["confidence"], name="Özgüven", line={"color": "#2F5BEA"}))
    fig.add_trace(
        go.Scatter(x=df["t"], y=df["eye_contact"] * 100.0, name="Göz teması", line={"color": "#16805C"})
    )
    seen = set()
    for q_idx in df["q_idx"].tolist():
        if q_idx in seen:
            continue
        seen.add(q_idx)
        if q_idx == df["q_idx"].iloc[0]:
            continue
        boundary = float(df.loc[df["q_idx"] == q_idx, "t"].iloc[0])
        fig.add_vline(x=boundary, line_dash="dot", line_color="#172033")
    for event in events:
        if event.get("type") == "pressure":
            fig.add_vline(x=float(event["t"]), line_dash="dash", line_color="#B76E00")
    fig.update_layout(
        height=360,
        margin={"l": 24, "r": 16, "t": 24, "b": 24},
        yaxis={"range": [0, 100], "title": "Skor"},
        xaxis={"title": "Saniye"},
        legend={"orientation": "h"},
        paper_bgcolor="#F5F7FA",
        plot_bgcolor="#FFFFFF",
    )
    return fig


def render_report() -> None:
    init_state()
    df = _frame()
    if df.empty:
        st.info("Henüz raporlanacak veri yok. Kurulumdan Demo ile başlayabilirsin.")
        return
    summary = session_summary(df, st.session_state.events)
    tips = coaching_tips(summary, st.session_state.level)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Özgüven", f"{summary['confidence']:.0f}")
    c2.metric("Stres", f"{summary['stress']:.0f}")
    c3.metric("Göz teması", f"{summary['eye_contact']:.0f}")
    c4.metric("Dayanıklılık", resilience_label(summary))
    if summary.get("pressure_peak") is not None:
        recovery = summary.get("pressure_recovery")
        recovery_text = "yok" if recovery is None else f"{recovery:.0f} sn"
        st.caption(f"Baskı sonrası tepe stres: {summary['pressure_peak']:.0f}. Toparlanma: {recovery_text}.")
    st.write(summary["comment"])
    st.plotly_chart(_figure(df, st.session_state.events), width="stretch")
    st.subheader("Koç önerileri")
    for tip in tips:
        st.write("• " + tip)
    questions = [item["text"] for item in QUESTIONS[st.session_state.job][st.session_state.level]]
    meta = {
        "job": st.session_state.job,
        "level": st.session_state.level,
        "mode": st.session_state.mode,
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "questions": questions,
        "events": st.session_state.events,
    }
    try:
        pdf = build_report(summary, df, tips, meta)
        st.download_button("Raporu indir", data=pdf, file_name="mulakat-karnesi.pdf", mime="application/pdf")
    except Exception:
        st.error("PDF hazırlanamadı. assets/DejaVuSans.ttf dosyasını kontrol et.")
    if st.button("Oturumu sil", key="sil-rapor"):
        reset_session()
