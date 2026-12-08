"""Yapay zekâ destekli mülakat simülatörü."""

from __future__ import annotations

import streamlit as st

from src.ui.common import init_state
from src.ui.interview import render_interview
from src.ui.model_tab import render_model_tab
from src.ui.report import render_report
from src.ui.setup import render_setup

st.set_page_config(page_title="Mülakat Simülatörü", layout="wide")
init_state()

st.title("Yapay Zekâ Destekli Mülakat Simülatörü")
st.caption(
    "Koçluk amaçlıdır; tanı koymaz. Duygu tahmini kesin değildir. "
    "Canlı görüntü ve video analiz için sunucuya gider, oturum bitince saklanmaz."
)

kurulum, mulakat, rapor, model = st.tabs(
    ["Kurulum", "Mülakat", "Rapor", "Model ve performans"]
)
with kurulum:
    render_setup()
with mulakat:
    render_interview()
with rapor:
    render_report()
with model:
    render_model_tab()
