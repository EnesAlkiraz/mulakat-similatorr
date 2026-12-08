"""Kurulum sekmesi."""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from src.questions import JOBS, LEVELS
from src.ui.common import init_state
from src.video_input import validate_name_size

_DEMO = Path(__file__).resolve().parents[2] / "assets" / "demo_session.json"


def _load_demo() -> dict:
    if not _DEMO.is_file():
        from scripts.make_demo import write_demo

        write_demo(_DEMO)
    return json.loads(_DEMO.read_text(encoding="utf-8"))


def render_setup() -> None:
    init_state()
    ss = st.session_state
    if ss.status == "running":
        st.info("Mülakat sürüyor. Bitirmek veya temizlemek için oturumu sil.")
    job = st.selectbox("Meslek", JOBS, index=JOBS.index(ss.job) if ss.job in JOBS else 0)
    level = st.selectbox("Seviye", LEVELS, index=LEVELS.index(ss.level) if ss.level in LEVELS else 0)
    mode = st.radio("Girdi", ["Demo", "Video", "Kamera"], horizontal=True, index=["Demo", "Video", "Kamera"].index(ss.mode) if ss.mode in ["Demo", "Video", "Kamera"] else 0)
    st.caption("Demo internet ve kamera olmadan da karnesi üretir. Video ve kamera için onay gerekir.")
    consent = st.checkbox(
        "Görüntünün bu oturumda analiz edilmesini onaylıyorum. Kalıcı kayıt tutulmaz.",
        value=bool(ss.consent),
    )
    upload = None
    if mode == "Video":
        upload = st.file_uploader("Video (mp4 veya mov, en çok 100 MB ve 6 dakika)", type=["mp4", "mov"])
    col1, col2 = st.columns(2)
    with col1:
        start = st.button("Mülakatı başlat", type="primary", disabled=ss.status == "running")
    with col2:
        if st.button("Oturumu sil"):
            from src.ui.common import reset_session

            reset_session()
    if not start:
        return
    if mode != "Demo" and not consent:
        st.error("Kamera veya video için onay kutusu gerekli.")
        return
    if mode == "Video":
        if upload is None:
            st.error("Önce bir video seç.")
            return
        raw = upload.getvalue()
        err = validate_name_size(upload.name, len(raw))
        if err:
            st.error(err)
            return
        ss.video_bytes = raw
        ss.video_name = upload.name
        ss.video_processed = False
    ss.job = job
    ss.level = level
    ss.mode = mode
    ss.consent = consent
    ss.rows = []
    ss.events = []
    ss.pressure_sent = []
    ss.last_face = None
    ss.face_missing = False
    ss.cam_t0 = None
    ss.last_perf = None
    ss.video_message = None
    if mode == "Demo":
        try:
            ss.demo_payload = _load_demo()
        except Exception:
            st.error("Demo verisi okunamadı.")
            return
        ss.played = 8.0
        from src.ui.interview import sync_demo

        sync_demo()
    else:
        ss.played = 0.0
    import time

    ss.started_at = time.time()
    ss.status = "running"
    st.success("Mülakat başladı. Mülakat sekmesine geç.")
    st.rerun()
