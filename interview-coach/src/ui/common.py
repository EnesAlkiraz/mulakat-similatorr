"""Oturum durumu."""

from __future__ import annotations

import streamlit as st

from src.questions import JOBS, LEVELS


def init_state() -> None:
    ss = st.session_state
    ss.setdefault("status", "idle")
    ss.setdefault("mode", "Demo")
    ss.setdefault("job", JOBS[0])
    ss.setdefault("level", LEVELS[0])
    ss.setdefault("consent", False)
    ss.setdefault("rows", [])
    ss.setdefault("events", [])
    ss.setdefault("played", 0.0)
    ss.setdefault("pressure_sent", [])
    ss.setdefault("started_at", None)
    ss.setdefault("video_bytes", None)
    ss.setdefault("video_name", None)
    ss.setdefault("video_processed", False)
    ss.setdefault("video_message", None)
    ss.setdefault("video_kind", None)
    ss.setdefault("last_face", None)
    ss.setdefault("face_missing", False)
    ss.setdefault("cam_t0", None)
    ss.setdefault("last_perf", None)
    ss.setdefault("demo_payload", None)


def reset_session() -> None:
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    init_state()
    st.rerun()
