"""Mülakat sekmesi: demo, video ve kamera."""

from __future__ import annotations

import queue
import time
from datetime import timedelta

import pandas as pd
import streamlit as st

from src.emotion_model import EmotionModel
from src.metrics_calculator import make_row
from src.questions import PRESSURE_AT, PRESSURE_PROMPTS, QUESTIONS
from src.ui.common import init_state
from src.video_input import analyze_video_bytes, question_index

def _questions() -> list[dict]:
    ss = st.session_state
    return QUESTIONS[ss.job][ss.level]


def _durations() -> list[int]:
    ss = st.session_state
    if ss.mode == "Demo" and ss.demo_payload:
        return [int(x) for x in ss.demo_payload["durations"]]
    return [int(q["duration"]) for q in _questions()]


def _window(t: float) -> tuple[int, float, int]:
    durations = _durations()
    acc = 0.0
    for idx, duration in enumerate(durations):
        if t < acc + duration or idx == len(durations) - 1:
            return idx, max(0.0, t - acc), duration
        acc += duration
    return 0, 0.0, durations[0]


def sync_demo() -> None:
    ss = st.session_state
    payload = ss.demo_payload or {"rows": [], "durations": []}
    ss.rows = [row for row in payload["rows"] if float(row["t"]) <= float(ss.played) + 1e-6]
    if ss.level == "Stres":
        acc = 0.0
        for idx, duration in enumerate(payload["durations"]):
            mark = acc + PRESSURE_AT
            if duration > PRESSURE_AT and ss.played >= mark and idx not in ss.pressure_sent:
                ss.pressure_sent.append(idx)
                ss.events.append(
                    {
                        "t": mark,
                        "type": "pressure",
                        "q_idx": idx,
                        "text": PRESSURE_PROMPTS[idx % len(PRESSURE_PROMPTS)],
                    }
                )
            acc += float(duration)
    rows = payload["rows"]
    if rows and ss.played >= float(rows[-1]["t"]):
        ss.status = "done"


def _cursor() -> float:
    ss = st.session_state
    if ss.mode == "Demo":
        return float(ss.played)
    if ss.rows:
        return float(ss.rows[-1]["t"])
    if ss.started_at:
        return max(0.0, time.time() - float(ss.started_at))
    return 0.0


def _note_pressure(t: float) -> None:
    ss = st.session_state
    if ss.level != "Stres":
        return
    acc = 0.0
    for idx, duration in enumerate(_durations()):
        mark = acc + PRESSURE_AT
        if duration > PRESSURE_AT and t >= mark and idx not in ss.pressure_sent:
            ss.pressure_sent.append(idx)
            ss.events.append(
                {
                    "t": mark,
                    "type": "pressure",
                    "q_idx": idx,
                    "text": PRESSURE_PROMPTS[idx % len(PRESSURE_PROMPTS)],
                }
            )
        acc += float(duration)


def show_live_panel() -> None:
    ss = st.session_state
    questions = _questions()
    t = _cursor()
    q_idx, local_t, duration = _window(t)
    question = questions[min(q_idx, len(questions) - 1)]
    left, right = st.columns([1, 1])
    with left:
        st.caption(f"Soru {q_idx + 1} / {len(questions)}")
        st.subheader(question["text"])
        with st.expander("İpucu"):
            st.write(question["hint"])
        remaining = max(0, int(round(duration - local_t)))
        st.metric("Kalan süre", f"{remaining} sn")
        st.progress(min(1.0, local_t / max(duration, 1)))
        if ss.mode == "Demo":
            st.caption("Demo süreleri kısaltılmıştır; yaklaşık 30 saniye soru başınadır.")
        active = [ev for ev in ss.events if ev.get("type") == "pressure" and int(ev.get("q_idx", -1)) == q_idx]
        if ss.level == "Stres" and local_t >= PRESSURE_AT and active:
            st.warning(active[-1]["text"])
    with right:
        face = ss.last_face
        if face is not None:
            st.image(face, caption="Kırpılmış yüz", width=240)
        elif ss.mode == "Demo":
            st.info("Demo serisinde kamera görüntüsü yok. Göstergeler kayıtlı oturumdan geliyor.")
        elif ss.face_missing:
            st.warning("Yüz bulunamadı. Bu kare skora katılmadı. Kadrajı ve ışığı düzelt.")
        else:
            st.info("Yüz bekleniyor.")
        if ss.rows:
            last = ss.rows[-1]
            c1, c2, c3 = st.columns(3)
            c1.metric("Özgüven", f"{float(last['confidence']):.0f}")
            c2.metric("Stres", f"{float(last['stress']):.0f}")
            c3.metric("Göz teması", f"{float(last['eye_contact']) * 100:.0f}")
        else:
            st.caption("Henüz skor yok.")


def _mock_badge() -> None:
    try:
        if EmotionModel().is_mock:
            st.warning("DEMO MODEL — eğitilmiş ağırlık yok. Canlı karelerde skorlar sentetik dağılımdan gelir.")
    except Exception:
        st.warning("DEMO MODEL — duygu modeli yüklenemedi.")


@st.fragment(run_every=timedelta(seconds=1))
def _demo_tick() -> None:
    init_state()
    if st.session_state.mode != "Demo":
        return
    finished_now = False
    if st.session_state.status == "running":
        st.session_state.played = float(st.session_state.played) + 12.0
        sync_demo()
        finished_now = st.session_state.status == "done"
    show_live_panel()
    if st.session_state.status == "done":
        st.success("Demo bitti. Rapor sekmesine geç.")
    if finished_now:
        st.rerun(scope="app")


@st.fragment(run_every=timedelta(seconds=1))
def _camera_tick(cam_queue: queue.Queue) -> None:
    init_state()
    ss = st.session_state
    if ss.mode != "Kamera":
        return
    durations = _durations()
    while ss.status == "running":
        try:
            item = cam_queue.get_nowait()
        except queue.Empty:
            break
        if ss.cam_t0 is None:
            ss.cam_t0 = float(item["perf"])
        perf = float(item["perf"])
        if ss.last_perf is not None and perf <= float(ss.last_perf):
            continue
        ss.last_perf = perf
        t = perf - float(ss.cam_t0)
        if not item.get("found") or item.get("probs") is None:
            ss.face_missing = True
            continue
        ss.face_missing = False
        ss.last_face = item.get("face_rgb")
        ss.rows.append(make_row(t, question_index(t, durations), item["probs"], float(item["eye_contact"])))
        _note_pressure(t)
        if t >= sum(durations):
            ss.status = "done"
    show_live_panel()
    if ss.status == "done":
        st.success("Süre doldu. Rapor sekmesine geç.")


def _run_video() -> None:
    ss = st.session_state
    durations = _durations()
    bar = st.progress(0.0, text="Video analiz ediliyor")

    def tick(value: float) -> None:
        bar.progress(min(1.0, max(0.0, float(value))))

    try:
        frame, message, kind = analyze_video_bytes(bytes(ss.video_bytes), ss.video_name, durations, tick)
    except Exception:
        ss.status = "idle"
        ss.video_processed = True
        st.error("Video işlenemedi. Başka bir kayıt dene veya Demo modunu kullan.")
        return
    finally:
        ss.video_bytes = None
    ss.rows = frame.to_dict("records") if isinstance(frame, pd.DataFrame) else []
    ss.video_processed = True
    ss.video_message = message
    ss.video_kind = kind
    if kind == "error":
        ss.status = "idle"
        st.error(message or "Video açılamadı.")
        return
    if ss.level == "Stres" and ss.rows:
        _note_pressure(float(ss.rows[-1]["t"]))
    ss.status = "done"
    if kind == "warn" and message:
        st.warning(message)


def render_interview() -> None:
    init_state()
    ss = st.session_state
    if ss.status == "idle" and not ss.rows:
        st.info("Mülakat başlamadı. Kurulum sekmesinden seçim yapıp Mülakatı başlat.")
        return
    _mock_badge()
    if ss.mode == "Demo":
        _demo_tick()
        return
    if ss.mode == "Video":
        if ss.status == "running" and not ss.video_processed:
            if not ss.consent:
                st.error("Video analizi için onay gerekli.")
                ss.status = "idle"
                return
            _run_video()
        if ss.video_message and ss.video_kind == "warn":
            st.warning(ss.video_message)
        if ss.rows or ss.status == "done":
            show_live_panel()
            if ss.status == "done" and ss.rows:
                st.success("Video işlendi. Rapor sekmesine geç.")
        return
    if not ss.consent:
        st.error("Kamera için onay kutusunu işaretle.")
        ss.status = "idle"
        return
    try:
        from src.camera_input import set_result_queue, stream_camera
    except Exception:
        st.error("Kamera bileşeni yüklenemedi. Demo veya video modunu kullan.")
        return
    if "cam_queue" not in ss:
        ss.cam_queue = queue.Queue(maxsize=128)
    set_result_queue(ss.cam_queue)
    try:
        secrets = st.secrets
    except Exception:
        secrets = {}
    try:
        ctx = stream_camera(secrets)
    except Exception:
        st.warning("Kamera açılamadı. İzin verilmediyse Demo modu kullanılabilir.")
        ctx = None
    if ctx is None:
        st.warning("Kamera başlatılamadı. İzin penceresini kontrol et veya Demo moduna dön.")
    else:
        state = getattr(ctx, "state", None)
        playing = bool(getattr(state, "playing", False))
        failed = "FAILED" in str(state).upper() or "ERROR" in str(state).upper()
        if failed and not playing:
            st.warning("Kamera izni yok veya bağlantı kurulamadı. Uygulama açık kalır; Demo modunu kullanabilirsin.")
    if ss.status == "running":
        _camera_tick(ss.cam_queue)
    else:
        show_live_panel()
        st.success("Kamera oturumu bitti. Rapor sekmesine geç.")
