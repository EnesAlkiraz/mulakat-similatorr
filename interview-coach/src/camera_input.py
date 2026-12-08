"""Canlı kamera. Analiz sonucu kuyruğa yazılır, session_state'e dokunulmaz."""

from __future__ import annotations

import queue
import time

from src.emotion_model import EmotionModel
from src.face_analyzer import FaceAnalyzer

_QUEUE: queue.Queue | None = None


def set_result_queue(out: queue.Queue) -> None:
    global _QUEUE
    _QUEUE = out


def ice_servers(secrets) -> list[dict]:
    servers = [{"urls": ["stun:stun.l.google.com:19302"]}]
    try:
        turn = secrets["turn"]
        if turn:
            servers.append(dict(turn))
    except Exception:
        pass
    return servers


def _processor_cls():
    from streamlit_webrtc import VideoProcessorBase

    class InterviewProcessor(VideoProcessorBase):
        def __init__(self):
            self.out_q = _QUEUE if _QUEUE is not None else queue.Queue(maxsize=32)
            self.analyzer = FaceAnalyzer()
            self.model = EmotionModel()
            self.model.reset()
            self.n = 0

        def recv(self, frame):
            import av

            self.n += 1
            image = frame.to_ndarray(format="bgr24")
            if self.n % 3 == 0:
                self._analyze(image)
            return av.VideoFrame.from_ndarray(image, format="bgr24")

        def _analyze(self, image) -> None:
            try:
                found = self.analyzer.analyze(image)
                payload = {
                    "perf": time.perf_counter(),
                    "found": bool(found.found and found.face_rgb is not None),
                    "face_rgb": None if not found.found else found.face_rgb,
                    "eye_contact": float(found.eye_contact),
                    "probs": None,
                }
                if payload["found"]:
                    payload["probs"] = self.model.predict_smoothed(found.face_rgb).tolist()
                    x, y, w, h = found.bbox
                    import cv2

                    cv2.rectangle(image, (x, y), (x + w, y + h), (47, 91, 234), 2)
                self._put(payload)
            except Exception:
                self._put({"perf": time.perf_counter(), "found": False, "face_rgb": None, "probs": None, "eye_contact": 0.0})

        def _put(self, payload: dict) -> None:
            try:
                self.out_q.put_nowait(payload)
            except queue.Full:
                try:
                    self.out_q.get_nowait()
                except queue.Empty:
                    return
                try:
                    self.out_q.put_nowait(payload)
                except queue.Full:
                    return

    return InterviewProcessor


def stream_camera(secrets):
    """İzin reddedilirse bileşen kendi hata durumuna düşer; burada exception yutulur."""
    from streamlit_webrtc import WebRtcMode, webrtc_streamer

    try:
        return webrtc_streamer(
            key="mulakat-kamera",
            mode=WebRtcMode.SENDRECV,
            video_processor_factory=_processor_cls(),
            media_stream_constraints={"video": True, "audio": False},
            rtc_configuration={"iceServers": ice_servers(secrets)},
            async_processing=True,
        )
    except Exception:
        return None
