"""Video dosyasından yüz analizi. Geçici dosya iş bitince silinir."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import cv2
import pandas as pd

from src.emotion_model import EmotionModel
from src.face_analyzer import FaceAnalyzer
from src.metrics_calculator import empty_frame, make_row

MAX_BYTES = 100 * 1024 * 1024
MAX_SECONDS = 6 * 60
ALLOWED = {".mp4", ".mov"}


def validate_name_size(name: str, size: int) -> str | None:
    ext = Path(name or "").suffix.lower()
    if ext not in ALLOWED:
        return "Yalnızca mp4 veya mov yüklenebilir."
    if size <= 0:
        return "Dosya boş görünüyor."
    if size > MAX_BYTES:
        return "Dosya 100 MB sınırını aşıyor."
    return None


def exceeds_duration(frame_count: float, fps: float, limit: float = MAX_SECONDS) -> bool:
    if fps <= 0 or frame_count <= 0:
        return False
    return (frame_count / fps) > (limit + 0.5)


def question_index(t: float, durations: list[int]) -> int:
    if not durations:
        return 0
    acc = 0.0
    for idx, duration in enumerate(durations):
        acc += float(duration)
        if t < acc:
            return idx
    return len(durations) - 1


def analyze_video_bytes(
    data: bytes,
    name: str,
    durations: list[int],
    progress=None,
    model: EmotionModel | None = None,
    analyzer: FaceAnalyzer | None = None,
) -> tuple[pd.DataFrame, str | None, str]:
    """Dönüş: tablo, mesaj, tür (ok / warn / error)."""
    err = validate_name_size(name, len(data))
    if err:
        return empty_frame(), err, "error"
    suffix = Path(name).suffix.lower()
    handle = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    path = handle.name
    try:
        handle.write(data)
        handle.close()
        return _analyze_path(path, durations, progress, model, analyzer)
    except Exception:
        return empty_frame(), "Video işlenemedi. Dosya biçimini kontrol edin.", "error"
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def _analyze_path(path, durations, progress, model, analyzer) -> tuple[pd.DataFrame, str | None, str]:
    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            return empty_frame(), "Video açılamadı. Dosya bozuk olabilir.", "error"
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        if fps < 1.0 or fps > 240.0:
            fps = 25.0
        if exceeds_duration(frames, fps):
            return empty_frame(), "Video 6 dakikadan uzun. Daha kısa bir kayıt yükleyin.", "error"
        model = model or EmotionModel()
        analyzer = analyzer or FaceAnalyzer()
        model.reset()
        rows = []
        index = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if index % 3 == 0:
                t = index / fps
                if t > MAX_SECONDS:
                    break
                found = analyzer.analyze(frame)
                if found.found and found.face_rgb is not None:
                    probs = model.predict_smoothed(found.face_rgb)
                    rows.append(make_row(t, question_index(t, durations), probs, found.eye_contact))
            index += 1
            if progress and frames > 0 and index % 15 == 0:
                progress(min(1.0, index / frames))
        if progress:
            progress(1.0)
        frame_df = pd.DataFrame(rows) if rows else empty_frame()
        if frame_df.empty:
            return frame_df, "Videoda yüz bulunamadı. Işığı ve kadrajı kontrol edin.", "warn"
        return frame_df, None, "ok"
    finally:
        cap.release()
        close = getattr(analyzer, "close", None)
        if callable(close):
            close()
