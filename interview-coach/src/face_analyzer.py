"""Yüz kırpma, baş duruşu ve göz teması. MediaPipe yoksa Haar yedeği."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
_TASK = _ROOT / "models" / "face_landmarker.task"
_MODEL_POINTS = np.array(
    [
        (0.0, 0.0, 0.0),
        (0.0, -330.0, -65.0),
        (-225.0, 170.0, -135.0),
        (225.0, 170.0, -135.0),
        (-150.0, -150.0, -125.0),
        (150.0, -150.0, -125.0),
    ],
    dtype=np.float64,
)
_PNP_INDEXES = (1, 152, 33, 263, 61, 291)
_LEFT_EYE = (33, 133, 159, 145, 158, 153)
_RIGHT_EYE = (263, 362, 386, 374, 385, 380)
_LEFT_IRIS = 468
_RIGHT_IRIS = 473


@dataclass
class FaceResult:
    found: bool
    face_rgb: np.ndarray | None
    bbox: tuple | None
    eye_contact: float
    yaw: float
    pitch: float


def _empty() -> FaceResult:
    return FaceResult(False, None, None, 0.0, 0.0, 0.0)


def _crop(frame_bgr: np.ndarray, x: int, y: int, w: int, h: int) -> np.ndarray | None:
    height, width = frame_bgr.shape[:2]
    pad_x = int(round(w * 0.20))
    pad_y = int(round(h * 0.20))
    x0 = max(0, x - pad_x)
    y0 = max(0, y - pad_y)
    x1 = min(width, x + w + pad_x)
    y1 = min(height, y + h + pad_y)
    crop = frame_bgr[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb, (96, 96), interpolation=cv2.INTER_AREA)


class FaceAnalyzer:
    def __init__(self):
        self._backend = "haar"
        self._mesh = None
        self._cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self._try_mediapipe()

    def _try_mediapipe(self) -> None:
        try:
            import mediapipe as mp

            if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
                self._mesh = mp.solutions.face_mesh.FaceMesh(
                    static_image_mode=False,
                    max_num_faces=1,
                    refine_landmarks=True,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
                self._backend = "solutions"
                return
        except Exception:
            self._mesh = None
        if not _TASK.is_file():
            return
        try:
            import mediapipe as mp
            from mediapipe.tasks.python.core import base_options as base_opt
            from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions

            options = FaceLandmarkerOptions(
                base_options=base_opt.BaseOptions(model_asset_path=str(_TASK)),
                num_faces=1,
                output_facial_transformation_matrixes=False,
            )
            self._mesh = FaceLandmarker.create_from_options(options)
            self._mp = mp
            self._backend = "tasks"
        except Exception:
            self._mesh = None
            self._backend = "haar"

    def close(self) -> None:
        close = getattr(self._mesh, "close", None)
        if callable(close):
            close()

    def analyze(self, frame_bgr) -> FaceResult:
        try:
            frame = np.asarray(frame_bgr)
            if frame.ndim != 3 or frame.shape[2] < 3 or frame.size == 0:
                return _empty()
            if self._backend == "solutions":
                found = self._from_solutions(frame)
            elif self._backend == "tasks":
                found = self._from_tasks(frame)
            else:
                found = None
            if found is not None:
                return found
            return self._from_haar(frame)
        except Exception:
            return _empty()

    def _from_solutions(self, frame: np.ndarray) -> FaceResult | None:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self._mesh.process(rgb)
        landmarks = getattr(result, "multi_face_landmarks", None)
        if not landmarks:
            return None
        return self._from_landmarks(frame, landmarks[0].landmark)

    def _from_tasks(self, frame: np.ndarray) -> FaceResult | None:
        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._mesh.detect(image)
        faces = getattr(result, "face_landmarks", None)
        if not faces:
            return None
        return self._from_landmarks(frame, faces[0])

    def _from_landmarks(self, frame: np.ndarray, landmarks) -> FaceResult | None:
        height, width = frame.shape[:2]
        xs = [float(lm.x) * width for lm in landmarks]
        ys = [float(lm.y) * height for lm in landmarks]
        x0, x1 = int(np.floor(min(xs))), int(np.ceil(max(xs)))
        y0, y1 = int(np.floor(min(ys))), int(np.ceil(max(ys)))
        bbox = (max(0, x0), max(0, y0), max(1, x1 - x0), max(1, y1 - y0))
        face = _crop(frame, *bbox)
        if face is None:
            return None
        yaw, pitch = self._pose(landmarks, width, height)
        eye = self._eye_contact(landmarks, width, yaw, pitch)
        return FaceResult(True, face, bbox, eye, yaw, pitch)

    def _pose(self, landmarks, width: int, height: int) -> tuple[float, float]:
        if len(landmarks) <= max(_PNP_INDEXES):
            return 0.0, 0.0
        image_points = np.array(
            [(float(landmarks[i].x) * width, float(landmarks[i].y) * height) for i in _PNP_INDEXES],
            dtype=np.float64,
        )
        focal = float(width)
        camera = np.array(
            [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        ok, rvec, _tvec = cv2.solvePnP(
            _MODEL_POINTS,
            image_points,
            camera,
            np.zeros((4, 1)),
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            return 0.0, 0.0
        matrix, _ = cv2.Rodrigues(rvec)
        angles, *_rest = cv2.RQDecomp3x3(matrix)
        pitch = float(angles[0])
        yaw = float(angles[1])
        if not np.isfinite(yaw) or not np.isfinite(pitch):
            return 0.0, 0.0
        return yaw, pitch

    def _eye_contact(self, landmarks, width: int, yaw: float, pitch: float) -> float:
        pose_ok = abs(yaw) < 15.0 and abs(pitch) < 12.0
        if len(landmarks) <= _RIGHT_IRIS:
            return 0.0
        left = self._iris_ratio(landmarks, width, _LEFT_IRIS, _LEFT_EYE)
        right = self._iris_ratio(landmarks, width, _RIGHT_IRIS, _RIGHT_EYE)
        iris_ok = 0.35 <= left <= 0.65 and 0.35 <= right <= 0.65
        if pose_ok and iris_ok:
            return 1.0
        # Koşul tutmuyorsa yakınlığı 0-1 arası göster; tam teması iddia etme.
        pose_score = max(0.0, 1.0 - max(abs(yaw) / 15.0, abs(pitch) / 12.0))
        iris_score = max(0.0, 1.0 - (abs(left - 0.5) + abs(right - 0.5)))
        return float(np.clip(0.5 * pose_score + 0.5 * iris_score, 0.0, 0.99))

    def _iris_ratio(self, landmarks, width: int, iris_idx: int, eye_idxs: tuple[int, ...]) -> float:
        xs = [float(landmarks[i].x) * width for i in eye_idxs]
        span = max(xs) - min(xs)
        if span < 1.0:
            return 0.5
        return (float(landmarks[iris_idx].x) * width - min(xs)) / span

    def _from_haar(self, frame: np.ndarray) -> FaceResult:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self._cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))
        if len(faces) == 0:
            return _empty()
        x, y, w, h = max(faces, key=lambda item: int(item[2]) * int(item[3]))
        face = _crop(frame, int(x), int(y), int(w), int(h))
        if face is None:
            return _empty()
        return FaceResult(True, face, (int(x), int(y), int(w), int(h)), 0.5, 0.0, 0.0)
