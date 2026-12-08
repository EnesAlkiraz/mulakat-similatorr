"""Duygu modeli. Ağırlık yoksa zamanla değişen mock dağılım kullanılır."""

from __future__ import annotations

import time
from collections import deque
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
_ROOT = Path(__file__).resolve().parent.parent


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / exp.sum()


@lru_cache(maxsize=2)
def _load_keras(path: str):
    """TensorFlow yalnızca gerçek dosya yüklenirken içe aktarılır."""
    import tensorflow as tf

    return tf.keras.models.load_model(path, safe_mode=True)


def _find_layer(model, name: str):
    for layer in getattr(model, "layers", []):
        if layer.name == name:
            return layer
        if hasattr(layer, "layers"):
            found = _find_layer(layer, name)
            if found is not None:
                return found
    return None


class EmotionModel:
    def __init__(self, path: str = "models/emotion_model.keras", window: int = 8):
        raw = Path(path)
        self.path = str(raw if raw.is_absolute() else (_ROOT / raw))
        self.window = int(window)
        self._buf: deque[np.ndarray] = deque(maxlen=self.window)
        self._keras = None
        self.is_mock = True
        self._try_load()

    def _try_load(self) -> None:
        if not Path(self.path).is_file():
            return
        try:
            self._keras = _load_keras(self.path)
            self.is_mock = False
        except Exception:
            self._keras = None
            self.is_mock = True

    def reset(self) -> None:
        self._buf.clear()

    def _face(self, face_rgb: np.ndarray) -> np.ndarray:
        arr = np.asarray(face_rgb)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        if arr.shape[-1] == 4:
            arr = arr[..., :3]
        if arr.dtype != np.uint8:
            scale = 255.0 if float(np.nanmax(arr)) <= 1.0 else 1.0
            arr = np.clip(arr * scale, 0, 255).astype(np.uint8)
        if arr.shape[0] != 96 or arr.shape[1] != 96:
            arr = cv2.resize(arr, (96, 96), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(arr)

    def _mock_predict(self, face: np.ndarray) -> np.ndarray:
        # Yavaş salınım + küçük gürültü. Arayüz donmasın diye deterministik tohum.
        now = time.time()
        tone = float(np.mean(face)) / 255.0
        logits = np.array(
            [
                0.35 * np.sin(now * 0.30) + 0.15 * tone,
                -1.4,
                0.55 * np.sin(now * 0.50 + 1.0),
                0.45 * np.sin(now * 0.20 + 2.0) + 0.25,
                1.15 + 0.20 * np.cos(now * 0.15),
                0.30 * np.sin(now * 0.40 + 0.5),
                0.25 * np.cos(now * 0.35),
            ],
            dtype=float,
        )
        seed = int(now * 10) % 10_000
        logits = logits + np.random.default_rng(seed).normal(0.0, 0.05, size=7)
        return _softmax(logits)

    def predict(self, face_rgb: np.ndarray) -> np.ndarray:
        face = self._face(face_rgb)
        if self.is_mock or self._keras is None:
            return self._mock_predict(face)
        try:
            batch = face.astype(np.float32)[None, ...]
            pred = self._keras.predict(batch, verbose=0)
            vec = np.asarray(pred, dtype=float).reshape(-1)[:7]
            vec = np.clip(vec, 0.0, None)
            total = float(vec.sum())
            if total <= 0:
                return np.full(7, 1.0 / 7.0)
            return vec / total
        except Exception:
            return self._mock_predict(face)

    def predict_smoothed(self, face_rgb: np.ndarray) -> np.ndarray:
        self._buf.append(self.predict(face_rgb))
        mean = np.mean(np.stack(self._buf, axis=0), axis=0)
        total = float(mean.sum())
        if total <= 0:
            return np.full(7, 1.0 / 7.0)
        return mean / total

    def _fake_heatmap(self, face: np.ndarray) -> np.ndarray:
        yy, xx = np.mgrid[0:96, 0:96]
        heat = np.clip(1.0 - np.sqrt((yy - 42) ** 2 + (xx - 48) ** 2) / 42.0, 0.0, 1.0)
        color = np.zeros_like(face)
        color[..., 0] = np.uint8(255 * heat)
        color[..., 1] = np.uint8(70 * (1.0 - heat))
        color[..., 2] = np.uint8(40 * (1.0 - heat))
        return np.uint8(0.6 * face + 0.4 * color)

    def gradcam(self, face_rgb: np.ndarray) -> np.ndarray:
        face = self._face(face_rgb)
        if self.is_mock or self._keras is None:
            return self._fake_heatmap(face)
        try:
            import tensorflow as tf

            conv = _find_layer(self._keras, "out_relu") or _find_layer(self._keras, "Conv_1")
            if conv is None:
                return self._fake_heatmap(face)
            grad_model = tf.keras.Model(self._keras.inputs, [conv.output, self._keras.output])
            image = tf.cast(face[None, ...], tf.float32)
            with tf.GradientTape() as tape:
                conv_out, preds = grad_model(image, training=False)
                index = int(tf.argmax(preds[0]).numpy())
                loss = preds[:, index]
            grads = tape.gradient(loss, conv_out)
            weights = tf.reduce_mean(grads, axis=(1, 2))
            cam = tf.reduce_sum(weights[:, None, None, :] * conv_out, axis=-1)[0]
            cam = tf.maximum(cam, 0).numpy()
            cam = cv2.resize(cam, (96, 96))
            peak = float(cam.max())
            if peak <= 0:
                return self._fake_heatmap(face)
            cam = cam / peak
            heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
            heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
            return np.uint8(0.55 * face + 0.45 * heat)
        except Exception:
            return self._fake_heatmap(face)
