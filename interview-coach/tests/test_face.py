"""Yüz analizi: boş kare çökmez; varsa örnek fotoğraf bulunur."""

from pathlib import Path

import numpy as np
import pytest

from src.face_analyzer import FaceAnalyzer


def test_bos_kare():
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    result = FaceAnalyzer().analyze(frame)
    assert result.found is False
    assert result.face_rgb is None


def test_bozuk_girdi():
    result = FaceAnalyzer().analyze(None)
    assert result.found is False


def test_ornek_yuz():
    path = Path(__file__).parent / "yuz.jpg"
    if not path.is_file():
        pytest.skip("tests/yuz.jpg yok")
    import cv2

    frame = cv2.imread(str(path))
    result = FaceAnalyzer().analyze(frame)
    assert result.found is True
    assert result.face_rgb is not None
    assert result.face_rgb.shape == (96, 96, 3)
