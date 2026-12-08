"""Video sınırları ve geçici dosyanın silinmesi."""

import os

import cv2
import numpy as np

from src.video_input import analyze_video_bytes, exceeds_duration, validate_name_size


def test_ad_ve_boyut():
    assert validate_name_size("a.avi", 10)
    assert validate_name_size("a.mp4", 101 * 1024 * 1024)
    assert validate_name_size("a.mov", 1000) is None


def test_sure_siniri():
    assert exceeds_duration(25 * 400, 25) is True
    assert exceeds_duration(25 * 30, 25) is False


def test_kisa_video_yuz_yok_ve_dosya_silinir(tmp_path, monkeypatch):
    path = tmp_path / "bos.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 64))
    if not writer.isOpened():
        writer.release()
        return
    for _ in range(12):
        writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
    writer.release()
    created = []
    real_remove = os.remove

    def spy(target):
        created.append(target)
        real_remove(target)

    monkeypatch.setattr(os, "remove", spy)
    data = path.read_bytes()
    frame, message, kind = analyze_video_bytes(data, "bos.mp4", [45, 45, 45, 45, 45])
    assert kind in {"ok", "warn", "error"}
    assert created, "geçici dosya silinmedi"
    assert all(not os.path.exists(item) for item in created)
    if kind == "warn":
        assert frame.empty
        assert message
