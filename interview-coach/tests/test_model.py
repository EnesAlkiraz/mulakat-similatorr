"""Mock duygu modeli."""

import numpy as np

from src.emotion_model import EmotionModel


def test_mock_smoothed_and_gradcam(tmp_path):
    model = EmotionModel(path=str(tmp_path / "yok.keras"))
    assert model.is_mock is True
    probs = model.predict_smoothed(np.zeros((96, 96, 3), dtype=np.uint8))
    assert probs.shape == (7,)
    assert abs(float(probs.sum()) - 1.0) < 1e-5
    heat = model.gradcam(np.zeros((96, 96, 3), dtype=np.uint8))
    assert heat.shape == (96, 96, 3)
    assert heat.dtype == np.uint8
