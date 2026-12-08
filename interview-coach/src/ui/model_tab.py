"""Model metrikleri ve Grad-CAM."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import streamlit as st

from src.emotion_model import EmotionModel

_ROOT = Path(__file__).resolve().parents[2]
_SAMPLE = {
    "accuracy": 0.66,
    "macro_f1": 0.62,
    "precision": 0.63,
    "recall": 0.61,
    "class_distribution": {
        "angry": 3995,
        "disgust": 436,
        "fear": 4097,
        "happy": 7215,
        "neutral": 4965,
        "sad": 4830,
        "surprise": 3171,
    },
    "augmentation": {"flip": "yatay", "rotation_deg": 10, "zoom": 0.1, "brightness": 0.2},
}


def render_model_tab() -> None:
    metrics_path = _ROOT / "models" / "metrics.json"
    if metrics_path.is_file():
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
        st.caption("Eğitim çıktısı")
    else:
        data = _SAMPLE
        st.info("Eğitim çalıştırılmadı. Aşağıdaki sayılar örnektir, ölçülmüş sonuç değildir.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Doğruluk", f"{float(data.get('accuracy', 0)):.2f}")
    c2.metric("Macro-F1", f"{float(data.get('macro_f1', 0)):.2f}")
    c3.metric("Kesinlik", f"{float(data.get('precision', 0)):.2f}")
    c4.metric("Duyarlılık", f"{float(data.get('recall', 0)):.2f}")
    dist = data.get("class_distribution") or {}
    if dist:
        st.caption("Sınıf dağılımı" + (" (örnek)" if not metrics_path.is_file() else ""))
        st.bar_chart(dist)
    for name in ("confusion_matrix.png", "class_distribution.png"):
        image = _ROOT / "models" / name
        if image.is_file():
            st.image(str(image), caption=name)
    st.subheader("Bilinen sınırlar")
    st.write(
        "FER-2013 etiketleri gürültülüdür; yüzde 65–70 doğruluk bu veri için beklenen aralıktır. "
        "Sonuç ışığa ve kamera açısına duyarlıdır. Duygu ifadesi kültürden kültüre değişir. "
        "Bu ekran tanı koymaz."
    )
    st.subheader("Grad-CAM")
    gallery = sorted((_ROOT / "assets" / "gradcam_samples").glob("*.png"))
    if not gallery:
        st.caption("Galeri boş. Alttaki görüntü bu oturumda üretildi.")
    else:
        st.image([str(path) for path in gallery[:6]], width=160)
    try:
        model = EmotionModel()
        sample = np.zeros((96, 96, 3), dtype=np.uint8)
        sample[20:75, 25:70] = (180, 150, 140)
        heat = model.gradcam(sample)
        caption = "Grad-CAM örnek kare"
        if model.is_mock:
            caption += " — DEMO MODEL, sahte ısı haritası"
        st.image(heat, caption=caption, width=240)
    except Exception:
        st.warning("Grad-CAM görüntüsü üretilemedi.")
