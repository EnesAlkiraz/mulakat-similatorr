"""Duygu olasılıklarından İK metrikleri ve kural tabanlı koçluk."""

from __future__ import annotations

import numpy as np
import pandas as pd

EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
COLUMNS = [
    "t",
    "q_idx",
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise",
    "confidence",
    "stress",
    "eye_contact",
]


def _probs(p) -> np.ndarray:
    arr = np.asarray(p, dtype=float).reshape(-1)
    if arr.size != 7:
        raise ValueError("Olasılık vektörü 7 elemanlı olmalı.")
    total = float(arr.sum())
    if total <= 0:
        return np.full(7, 1.0 / 7.0)
    return arr / total


def confidence_score(p) -> float:
    """0-100. Nötr ve ölçülü olumlu ifade özgüveni artırır."""
    angry, disgust, fear, happy, neutral, sad, surprise = _probs(p)
    raw = neutral + 0.7 * min(float(happy), 0.4) - 0.5 * (fear + sad)
    return float(100.0 * np.clip(raw, 0.0, 1.0))


def stress_index(p) -> float:
    """0-100. Korku, şaşkınlık, üzüntü ve öfke stresi yükseltir."""
    angry, disgust, fear, happy, neutral, sad, surprise = _probs(p)
    raw = 1.6 * (0.45 * fear + 0.30 * surprise + 0.25 * sad) + 0.3 * (angry + disgust)
    return float(100.0 * np.clip(raw, 0.0, 1.0))


def make_row(t: float, q_idx: int, probs, eye_contact: float) -> dict:
    """Uygulama genelindeki tek satır şeması."""
    p = _probs(probs)
    row = {"t": float(t), "q_idx": int(q_idx)}
    for name, value in zip(EMOTIONS, p):
        row[name] = float(value)
    row["confidence"] = confidence_score(p)
    row["stress"] = stress_index(p)
    row["eye_contact"] = float(np.clip(eye_contact, 0.0, 1.0))
    return row


def empty_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=COLUMNS)


def resilience_seconds(ts, stress_series, hi: float = 60, lo: float = 45, hold: float = 2.0) -> float | None:
    """İlk yükselişten, eşiğin altında `hold` sn kalan inişin başlangıcına kadar süre.

    Hiç yükselmezse veya toparlanma koşulu sağlanmazsa None.
    """
    times = np.asarray(ts, dtype=float).reshape(-1)
    stress = np.asarray(stress_series, dtype=float).reshape(-1)
    if times.size == 0 or times.size != stress.size:
        return None
    above = np.flatnonzero(stress > hi)
    if above.size == 0:
        return None
    start = int(above[0])
    t_start = float(times[start])
    for idx in range(start + 1, int(stress.size)):
        if stress[idx] >= lo:
            continue
        t_drop = float(times[idx])
        if float(times[-1]) + 1e-6 < t_drop + hold:
            return None
        window = (times >= t_drop - 1e-9) & (times <= t_drop + hold + 1e-9)
        if bool(np.all(stress[window] < lo)):
            return float(t_drop - t_start)
    return None


def _question_rows(df: pd.DataFrame) -> list[dict]:
    rows = []
    if df.empty or "q_idx" not in df.columns:
        return rows
    for q_idx in sorted(int(x) for x in df["q_idx"].unique()):
        part = df[df["q_idx"] == q_idx]
        rows.append(
            {
                "q_idx": q_idx,
                "t_start": float(part["t"].iloc[0]),
                "t_end": float(part["t"].iloc[-1]),
                "confidence": float(part["confidence"].mean()),
                "stress": float(part["stress"].mean()),
                "eye_contact": float(part["eye_contact"].mean() * 100.0),
                "stress_max": float(part["stress"].max()),
            }
        )
    return rows


def _comment(confidence: float, stable: bool, recovered: bool, resilience_s: float | None) -> str:
    if stable and confidence >= 60:
        return "Görünür stres sıçraması yok. Özgüven düzeyi mülakat temposunu taşıyor."
    if recovered and resilience_s is not None:
        return f"Stres yükseldi ve yaklaşık {resilience_s:.0f} saniyede toparlandı."
    if not stable and not recovered:
        return "Stres yükseldi ve ölçülen pencerede toparlanma tamamlanmadı."
    return "Tempo karışık. Kısa cümle ve nefes aralığı ritmi toplar."


def session_summary(df: pd.DataFrame, events) -> dict:
    """Oturum özeti. Yükselmeden biten seri ile toparlanamayan seriyi ayırır."""
    events = list(events or [])
    if df is None or df.empty:
        return {
            "confidence": 0.0,
            "stress": 0.0,
            "eye_contact": 0.0,
            "resilience_s": None,
            "stable": True,
            "recovered": False,
            "pressure_peak": None,
            "pressure_recovery": None,
            "comment": "Bu oturumda skorlanacak yüz karesi yok.",
            "questions": [],
            "duration": 0.0,
            "n": 0,
        }
    resilience_s = resilience_seconds(df["t"], df["stress"])
    rose = bool((df["stress"] > 60).any())
    stable = not rose
    recovered = resilience_s is not None
    confidence = float(df["confidence"].mean())
    stress = float(df["stress"].mean())
    eye = float(df["eye_contact"].mean() * 100.0)
    pressure_times = [float(ev["t"]) for ev in events if ev.get("type") == "pressure"]
    pressure_peak = None
    pressure_recovery = None
    if pressure_times:
        t0 = min(pressure_times)
        after = df[df["t"] >= t0]
        if not after.empty:
            pressure_peak = float(after["stress"].max())
            pressure_recovery = resilience_seconds(after["t"], after["stress"])
    return {
        "confidence": confidence,
        "stress": stress,
        "eye_contact": eye,
        "resilience_s": resilience_s,
        "stable": stable,
        "recovered": recovered,
        "pressure_peak": pressure_peak,
        "pressure_recovery": pressure_recovery,
        "comment": _comment(confidence, stable, recovered, resilience_s),
        "questions": _question_rows(df),
        "duration": float(df["t"].iloc[-1] - df["t"].iloc[0]),
        "n": int(len(df)),
    }


def resilience_label(summary: dict) -> str:
    """Dört skor kartındaki dayanıklılık yazısı."""
    if summary.get("stable"):
        return "stabil"
    if summary.get("recovered") and summary.get("resilience_s") is not None:
        return f"{summary['resilience_s']:.0f} sn"
    return "toparlanamadı"


def coaching_tips(summary: dict, mode: str) -> list[str]:
    """6-8 kural. Somut ve kısa Türkçe öneriler."""
    confidence = float(summary.get("confidence") or 0)
    stress = float(summary.get("stress") or 0)
    eye = float(summary.get("eye_contact") or 0)
    tips: list[str] = []
    if confidence < 45:
        tips.append("Cevaba bir sayı veya örnekle başla; ilk cümlede tek bir iddia kur.")
    elif confidence >= 75:
        tips.append("Özgüven yüksek. Aynı tempoda bir kanıt cümlesi ekle, hızlanma.")
    if stress > 60:
        tips.append("Nefesi 4 saniye al, 6 saniye ver. Cümleyi kısalt ve sonuca erken gel.")
    elif stress < 25:
        tips.append("Stres düşük. Sesini düz bırakmamak için önemli kelimede kısa dur.")
    if eye < 50:
        tips.append("Kameranın hemen üstüne bak. Cümle sonunda bir saniye orada kal.")
    elif eye >= 80:
        tips.append("Göz teması yerinde. Aynı bakış süresini sonraki soruda da koru.")
    if summary.get("stable"):
        tips.append("Çizgi stabil. Zorlayıcı soruda da aynı cümle uzunluğunu kullan.")
    elif summary.get("recovered"):
        seconds = float(summary.get("resilience_s") or 0)
        if seconds > 20:
            tips.append("Toparlanma uzadı. Ara cümle hazırla: 'Bunu iki parçaya ayırayım.'")
        else:
            tips.append("Toparlanma kısa sürmüş. Düşünce hemen hızlanma, iki saniye aynı tonda kal.")
    else:
        tips.append("Stres düşünce iki saniye sakin tempoyu koru; hemen eski hıza dönme.")
    peak = summary.get("pressure_peak")
    if mode == "Stres" and peak is not None and float(peak) >= 65:
        tips.append("Baskı anında kapsamı daralt: önce riski, sonra tek çözümü söyle.")
    elif mode == "Stres":
        tips.append("25. saniyedeki uyarıda yeni konu açma. Başladığın cümleyi bitir.")
    if len(tips) < 3:
        tips.append("Her cevapta durum, yaptığın iş ve sonuç sırasını kullan.")
    return tips[:8]
