"""Akustik ve görsel çıktıları birleştiren karar mekanizması."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DecisionResult:
    """Noktasal müdahale kararının şeffaf raporu."""

    audio_ok: bool
    vision_ok: bool
    should_activate_pump: bool
    message: str


def decide_pump_action(
    insect_detected: bool,
    audio_confidence: float,
    plant_stressed: bool,
    min_audio_confidence: float = 85.0,
) -> DecisionResult:
    """AND mantığıyla müdahale kararını üretir ve gerekli durumda pompa uyarısını basar."""

    audio_ok = bool(insect_detected and audio_confidence >= min_audio_confidence)
    vision_ok = bool(plant_stressed)
    should_activate_pump = bool(audio_ok and vision_ok)

    if should_activate_pump:
        message = "PUMP_ACTIVE: Noktasal ilaçlama başlatıldı!"
        print(message)
    else:
        message = "PUMP_STANDBY: Koşullar tam sağlanmadı, izleme sürüyor."

    return DecisionResult(
        audio_ok=audio_ok,
        vision_ok=vision_ok,
        should_activate_pump=should_activate_pump,
        message=message,
    )
