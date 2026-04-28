"""Multimodal görsel analiz modülü."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import cv2
import numpy as np


@dataclass
class VisionAnalysisResult:
    """Bitki görüntü analizinden elde edilen özet metrikler."""

    total_plant_pixels: int
    green_pixels: int
    yellow_pixels: int
    green_ratio_percent: float
    stress_index_percent: float
    is_stressed: bool


def analyze_plant_stress(
    image_bgr: np.ndarray,
    stress_threshold_percent: float = 20.0,
) -> Dict[str, object]:
    """Bitki görüntüsünden yeşil ve sarı piksel sayısını hesaplayarak stres indeksini belirler.
    Stres İndeksi = (Sarı Piksel Sayısı / Toplam Bitki Piksel Sayısı) * 100
    """

    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

    green_lower = np.array([35, 40, 30], dtype=np.uint8)
    green_upper = np.array([90, 255, 255], dtype=np.uint8)

    yellow_lower = np.array([18, 70, 70], dtype=np.uint8)
    yellow_upper = np.array([35, 255, 255], dtype=np.uint8)

    green_mask = cv2.inRange(hsv, green_lower, green_upper)
    yellow_mask = cv2.inRange(hsv, yellow_lower, yellow_upper)
    plant_mask = cv2.bitwise_or(green_mask, yellow_mask)

    kernel = np.ones((3, 3), np.uint8)
    plant_mask = cv2.morphologyEx(plant_mask, cv2.MORPH_OPEN, kernel)
    plant_mask = cv2.morphologyEx(plant_mask, cv2.MORPH_CLOSE, kernel)

    total_plant_pixels = int(cv2.countNonZero(plant_mask))
    green_pixels = int(cv2.countNonZero(green_mask))
    yellow_pixels = int(cv2.countNonZero(yellow_mask))

    if total_plant_pixels == 0:
        green_ratio_percent = 0.0
        stress_index_percent = 0.0
    else:
        green_ratio_percent = (green_pixels / total_plant_pixels) * 100.0
        stress_index_percent = (yellow_pixels / total_plant_pixels) * 100.0

    is_stressed = stress_index_percent >= stress_threshold_percent

    masked = cv2.bitwise_and(image_bgr, image_bgr, mask=plant_mask)
    overlay = image_bgr.copy()
    overlay[yellow_mask > 0] = (0, 255, 255)
    overlay[green_mask > 0] = (0, 180, 0)
    blended = cv2.addWeighted(image_bgr, 0.55, overlay, 0.45, 0)

    result = VisionAnalysisResult(
        total_plant_pixels=total_plant_pixels,
        green_pixels=green_pixels,
        yellow_pixels=yellow_pixels,
        green_ratio_percent=float(green_ratio_percent),
        stress_index_percent=float(stress_index_percent),
        is_stressed=bool(is_stressed),
    )

    return {
        "metrics": result,
        "plant_mask": plant_mask,
        "masked_image": masked,
        "overlay_image": blended,
    }


def extract_first_frame_from_video(video_path: str) -> np.ndarray:
    """Video girişinde ilk kareyi alarak hızlı Edge AI simülasyonu sağlar."""

    capture = cv2.VideoCapture(video_path)
    ok, frame = capture.read()
    capture.release()
    if not ok or frame is None:
        raise ValueError("Video dosyasından kare okunamadı.")
    return frame
