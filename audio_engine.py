"""Akustik spektroskopi simülasyonu için ses analizi modülü."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np


@dataclass
class AudioAnalysisResult:
    """Akustik analiz çıktısını düzenli taşımak için veri sınıfı."""

    detected: bool
    confidence: float
    peak_time_sec: float
    threshold: float
    max_window_energy: float


@dataclass
class ChunkAnalysisResult:
    """Gerçek zamanlı simülasyonda her saniye için akustik çıktı."""

    second_index: int
    confidence: float
    detected: bool
    band_energy: float


@dataclass
class AudioTimelineResult:
    """Chunk tabanlı akustik zaman çizelgesi."""

    chunks: List[ChunkAnalysisResult]
    total_seconds: int
    duration_seconds: float


def load_audio(audio_path: str, target_sr: int = 22050) -> Tuple[np.ndarray, int]:
    """WAV ses dosyasını yükler ve standart örnekleme hızına dönüştürür."""

    signal, sample_rate = librosa.load(audio_path, sr=target_sr, mono=True)
    return signal, sample_rate


def compute_spectrogram(
    signal: np.ndarray,
    sample_rate: int,
    n_fft: int = 2048,
    hop_length: int = 512,
) -> Dict[str, np.ndarray]:
    """STFT tabanlı spektrogramı hesaplar ve görselleştirme verisini döndürür."""

    stft_matrix = librosa.stft(signal, n_fft=n_fft, hop_length=hop_length)
    magnitude = np.abs(stft_matrix)
    magnitude_db = librosa.amplitude_to_db(magnitude, ref=np.max)
    times = librosa.frames_to_time(np.arange(magnitude.shape[1]), sr=sample_rate, hop_length=hop_length)
    freqs = librosa.fft_frequencies(sr=sample_rate, n_fft=n_fft)

    return {
        "magnitude": magnitude,
        "magnitude_db": magnitude_db,
        "times": times,
        "freqs": freqs,
        "hop_length": np.array([hop_length]),
    }


def detect_insect_bite_event(
    signal: np.ndarray,
    sample_rate: int,
    window_seconds: float = 2.0,
    detection_band_hz: Tuple[int, int] = (3500, 6500),
    min_confidence: float = 92.0,
) -> AudioAnalysisResult:
    """
    Spektrumdaki ani enerji artışlarını kullanarak 2 saniyelik böcek benzeri aktiviteyi simüle eder.

    Yaklaşım:
    1) STFT üzerinden ilgili frekans bandındaki çerçeve enerjisi çıkarılır.
    2) Enerji serisi robust şekilde normalize edilir.
    3) 2 saniyelik kayan pencerede maksimum enerji yoğunluğu aranır.
    4) Yoğunluk metriği 0-100 aralığına ölçeklenerek güven skoru üretilir.
    """

    spectrogram = compute_spectrogram(signal, sample_rate)
    magnitude = spectrogram["magnitude"]
    freqs = spectrogram["freqs"]
    hop_length = int(spectrogram["hop_length"][0])

    band_mask = (freqs >= detection_band_hz[0]) & (freqs <= detection_band_hz[1])
    band_energy = np.sum(magnitude[band_mask, :] ** 2, axis=0)

    median_energy = float(np.median(band_energy))
    mad = float(np.median(np.abs(band_energy - median_energy)) + 1e-9)
    robust_z = (band_energy - median_energy) / (1.4826 * mad)
    robust_z = np.clip(robust_z, 0.0, None)

    frame_rate = sample_rate / hop_length
    window_frames = max(1, int(window_seconds * frame_rate))
    kernel = np.ones(window_frames, dtype=np.float32) / window_frames
    smoothed = np.convolve(robust_z, kernel, mode="same")

    max_idx = int(np.argmax(smoothed))
    max_window_energy = float(smoothed[max_idx])
    threshold = float(np.percentile(smoothed, 90))

    normalized_score = 100.0 * (max_window_energy / (threshold + 1e-9))
    confidence = float(np.clip(normalized_score, 0.0, 100.0))
    detected = confidence >= min_confidence

    peak_time_sec = float(librosa.frames_to_time(max_idx, sr=sample_rate, hop_length=hop_length))

    return AudioAnalysisResult(
        detected=detected,
        confidence=confidence,
        peak_time_sec=peak_time_sec,
        threshold=threshold,
        max_window_energy=max_window_energy,
    )


def create_spectrogram_figure(
    signal: np.ndarray,
    sample_rate: int,
    title: str = "Akustik Spektrogram",
) -> plt.Figure:
    """Streamlit üzerinde gösterim için spektrogram figürü üretir."""

    spectrogram = compute_spectrogram(signal, sample_rate)
    magnitude_db = spectrogram["magnitude_db"]
    hop_length = int(spectrogram["hop_length"][0])

    fig, ax = plt.subplots(figsize=(10, 4))
    img = librosa.display.specshow(
        magnitude_db,
        sr=sample_rate,
        hop_length=hop_length,
        x_axis="time",
        y_axis="hz",
        cmap="magma",
        ax=ax,
    )
    ax.set_title(title)
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    fig.tight_layout()
    return fig


def build_audio_timeline(
    signal: np.ndarray,
    sample_rate: int,
    chunk_seconds: float = 1.0,
    detection_band_hz: Tuple[int, int] = (3500, 6500),
    min_confidence: float = 92.0,
    consecutive_hits_required: int = 2,
) -> AudioTimelineResult:
    """
    Ses sinyalini saniyelik chunk'lara bölüp her chunk için güven skoru üretir.

    Bu fonksiyon gerçek zamanlı döngü başlamadan tek seferde hesaplanır;
    döngüde sadece hazır sonuçlar okunur, böylece Edge cihaz tarafında
    gereksiz tekrar hesaplama ve RAM/CPU yükü azaltılır.
    """

    if chunk_seconds <= 0:
        raise ValueError("chunk_seconds değeri 0'dan büyük olmalıdır.")

    spectrogram = compute_spectrogram(signal, sample_rate)
    magnitude = spectrogram["magnitude"]
    freqs = spectrogram["freqs"]
    hop_length = int(spectrogram["hop_length"][0])

    band_mask = (freqs >= detection_band_hz[0]) & (freqs <= detection_band_hz[1])
    band_energy = np.sum(magnitude[band_mask, :] ** 2, axis=0)

    median_energy = float(np.median(band_energy))
    mad = float(np.median(np.abs(band_energy - median_energy)) + 1e-9)
    robust_z = (band_energy - median_energy) / (1.4826 * mad)
    robust_z = np.clip(robust_z, 0.0, None)

    threshold = float(np.percentile(robust_z, 90) + 1e-9)

    frame_rate = sample_rate / hop_length
    frames_per_chunk = max(1, int(chunk_seconds * frame_rate))
    total_frames = robust_z.shape[0]
    total_chunks = int(np.ceil(total_frames / frames_per_chunk))
    duration_seconds = float(signal.shape[0] / sample_rate)

    chunks: List[ChunkAnalysisResult] = []
    hit_streak = 0
    for chunk_index in range(total_chunks):
        start = chunk_index * frames_per_chunk
        end = min((chunk_index + 1) * frames_per_chunk, total_frames)
        chunk_z = robust_z[start:end]
        if chunk_z.size == 0:
            continue

        chunk_energy = float(np.mean(chunk_z))
        confidence = float(np.clip(100.0 * (chunk_energy / threshold), 0.0, 100.0))
        is_over_threshold = bool(confidence >= min_confidence)
        if is_over_threshold:
            hit_streak += 1
        else:
            hit_streak = 0

        detected = bool(hit_streak >= max(1, consecutive_hits_required))

        chunks.append(
            ChunkAnalysisResult(
                second_index=chunk_index,
                confidence=confidence,
                detected=detected,
                band_energy=chunk_energy,
            )
        )

    return AudioTimelineResult(
        chunks=chunks,
        total_seconds=len(chunks),
        duration_seconds=duration_seconds,
    )
