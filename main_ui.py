"""Streamlit tabanlı multimodal Edge AI simülasyon paneli."""

from __future__ import annotations

import tempfile
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from audio_engine import build_audio_timeline, create_spectrogram_figure, load_audio
from decision_logic import decide_pump_action
from vision_engine import analyze_plant_stress, extract_first_frame_from_video


def _save_uploaded_file(uploaded_file, suffix: str) -> str:
    """Yüklenen dosyayı geçici diske yazar ve yolunu döndürür."""

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        temp_file.write(uploaded_file.read())
        return temp_file.name


def _load_image_from_upload(uploaded_file) -> np.ndarray:
    """Yüklenen resmi OpenCV BGR formatında belleğe alır."""

    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Görsel dosyası çözümlenemedi.")
    return image


def main() -> None:
    """Ana Streamlit uygulaması."""

    st.set_page_config(page_title="Akustik Spektroskopi - Otonom Noktasal Müdahale", page_icon="🌿", layout="wide")

    st.markdown(
        """
        <style>
        :root {
            --bg-main-1: #051a12;
            --bg-main-2: #062617;
            --bg-main-3: #0a341f;
            --panel-1: #0a2c24;
            --panel-2: #0d3b2a;
            --panel-border: rgba(102, 255, 153, 0.18);
            --text-main: #d8fbe8;
            --text-soft: #9cd9b9;
            --accent-green: #5fcf3a;
            --accent-green-2: #7ecb20;
            --accent-cyan: #27d3ff;
        }

        .stApp {
            background:
                radial-gradient(circle at 75% 20%, rgba(33, 193, 107, 0.18) 0%, transparent 30%),
                radial-gradient(circle at 35% 80%, rgba(39, 211, 255, 0.08) 0%, transparent 28%),
                linear-gradient(120deg, var(--bg-main-1) 0%, var(--bg-main-2) 55%, var(--bg-main-3) 100%);
            color: var(--text-main);
        }

        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2.2rem;
            max-width: 95rem;
        }

        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #08151e 0%, #08291c 55%, #0a341f 100%);
            border-right: 1px solid rgba(255, 255, 255, 0.06);
        }

        section[data-testid="stSidebar"] * {
            color: #d5f7e4 !important;
        }

        section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        section[data-testid="stSidebar"] label {
            opacity: 0.95;
        }

        .stButton > button {
            background: linear-gradient(90deg, #157f35 0%, #5e9f1d 100%);
            color: #ecfff3;
            border: 1px solid rgba(167, 255, 201, 0.28);
            border-radius: 12px;
            font-weight: 700;
            box-shadow: 0 8px 20px rgba(23, 181, 90, 0.26);
            height: 2.8rem;
        }

        .stButton > button:hover {
            background: linear-gradient(90deg, #1a9541 0%, #7ab425 100%);
            color: #ffffff;
        }

        div[data-testid="stMetric"] {
            background: linear-gradient(135deg, rgba(11, 52, 35, 0.94) 0%, rgba(9, 43, 30, 0.94) 100%);
            border: 1px solid var(--panel-border);
            border-radius: 14px;
            padding: 10px 12px;
            box-shadow: 0 8px 22px rgba(0, 0, 0, 0.22);
        }

        div[data-testid="stMetricLabel"],
        div[data-testid="stMetricLabel"] *,
        div[data-testid="stMetric"] label,
        div[data-testid="stMetric"] p {
            color: #bff6d9 !important;
            fill: #bff6d9 !important;
            opacity: 1 !important;
            font-weight: 800 !important;
            font-size: 1.0rem !important;
            letter-spacing: 0.2px;
            text-shadow: none;
        }

        div[data-testid="stMetricValue"] {
            color: #d9ffe8;
            font-weight: 900;
        }

        h1 {
            color: #b9f9d8 !important;
            font-weight: 800 !important;
            letter-spacing: 0.2px;
            text-shadow: 0 0 18px rgba(95, 207, 58, 0.12);
        }

        h2, h3 {
            color: #aef1d0 !important;
            font-weight: 700 !important;
        }

        p, span, label, .stCaption {
            color: var(--text-soft) !important;
        }

        [data-testid="stAlert"] {
            border-radius: 14px;
            border: 1px solid rgba(39, 211, 255, 0.18);
            background: linear-gradient(135deg, rgba(6, 50, 63, 0.58) 0%, rgba(6, 63, 42, 0.58) 100%);
        }

        [data-testid="stDataFrame"] {
            background: rgba(7, 40, 30, 0.78);
            border: 1px solid rgba(140, 255, 188, 0.18);
            border-radius: 14px;
            box-shadow: 0 8px 22px rgba(0, 0, 0, 0.22);
            padding: 6px;
        }

        [data-testid="stFileUploader"] {
            background: linear-gradient(135deg, rgba(12, 43, 33, 0.88) 0%, rgba(9, 35, 27, 0.92) 100%);
            border-radius: 14px;
            border: 1px dashed rgba(99, 248, 158, 0.34);
            padding: 8px;
        }

        [data-testid="stProgressBar"] > div > div {
            background: linear-gradient(90deg, #20ba65 0%, #86c724 100%) !important;
        }

        .st-emotion-cache-16idsys p,
        .st-emotion-cache-10trblm {
            color: var(--text-main) !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("🌱 Akustik Spektroskopi ve Multimodal Görüntü İşleme ile Otonom Noktasal Müdahale Sistem")
    st.caption(
        "TÜBİTAK 2242 prototipi • Edge AI simülasyonu: böcek aktivitesi + bitki stresi ile sürdürülebilir tarım"
    )

    with st.sidebar:
        st.header("⚙️ Dinamik Eşik Ayarları")
        acoustic_threshold = st.slider(
            "Akustik Güven Eşiği (%)",
            min_value=50,
            max_value=99,
            value=92,
            step=1,
            help="Böcek sesinin karar için yeterli sayılacağı minimum güven yüzdesi.",
        )
        stress_threshold = st.slider(
            "Stres İndeksi Eşiği (%)",
            min_value=5,
            max_value=60,
            value=20,
            step=1,
            help="Bitkinin stresli kabul edilmesi için gereken minimum sararma oranı.",
        )
        base_dose_ml = st.slider(
            "Referans Tam Alan Dozajı (ml)",
            min_value=10,
            max_value=250,
            value=100,
            step=5,
            help="Tüm alana püskürtme yapılmış olsaydı varsayılan dozaj.",
        )
        enable_audio_sync = st.checkbox(
            "Deneysel Ses Senkronu (st.audio)",
            value=False,
            help="Açık olduğunda ses dosyasını simülasyon anına göre yeniden başlatmayı dener.",
        )

    if "pump_logs" not in st.session_state:
        st.session_state["pump_logs"] = []

    left_col, right_col = st.columns(2)

    with left_col:
        audio_file = st.file_uploader(
            "WAV ses kaydı yükleyin",
            type=["wav"],
            help="Böcek ısırma sesi simülasyonu için ham ses dosyası.",
        )

    with right_col:
        image_or_video_file = st.file_uploader(
            "Bitki görseli veya videosu yükleyin",
            type=["jpg", "jpeg", "png", "mp4", "mov", "m4v"],
            help="Görselde HSV tabanlı stres analizi yapılır.",
        )

    start_button = st.button("Testi Başlat", type="primary", use_container_width=True)

    if not start_button:
        st.info("Dosyaları yükleyip **Testi Başlat** butonuna basın.")
        return

    if audio_file is None or image_or_video_file is None:
        st.warning("Lütfen hem ses hem görsel/video dosyası yükleyin.")
        return

    with st.spinner("Gerçek zamanlı simülasyon hazırlanıyor..."):
        audio_path = _save_uploaded_file(audio_file, suffix=".wav")
        signal, sample_rate = load_audio(audio_path)
        timeline_result = build_audio_timeline(
            signal,
            sample_rate,
            chunk_seconds=1.0,
            min_confidence=float(acoustic_threshold),
        )
        spectrogram_fig = create_spectrogram_figure(signal, sample_rate)

        extension = Path(image_or_video_file.name).suffix.lower()
        if extension in {".mp4", ".mov", ".m4v"}:
            video_path = _save_uploaded_file(image_or_video_file, suffix=extension)
            plant_image_bgr = extract_first_frame_from_video(video_path)
        else:
            plant_image_bgr = _load_image_from_upload(image_or_video_file)

        vision_output = analyze_plant_stress(
            plant_image_bgr,
            stress_threshold_percent=float(stress_threshold),
        )
        vision_metrics = vision_output["metrics"]

    st.session_state["pump_logs"] = []
    savings_percent = float(np.clip(vision_metrics.green_ratio_percent, 0.0, 100.0))
    sprayed_dose_ml = float(base_dose_ml * (vision_metrics.stress_index_percent / 100.0))

    st.subheader("📈 Spektrogram")
    st.pyplot(spectrogram_fig, clear_figure=False)

    vis_col1, vis_col2 = st.columns(2)
    with vis_col1:
        st.subheader("🖼️ Analiz Edilmiş Bitki Görüntüsü")
        st.image(
            cv2.cvtColor(vision_output["overlay_image"], cv2.COLOR_BGR2RGB),
            channels="RGB",
            use_container_width=True,
        )
    with vis_col2:
        st.subheader("🎯 Bitki Maskesi")
        st.image(vision_output["plant_mask"], clamp=True, use_container_width=True)

    st.subheader("⏱️ Gerçek Zamanlı Simülasyon Akışı")
    progress_placeholder = st.empty()
    status_placeholder = st.empty()
    metrics_placeholder = st.empty()
    chart_placeholder = st.empty()
    log_placeholder = st.empty()
    audio_placeholder = st.empty()

    confidence_history: list[float] = []
    second_history: list[int] = []
    previous_alarm_state = False

    for chunk in timeline_result.chunks:
        second_history.append(chunk.second_index)
        confidence_history.append(chunk.confidence)

        decision = decide_pump_action(
            insect_detected=chunk.detected,
            audio_confidence=chunk.confidence,
            plant_stressed=vision_metrics.is_stressed,
            min_audio_confidence=float(acoustic_threshold),
        )

        if decision.should_activate_pump and not previous_alarm_state:
            status_placeholder.error(
                f"🚨 KRİTİK: Böcek Tespit Edildi (t={chunk.second_index}. sn) — {decision.message}"
            )
            st.session_state["pump_logs"].append(
                {
                    "Tarih/Saat": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Tespit Edilen Böcek İhtimali": f"%{chunk.confidence:.1f}",
                    "Püskürtülen Dozaj": f"{sprayed_dose_ml:.1f} ml",
                }
            )
        elif decision.should_activate_pump:
            status_placeholder.warning(
                f"⚠️ Böcek aktivitesi sürüyor (t={chunk.second_index}. sn) — Pompa aktif kalıyor."
            )
        else:
            status_placeholder.success(
                f"✅ Sistem Beklemede: Dinleme Yapılıyor... (t={chunk.second_index}. sn)"
            )

        previous_alarm_state = decision.should_activate_pump

        progress_ratio = (chunk.second_index + 1) / max(1, timeline_result.total_seconds)
        progress_placeholder.progress(
            float(np.clip(progress_ratio, 0.0, 1.0)),
            text=f"İşlenen süre: {chunk.second_index + 1}/{timeline_result.total_seconds} sn",
        )

        with metrics_placeholder.container():
            st.subheader("🧠 Anlık Sağlık ve Müdahale Durumu")
            metric_col1, metric_col2, metric_col3, metric_col4, metric_col5 = st.columns(5)
            metric_col1.metric("Ses Güveni", f"{chunk.confidence:.1f}%")
            metric_col2.metric("Böcek Durumu", "Tespit" if chunk.detected else "Yok")
            metric_col3.metric("Stres İndeksi", f"{vision_metrics.stress_index_percent:.1f}%")
            metric_col4.metric("Bitki Sağlığı", f"{vision_metrics.green_ratio_percent:.1f}%")
            metric_col5.metric("İlaç Tasarruf Oranı", f"{savings_percent:.1f}%")
            st.caption(
                f"Hedefli müdahale senaryosunda saha geneline kıyasla tahmini ilaç tasarrufu: %{savings_percent:.1f}"
            )

        confidence_df = pd.DataFrame(
            {
                "Saniye": second_history,
                "Ses Güveni (%)": confidence_history,
            }
        ).set_index("Saniye")
        chart_placeholder.line_chart(confidence_df, height=220)

        with log_placeholder.container():
            st.subheader("🗂️ Sistem İşlem Logları")
            if st.session_state["pump_logs"]:
                log_df = pd.DataFrame(st.session_state["pump_logs"])
                st.dataframe(log_df, use_container_width=True, hide_index=True)
            else:
                st.write("Henüz pompa aktivasyonu gerçekleşmedi.")

        if enable_audio_sync and chunk.second_index % 4 == 0:
            audio_placeholder.audio(
                audio_path,
                format="audio/wav",
                start_time=chunk.second_index,
                autoplay=True,
            )

        time.sleep(1.0)

    st.success("✅ Gerçek zamanlı simülasyon tamamlandı.")


if __name__ == "__main__":
    main()
