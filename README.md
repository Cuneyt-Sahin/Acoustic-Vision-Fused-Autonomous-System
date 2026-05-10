# 🌿 Autonomous Targeted Intervention System with Acoustic Spectroscopy and Multimodal Image Processing

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv)
![Librosa](https://img.shields.io/badge/Librosa-000000?style=for-the-badge)

> ### 🔴 Live System
>
> Simulates a targeted intervention decision by analyzing audio and image inputs together in real time.

---

### ⚠️ Input Note

This project runs locally with audio and image files. `audio_engine.py` uses WAV audio files, while `vision_engine.py` uses image or video files.

*(Audio analysis uses `librosa`; image analysis uses `opencv-python`.)*

---

**This project** combines acoustic spectroscopy and multimodal image processing to evaluate possible insect activity and plant stress together. The system merges the STFT-based acoustic confidence score from audio with the stress index derived from the image. The decision mechanism matches these two outputs to determine whether intervention is required. The full workflow is managed in real time through a Streamlit-based interface.

## 📸 Interface Summary

The application displays the uploaded audio spectrogram, plant image analysis, and decision flow in a single panel.

5. ![Interface Screenshot 5](images/5.jpeg)
6. ![Interface Screenshot 6](images/6.jpeg)
7. ![Interface Screenshot 7](images/7.jpeg)
8. ![Interface Screenshot 8](images/8.jpeg)

---

## 🚀 Key Features

* **🎧 Acoustic analysis:** STFT and spectrogram generation with `librosa`.
* **🖼️ Image analysis:** HSV-based green/yellow pixel separation with OpenCV.
* **🧠 Decision logic:** Joint evaluation of audio and vision outputs.
* **📊 Real-time dashboard:** Upload, analysis, and result display through Streamlit.
* **🎨 Modern UI:** Dark-themed, panel-based, visualization-focused interface.

---

## 🛠️ Tech Stack

* **Core:** Python 3.10+
* **UI:** Streamlit
* **Audio Processing:** Librosa, Matplotlib, NumPy
* **Image Processing:** OpenCV, NumPy
* **Data Handling:** Pandas

---

## 📂 Project Structure

```bash
project_root/
├── audio_engine.py        # Audio signal analysis and spectrogram generation
├── vision_engine.py       # Plant image analysis and stress index extraction
├── decision_logic.py      # Decision engine combining acoustic and visual outputs
├── main_ui.py             # Main Streamlit interface
├── translations.py        # UI language strings for Turkish and English
├── requirements.txt       # Required packages
└── README.md              # Project documentation
```

## ⚡ Setup

### 1) Activate your environment

```bash
conda activate base
```

### 2) Install dependencies

```bash
pip install -r requirements.txt
```

## ▶️ Run the App

```bash
streamlit run main_ui.py
```

In the interface:

1. Upload a WAV audio file.
2. Upload a plant image or video.
3. Click the `Start Test` button.

## 💡 How It Works

* **Audio input:** `audio_engine.py` loads the WAV file and performs frequency-time analysis using STFT.
* **Image input:** `vision_engine.py` separates green and yellow regions in the plant image to estimate stress.
* **Decision stage:** `decision_logic.py` combines the acoustic detection with the visual stress result.
* **Interface:** `main_ui.py` presents the full workflow to the user.

## 📊 Computation Summary

The audio side produces a spectrogram and evaluates band energy. The image side interprets the yellow pixel ratio as a stress indicator. The combined output of both modules creates the targeted intervention decision.


## 👨‍💻 Author

Cüneyt Şahin

[LinkedIn Profile](https://www.linkedin.com/in/cuneyt-sahin)

[GitHub Profile](https://github.com/Cuneyt-Sahin)
