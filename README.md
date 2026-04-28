# 🌿 Akustik Spektroskopi ve Multimodal Görüntü İşleme ile Otonom Noktasal Müdahale Sistemi

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv)
![Librosa](https://img.shields.io/badge/Librosa-000000?style=for-the-badge)

> ### 🔴 Canlı Sistem
> Ses ve görüntü girdilerini eş zamanlı analiz ederek noktasal müdahale kararını simüle eder.

---

### ⚠️ Girdi Notu
Bu proje yerel ortamda ses ve görüntü dosyalarıyla çalışır. `audio_engine.py` WAV ses dosyası, `vision_engine.py` ise görsel veya video dosyası kullanır.

*(Ses analizi için `librosa`, görüntü analizi için `opencv-python` kullanılır.)*

---

**Bu proje**, akustik spektroskopi ve multimodal görüntü işleme yöntemlerini bir araya getirerek bitki üzerindeki olası böcek aktivitesi ve stres belirtilerini birlikte değerlendirir. Sistem, ses tarafından elde edilen STFT tabanlı akustik güven skoru ile görüntüden çıkarılan stres indeksini birleştirir. Karar mekanizması bu iki çıktıyı eşleyerek müdahale gerekip gerekmediğine karar verir. Tüm akış, Streamlit tabanlı arayüz üzerinden gerçek zamanlı olarak yönetilir.

## 📸 Arayüz Özeti

Proje, yüklenen ses spektrogramını, bitki görüntüsünü ve karar akışını aynı panelde gösterir.

---

## 🚀 Temel Özellikler

* **🎧 Akustik analiz:** `librosa` ile STFT ve spektrogram üretimi.
* **🖼️ Görüntü analizi:** OpenCV ile HSV tabanlı yeşil/sarı piksel ayrımı.
* **🧠 Karar mantığı:** Ses ve görüntü çıktılarının birlikte değerlendirilmesi.
* **📊 Gerçek zamanlı panel:** Streamlit arayüzü üzerinden yükleme, analiz ve sonuç gösterimi.
* **🎨 Modern görünüm:** Koyu temalı, panelli ve görselleştirme odaklı kullanıcı arayüzü.

---

## 🛠️ Teknoloji Yığını

* **Çekirdek:** Python 3.10+
* **Arayüz:** Streamlit
* **Ses İşleme:** Librosa, Matplotlib, NumPy
* **Görüntü İşleme:** OpenCV, NumPy
* **Veri Yapıları:** Pandas

---

## 📂 Proje Yapısı

```bash
project_files/
├── audio_engine.py        # Ses sinyali analizi ve spektrogram üretimi
├── vision_engine.py       # Bitki görüntüsü analizi ve stres indeksi
├── decision_logic.py      # Akustik ve görsel sonuçları birleştiren karar mekanizması
├── main_ui.py             # Streamlit tabanlı ana arayüz
├── generate_pdf_report.py # PDF teknik doküman üretici
├── requirements.txt       # Gerekli paketler
└── README.md              # Proje dokümantasyonu
```

## ⚡ Kurulum

### 1) Ortamı hazırlayın
```bash
conda activate /Users/x/Documents/project_files/.conda
```

### 2) Bağımlılıkları kurun
```bash
pip install -r requirements.txt
```

## ▶️ Çalıştırma

```bash
streamlit run main_ui.py
```

Arayüzde:

1. WAV ses dosyası yükleyin.
2. Bitki görseli veya video yükleyin.
3. `Testi Başlat` butonuna basın.

## 💡 Nasıl Çalışır?

- **Ses girişi:** `audio_engine.py`, WAV dosyasını yükler ve STFT üzerinden frekans-zaman analizi yapar.
- **Görüntü girişi:** `vision_engine.py`, bitki görüntüsünde yeşil ve sarı bölgeleri ayırarak stres indeksini hesaplar.
- **Karar aşaması:** `decision_logic.py`, akustik tespit ile görsel stres sonucunu birleştirir.
- **Arayüz:** `main_ui.py`, tüm süreci kullanıcıya görsel olarak sunar.

## 📊 Hesaplama Özeti

Ses tarafında spektrogram elde edilir ve frekans bandı enerjisi incelenir. Görüntü tarafında sarı piksel oranı stres göstergesi olarak yorumlanır. İki modülün birleşik çıktısı, noktasal müdahale kararını oluşturur.

## 👨‍💻 Geliştirici Notu

Bu README, SecureGuard düzenini örnek alan bir şablon mantığıyla hazırlanmıştır; ancak içerik tamamen bu projeye uyarlanmıştır.
