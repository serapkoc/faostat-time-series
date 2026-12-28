# 🌾 FAOSTAT Tarımsal Üretim Endeksleri — Zaman Serisi Analizi ve Tahminleme Paneli

Bu proje, Birleşmiş Milletler Gıda ve Tarım Örgütü (FAO) verilerini kullanarak ülke ve bölge bazında tarımsal üretim endekslerini incelemek, yapısal kırılmaları ve anomalileri tespit etmek, farklı zaman serisi modelleriyle ileriye dönük tahminler üretmek ve çapraz ülke korelasyonlarını analiz etmek için geliştirilmiş etkileşimli bir **Streamlit** uygulamasıdır.

---

## 📊 Veri Seti

Projede Kaggle üzerinde yayınlanan **Global Food & Agriculture Statistics** veri seti kullanılmıştır:

- **Kaynak:** [Global Food & Agriculture Statistics (Kaggle)](https://www.kaggle.com/datasets/unitednations/global-food-agriculture-statistics)
- **Kullanılan Dosya:** `dataset/fao_data_production_indices.csv`
- **Önbellek / Kalite Raporu:** `dataset/data_quality_report.pkl`
- **Temel Sütunlar:** `country_or_area`, `category`, `year`, `value`, `unit`
- **Desteklenen Endeks Kategorileri:**
  - `agriculture_pin` — Genel Tarımsal Üretim Endeksi
  - `crops_pin` — Bitkisel Üretim Endeksi
  - `food_pin` — Gıda Üretim Endeksi
  - `livestock_pin` — Hayvancılık Üretim Endeksi
  - `non_food_pin` — Gıda Dışı Tarım Ürünleri Endeksi

---

## 📁 Dizin Yapısı

```text
FaoStat/
├── dataset/
│   ├── data_quality_report.pkl          # Veri kalitesi raporu önbelleği
│   └── fao_data_production_indices.csv  # FAOSTAT üretim endeksleri veri seti
├── app.py                               # Streamlit arayüzü ve modül yönlendirme
├── eda.py                               # Veri temizleme, kalite raporu ve EDA yardımcıları
├── time_series.py                       # Durağanlık, kırılma, anomali, tahmin ve korelasyon motoru
├── proje_kapsam.md                      # Proje kapsamı ve çalışma planı
└── README.md                            # Proje dokümantasyonu
```

---

## ✅ Yapılan Çalışmalar ve Uygulama Modülleri

### 1. 🏠 Genel Bakış & EDA (Adım 1 & Adım 2.1)
- **KPI Kartları:** Son değer, başlangıç değeri, toplam yüzde değişim ve ortalama endeks özetleri.
- **Zaman Grafiği ve Veri Tablosu:** Seçili ülke, kategori ve yıl aralığına göre etkileşimli çizgi grafik ve filtrelenmiş tablo.
- **Veri Kalitesi (`eda.py`):** Boş (`NaN`), negatif (`< 0`), sıfır (`0`) ve geçersiz yıl kayıtlarının tespiti; ülke/kategori bazlı doğrusal interpolasyon (`ffill`/`bfill`) ile temizlik ve `.pkl` rapor önbellekleme.
- **Uzun Vadeli Trend ve Büyüme Hızı:** Çoklu ülke/bölge karşılaştırması ile gelişmiş ve gelişmekte olan ülke grupları için başlangıç yılı = 100 normalize endeks seyri, yıllık ortalama büyüme (`% YoY`), `CAGR` ve toplam değişim tabloları.

### 2. 📈 Zaman Serisi & Kırılmalar (Adım 2.2–2.4 & Adım 4.1)
- **Durağanlık Testleri:** `ADF` (Augmented Dickey-Fuller) ve `KPSS` testleri ile birim kök kontrolü.
- **Fark Alma (Differencing):** Normal fark ($y_t - y_{t-1}$) ve logaritmik fark ($\Delta \log(y_t)$) dönüşümleri ve dönüşüm sonrası yeniden durağanlık testi.
- **Trend Ayrıştırma (Decomposition):** Yıllık serinin uzun vadeli trend ve kalıntı/şok (residual) bileşenlerine ayrıştırılması.
- **Yapısal Kırılma Analizi:**
  - Hareketli ortalama ve değişim hızı eşiğiyle ani şok yıllarının tespiti.
  - **Bai-Perron yaklaşımı (DP + BIC):** Çoklu yapısal kırılma yıllarının otomatik seçimi.
  - **Chow Testi:** Seçilen kriz/aday yıllar için F-istatistiği, $p$-değeri ve $\%5$ anlamlılık kontrolü.
- **Anomali Tespiti (Adım 4.1):** `Isolation Forest` ve trend-artık Z-skor eşiklerinin birleşimiyle çöküş / rekor yılların tespiti ve genel tarihsel olay notlarıyla eşleştirilmesi.

### 3. 🤖 Zaman Serisi Tahminleme (Adım 3)
Tüm modeller aynı eğitim/test penceresi (`Mevcut yılları test et` veya `Geleceği tahmin et`) üzerinde senkron çalışır:
- **İstatistiksel Modeller:** `AutoARIMA` (`pmdarima`) ve `Holt Linear Trend` (sönümlü doğrusal trend).
- **Esnek Trend Modeli:** `Prophet` (otomatik kırılma noktası taramalı yıllık projeksiyon).
- **Makine Öğrenmesi (ML) Ağaç Modelleri:** `XGBoost` ve `LightGBM` (gecikmeli öznitelikler: `lag_1`, `lag_2`, `lag_3`, hareketli ortalama/standart sapma `roll_mean_3`, `roll_std_3` ve `growth_1` ile kaymalı pencere / recursive tahmin).
- **Model Karşılaştırması:** Test modunda `MAE`, `RMSE`, `MAPE (%)` doğruluk metrikleri; ileri tahmin modunda yıl bazlı yan yana tahmin kıyas tablosu.

### 4. 🗺️ Ülke Karşılaştırmaları — Çapraz Korelasyonlar (Adım 5.1)
- Seçilen ülkeler/bölgeler arasında `Pearson` veya `Spearman` korelasyon matrisi (ısı haritası).
- **Yıllık Değişim (% YoY)** veya **Ham Endeks Seviyesi** bazında hesaplama ve en paralel / en ters hareket eden ülke çiftlerinin listelenmesi.

---

## ⏳ Planlanan / Henüz Yapılmayan Adımlar

Aşağıdaki **Adım 5** başlıkları yol haritasında tanımlanmış olup henüz uygulanmamıştır:

- [ ] **Adım 5.2 — Panel VAR (Vector Autoregression) veya Granger Nedensellik:** Bölgesel üretim endekslerinin birbirini gecikmeli olarak tetikleyip tetiklemediğinin analizi.
- [ ] **Adım 5.3 — Zaman Serisi Kümeleme (Time Series Clustering):** `Dynamic Time Warping (DTW)` mesafesi ve `K-Means` ile benzer tarımsal büyüme/duraklama profili gösteren ülkelerin gruplandırılması.

---

## 🛠️ Kurulum ve Çalıştırma

### 1. Gerekli Paketlerin Kurulumu

```bash
pip install streamlit pandas numpy plotly statsmodels scikit-learn scipy pmdarima prophet xgboost lightgbm
```

### 2. Veri Setini Yerleştirme

Kaggle'dan indirilen CSV dosyasını aşağıdaki konuma yerleştirin:

```text
dataset/fao_data_production_indices.csv
```

> **Not:** `app.py` içinde yer alan `os.chdir(...)` satırındaki dosya yolunu kendi bilgisayarınızdaki proje dizinine göre güncellemeyi veya göreli yol (relative path) kullanmayı unutmayın.

### 3. Uygulamayı Başlatma

```bash
streamlit run app.py
```