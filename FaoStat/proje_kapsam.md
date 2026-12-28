Proje Kapsamı ve Adım Adım Çalışma Planı
######## Adım 1: Veri Ön İşleme, Temizlik ve Tanımlayıcı Analiz (EDA) ######## 
Veri Yapısının İncelenmesi:

- Sütunların (country_or_area, element, item, year, value, unit vb.) ve veri tiplerinin kontrol edilmesi.

- Eksik değerlerin (missing values) ve anormal sıçramaların (outlier) tespiti.

Kapsam Daraltma ve Segmentasyon:

- Bölgesel/Ülke Bazlı Filtreleme: Global toplamlar (World), kıtalar (Asia, Europe vb.) ve spesifik ülkeler (örneğin Türkiye, Brezilya, ABD) olarak verinin ayrıştırılması.

- Endeks Türü Seçimi (item / element): Toplam Gıda Üretim Endeksi (Food Production Index), Tarımsal Üretim Endeksi (Agricultural Production Index) veya Bitkisel/Hayvansal üretim endekslerinin filtrelenmesi.

Zaman Serisi Dönüşümü:

- Verinin pivot tablo yapılarak year sütununun indeks (Datetime index - yıllık frekans) haline getirilmesi.

######## Adım 2: Zaman Serisi Keşifsel Analizi ve Trend İncelemesi ######## 
Uzun Vadeli Trend ve Görselleştirme:

- Küresel ve bölgesel tarımsal üretim endekslerinin 1961'den günümüze değişim grafiklerinin çizilmesi.

- Gelişmekte olan ülkeler ile gelişmiş ülkelerin üretim endeksi büyüme hızlarının kıyaslanması.

Durağanlık (Stationarity) Testleri:

- ADF (Augmented Dickey-Fuller) ve KPSS testleri uygulanarak serilerin birim kök içerip içermediğinin belirlenmesi.

- Durağan olmayan seriler için fark alma (differencing veya log-difference) işlemlerinin uygulanması.

Trend Ayrıştırma (Decomposition):

- Yıllık veri olduğu için mevsimsellik içermez; ancak serideki uzun vadeli trend (Trend) ve düzensiz dalgalanmaların (Residual/Noise) ayrıştırılması.

Yapısal Kırılma (Structural Break) Tespiti:

- Küresel ekonomik krizler, kuraklıklar veya majör iklim olaylarının (ör. 1970'ler petrol krizi, 2008 gıda krizi) endeks üzerinde kalıcı bir kırılma yaratıp yaratmadığının Chow Testi veya Bai-Perron yöntemleriyle tespiti.

######## Adım 3: Zaman Serisi Tahminleme (Forecasting) ######## 
Geleceğe dönük 5-10 yıllık gıda/tarım üretim endeksi projeksiyonları oluşturmak için 3 farklı modelleme yaklaşımının kıyaslanması:

Geleneksel İstatistiksel Modeller:

- ARIMA / AutoARIMA: Tek değişkenli zaman serisi tahmini.

- Holt’s Linear Trend Method: Yıllık trend içeren seriler için basitleştirilmiş üssel düzeltme (exponential smoothing).

Esnek / Eğri Uydurma Modelleri:

- Facebook Prophet / NeuralProphet: Düzensiz trend değişim noktalarını (changepoints) otomatik tespit ederek tahmin üretme.

Makine Öğrenmesi (ML) Yaklaşımı:

- XGBoost / LightGBM: Gecikmeli öznitelikler (lag features: t-1, t-2, t-3), hareketli ortalamalar (rolling mean/std) ve büyüme oranları türetilerek kaymalı pencere yöntemiyle tahmin yapılması.

Model Başarı Metrikleri (Evaluation):

- Modellerin RMSE, MAE ve MAPE değerlerine göre geçmiş zaman dilimleri (Train/Test split - e.g. 1961–2010 Train, 2011–2020 Test) üzerinde karşılaştırılması.

######## Adım 4: Çok Değişkenli ve Panel Zaman Serisi Analizleri ######## 
Çapraz Ülke/Bölge Korelasyonları:

- Ülkelerin gıda üretim endeksleri arasındaki zaman serisi korelasyon matrisinin çıkarılması (hangi ülkelerin üretim trendleri paralel hareket ediyor?).

Panel VAR (Vector Autoregression) veya Granger Nedensellik:

- Bölgesel üretim endekslerinin birbirini gecikmeli olarak tetikleyip tetiklemediğinin (ör. Güney Amerika'daki üretim düşüşünün küresel endekse etkisi) analizi.

Zaman Serisi Kümeleme (Time Series Clustering):

- Dynamic Time Warping (DTW) mesafesi ve K-Means kullanılarak, son 50 yılda benzer tarımsal üretim büyüme/duraklama profili gösteren ülkelerin gruplandırılması.

######## Adım 5: Anomali Tespiti ve Raporlama ######## 
Anomali Tespiti (Outlier Detection):

- Isolation Forest veya STL Decomposition Residuals kullanarak tarihteki büyük gıda üretimi çöküşlerinin veya rekor artış yıllarının otomatik tespiti ve bu yıllardaki tarihsel olaylarla (kuraklık, savaş, politika değişimi) eşleştirilmesi.

Proje Çıktıları ve Sunum:

- Tahmin sonuçlarını ve ülke karşılaştırmalarını içeren etkileşimli bir Streamlit / Dash paneli hazırlanması.
- Geleceğe dönük gıda arzı güvenliği risklerini vurgulayan bir özet rapor oluşturulması.

-----------------------------------------
Time Series Planlama
 Adım 1: Veri Ön İşleme, Temizlik ve Tanımlayıcı Analiz (EDA)
1. Veri Yapısının İncelenmesi:
    * Sütunların (country_or_area, element, item, year, value, unit vb.) ve veri tiplerinin kontrol edilmesi. - OK
    * Eksik değerlerin (missing values) ve anormal sıçramaların (outlier) tespiti. - OK
2. Kapsam Daraltma ve Segmentasyon:
    * Bölgesel/Ülke Bazlı Filtreleme: Global toplamlar (World), kıtalar (Asia, Europe vb.) ve spesifik ülkeler (örneğin Türkiye, Brezilya, ABD) olarak verinin ayrıştırılması. - OK
    * Endeks Türü Seçimi (item / element): Toplam Gıda Üretim Endeksi (Food Production Index), Tarımsal Üretim Endeksi (Agricultural Production Index) veya Bitkisel/Hayvansal üretim endekslerinin filtrelenmesi. - OK
3. Zaman Serisi Dönüşümü:
    * Verinin pivot tablo yapılarak year sütununun indeks (Datetime index - yıllık frekans) haline getirilmesi. - OK
Adım 2: Zaman Serisi Keşifsel Analizi ve Trend İncelemesi
1. Uzun Vadeli Trend ve Görselleştirme: YAPILACAK
    * Küresel ve bölgesel tarımsal üretim endekslerinin 1961'den günümüze değişim grafiklerinin çizilmesi.
    * Gelişmekte olan ülkeler ile gelişmiş ülkelerin üretim endeksi büyüme hızlarının kıyaslanması.
2. Durağanlık (Stationarity) Testleri:
    * ADF (Augmented Dickey-Fuller) ve KPSS testleri uygulanarak serilerin birim kök içerip içermediğinin belirlenmesi.
    * Durağan olmayan seriler için fark alma (differencing veya log-difference) işlemlerinin uygulanması.
3. Trend Ayrıştırma (Decomposition):
    * Yıllık veri olduğu için mevsimsellik içermez; ancak serideki uzun vadeli trend (Trend) ve düzensiz dalgalanmaların (Residual/Noise) ayrıştırılması.
4. Yapısal Kırılma (Structural Break) Tespiti: - YAPILACAK
    * Küresel ekonomik krizler, kuraklıklar veya majör iklim olaylarının (ör. 1970'ler petrol krizi, 2008 gıda krizi) endeks üzerinde kalıcı bir kırılma yaratıp yaratmadığının Chow Testi veya Bai-Perron yöntemleriyle tespiti. 
Adım 3: Zaman Serisi Tahminleme (Forecasting)
Geleceğe dönük 5-10 yıllık gıda/tarım üretim endeksi projeksiyonları oluşturmak için 3 farklı modelleme yaklaşımının kıyaslanması:
1. Geleneksel İstatistiksel Modeller:
    * ARIMA / AutoARIMA: Tek değişkenli zaman serisi tahmini.
    * Holt’s Linear Trend Method: Yıllık trend içeren seriler için basitleştirilmiş üssel düzeltme (exponential smoothing).
2. Esnek / Eğri Uydurma Modelleri:
    * Facebook Prophet / NeuralProphet: Düzensiz trend değişim noktalarını (changepoints) otomatik tespit ederek tahmin üretme.
3. Makine Öğrenmesi (ML) Yaklaşımı:
    * XGBoost / LightGBM: Gecikmeli öznitelikler (lag features: t-1, t-2, t-3), hareketli ortalamalar (rolling mean/std) ve büyüme oranları türetilerek kaymalı pencere yöntemiyle tahmin yapılması.
4. Model Başarı Metrikleri (Evaluation):
    * Modellerin RMSE, MAE ve MAPE değerlerine göre geçmiş zaman dilimleri (Train/Test split - e.g. 1961–2010 Train, 2011–2020 Test) üzerinde karşılaştırılması.

Adım 4: Anomali Tespiti ve Raporlama
1. Anomali Tespiti (Outlier Detection):
    * Isolation Forest veya STL Decomposition Residuals kullanarak tarihteki büyük gıda üretimi çöküşlerinin veya rekor artış yıllarının otomatik tespiti ve bu yıllardaki tarihsel olaylarla (kuraklık, savaş, politika değişimi) eşleştirilmesi.
2. Proje Çıktıları ve Sunum:
    * Tahmin sonuçlarını ve ülke karşılaştırmalarını içeren etkileşimli bir Streamlit / Dash paneli hazırlanması.
    * Geleceğe dönük gıda arzı güvenliği risklerini vurgulayan bir özet rapor oluşturulması.

———————————————————————
Adım 5: Çok Değişkenli ve Panel Zaman Serisi Analizleri
1. Çapraz Ülke/Bölge Korelasyonları:
    * Ülkelerin gıda üretim endeksleri arasındaki zaman serisi korelasyon matrisinin çıkarılması (hangi ülkelerin üretim trendleri paralel hareket ediyor?).
2. Panel VAR (Vector Autoregression) veya Granger Nedensellik:
    * Bölgesel üretim endekslerinin birbirini gecikmeli olarak tetikleyip tetiklemediğinin (ör. Güney Amerika'daki üretim düşüşünün küresel endekse etkisi) analizi.
3. Zaman Serisi Kümeleme (Time Series Clustering):
    * Dynamic Time Warping (DTW) mesafesi ve K-Means kullanılarak, son 50 yılda benzer tarımsal üretim büyüme/duraklama profili gösteren ülkelerin gruplandırılması.
