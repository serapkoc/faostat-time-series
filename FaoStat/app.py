import os

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error, mean_absolute_error
import eda as eda
import time_series as ts


# -----------------------------------------------------------------------------
# 1. SAYFA KONFİGÜRASYONU & STİL
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="FAO Agriculture Production Indices",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Özel CSS: Modern Kart ve Sidebar Tasarımı
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .metric-card {
        background-color: #ffffff;
        border-radius: 10px;
        padding: 15px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05);
        border: 1px solid #e9ecef;
        text-align: center;
    }
    .metric-value {
        font-size: 24px;
        font-weight: bold;
        color: #2b5c25;
    }
    .metric-label {
        font-size: 14px;
        color: #6c757d;
    }
    </style>
""", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# 2. VERİ YÜKLEME VE ÖNBELLEKLEME (CACHING)
# -----------------------------------------------------------------------------
REPORT_PKL_PATH = "dataset/data_quality_report.pkl"
DATA_PATH = "dataset/fao_data_production_indices.csv"
os.chdir('/Users/serapkoc/Desktop/Miuul/Time Series/FaoStat')  # Dosya yolunu kendi sisteminize göre ayarlayın


@st.cache_data
def load_data():
    os.chdir('/Users/serapkoc/Desktop/Miuul/Time Series/FaoStat')  # Dosya yolunu kendi sisteminize göre ayarlayın
    try:
        df = pd.read_csv(DATA_PATH)
        if "year" in df.columns:
            df["year"] = (
                pd.to_numeric(df["year"], errors="coerce")
                .fillna(0)
                .astype(int)
            )
    except FileNotFoundError:
        st.error("Veri dosyası bulunamadı. Lütfen 'dataset/fao_data_production_indices_data.csv' dosyasının mevcut olduğundan emin olun.")

    return df

df_raw = load_data()

#print(df_raw.loc[df_raw['year'] == 0, :])  # year değeri 0 olan satırları yazdır



# -----------------------------------------------------------------------------
# 3. SOL MENÜ (SIDEBAR) & FİLTRELER
# -----------------------------------------------------------------------------
with st.sidebar:
    #st.image("https://img.icons8.com/color/96/000000/wheat.png", width=40)
    #st.title("FAO Üretim Endeksleri")
    col_logo, col_title = st.columns([1, 4])
    with col_logo:
        st.image("https://img.icons8.com/color/96/000000/wheat.png", width=70)
    with col_title:
        st.markdown(
        "<h3 style='margin: 0; padding-top: 5px; font-size: 22px;'>FAO Üretim"
        " Endeksleri</h3>",
        unsafe_allow_html=True,
        )

    st.caption("Time Series Analysis & Forecasting")
    st.markdown("---")

    # Modül Seçimi
    menu_option = st.radio(
        "📌 Uygulama Modülü",
        [
            "🏠 Genel Bakış & EDA",
            "📈 Zaman Serisi & Kırılmalar",
            "🤖 ARIMA Tahminleme",
            "🗺️ Ülke Karşılaştırmaları"
        ]
    )
    ### Filtreleme: Ülke ve Kategori Seçimi ##########
    st.subheader("⚙️ Veri Filtreleri")

    # Ülke / Bölge Seçimi
    country_list = sorted(df_raw['country_or_area'].unique())
    default_country = 'Turkey' if 'Turkey' in country_list else country_list[0]
    selected_country = st.selectbox("Ülke veya Bölge Seçin:", country_list, index=country_list.index(default_country))

    # Gösterge / Item Seçimi
    #category_list = sorted(df_raw[df_raw['country_or_area'] == selected_country]['category'].unique())
    #selected_item = st.selectbox("Endeks Türü (Item):", category_list if category_list else df_raw['category'].unique())
    CATEGORY_TR_MAP = {
        "agriculture_pin": "🌾 Genel Tarımsal Üretim Endeksi",
        "crops_pin": "🌱 Bitkisel Üretim Endeksi",
        "food_pin": "🍎 Gıda Üretim Endeksi",
        "livestock_pin": "🐄 Hayvancılık Üretim Endeksi",
        "non_food_pin": "📦 Gıda Dışı Tarım Ürünleri Endeksi"
    }

    # -----------------------------------------------------------------------------
    # FİLTRELEME VE GÖSTERİM MANTIĞI
    # -----------------------------------------------------------------------------
    raw_categories = sorted(df_raw[df_raw['country_or_area'] == selected_country]['category'].unique())

    # Türkçe gösterim haritası oluşturma
    display_cat_map = {c: CATEGORY_TR_MAP.get(c, c) for c in raw_categories}
    reverse_cat_map = {v: k for k, v in display_cat_map.items()}

    display_category_options = list(display_cat_map.values())

    # Sol Menü / Arayüz Seçimi
    selected_display_cat = st.selectbox("Endeks Türü Seçin:", display_category_options)

    # Arka Plan Veri Filtreleme
    selected_item = reverse_cat_map[selected_display_cat]

    # Yıl Aralığı
    min_year = int(df_raw['year'].min().year) if isinstance(df_raw['year'].min(), pd.Timestamp) else int(df_raw['year'].min())
    max_year = int(df_raw['year'].max().year) if isinstance(df_raw['year'].max(), pd.Timestamp) else int(df_raw['year'].max())

    selected_years = st.slider("Yıl Aralığı:", min_year, max_year, (min_year, max_year))
    #df_raw['year'] = pd.to_numeric(df_raw['year'], errors='coerce').fillna(0).astype(int)
    # Filtrelenmiş Dataframe
    df_filtered = df_raw[
        (df_raw['country_or_area'] == selected_country) &
        (df_raw['category'] == selected_item) &
        (df_raw['year'] >= selected_years[0]) &
        (df_raw['year'] <= selected_years[1])
    ].sort_values('year')

    #st.write(f"**{selected_country}** için **{selected_item}** verilerinin zaman içindeki değişimi ve temel istatistikleri.")
    

# -----------------------------------------------------------------------------
# 4. ANA EKRAN İÇERİKLERİ
# -----------------------------------------------------------------------------
# --- MODÜL 1: GENEL BAKIŞ & EDA ---
#df_filtered=df_raw.copy()  # Varsayılan olarak tüm veri setini kullan

if menu_option == "🏠 Genel Bakış & EDA":
    st.title("🌾 Genel Bakış ve Keşifsel Analiz")
    st.markdown("---")

    # KPI Kartları
    if not df_filtered.empty:
        col1, col2, col3, col4 = st.columns(4)
        latest_val = df_filtered.iloc[-1]['value']
        first_val = df_filtered.iloc[0]['value']
        total_change = ((latest_val - first_val) / first_val) * 100
        mean_val = df_filtered['value'].mean()

        with col1:
            st.markdown(f"<div class='metric-card'><div class='metric-label'>Son Değer ({df_filtered.iloc[-1]['year']})</div><div class='metric-value'>{latest_val:.2f}</div></div>", unsafe_allow_html=True)
        with col2:
            st.markdown(f"<div class='metric-card'><div class='metric-label'>Başlangıç ({df_filtered.iloc[0]['year']})</div><div class='metric-value'>{first_val:.2f}</div></div>", unsafe_allow_html=True)
        with col3:
            st.markdown(f"<div class='metric-card'><div class='metric-label'>Toplam Değişim</div><div class='metric-value'>%{total_change:+.1f}</div></div>", unsafe_allow_html=True)
        with col4:
            st.markdown(f"<div class='metric-card'><div class='metric-label'>Ortalama Endeks</div><div class='metric-value'>{mean_val:.2f}</div></div>", unsafe_allow_html=True)

    st.markdown("###")
    #st.write(f"Seçili Category Değeri: {selected_item}")

    tab1, tab2, tab3, tab4 = st.tabs(["📊 Zaman Grafiği", "📄 Veri Tablosu", "Boş & Negatif Değerler", "Trendler"])
    with tab1:
        fig = px.line(
            df_filtered, x='year', y='value',
            title=f"{selected_country} - {selected_display_cat} Trendi",
            markers=True, line_shape='spline',
            color_discrete_sequence=['#2b5c25']
        )
        fig.update_layout(template="plotly_white", xaxis_title="Yıl", yaxis_title="Endeks Değeri")
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.dataframe(df_filtered[['year', 'country_or_area', 'category', 'value', 'unit']], use_container_width=True)

    with tab3:
        st.subheader("Boş ve Negatif Değerler")
        #st.write(df_filtered['value'].describe())
        eda.render_quality_tab(df_raw)
    with tab4:
        st.subheader("Uzun Vadeli Trend ve Büyüme Hızı")

        eda_category = selected_item
        start_y, end_y = int(selected_years[0]), int(selected_years[1])

        df_eda = eda.prepare_eda_dataframe(df_raw)
        df_range = df_eda[
            (df_eda["category"] == eda_category)
            & (df_eda["year"].between(start_y, end_y))
        ]

        if df_range.empty:
            st.warning("Seçilen kategori ve yıl aralığı için veri bulunamadı.")
        else:
            countries = sorted(df_range["country_or_area"].unique().tolist())
            default_regions = [
                c for c in [selected_country, "World", "Europe", "Asia", "Africa"]
                if c in countries
            ]
            selected_regions = st.multiselect(
                "Küresel / Bölgesel / Ülke Serileri",
                options=countries,
                default=list(dict.fromkeys(default_regions))[:4] or countries[:3],
                key="tab_eda_regions",
            )

            if selected_regions:
                fig_trend = go.Figure()
                for reg in selected_regions:
                    s = (
                        df_range[df_range["country_or_area"] == reg]
                        .groupby("year")["value"]
                        .mean()
                        .sort_index()
                    )
                    if not s.empty:
                        fig_trend.add_scatter(x=s.index, y=s.values, mode="lines", name=reg)
                fig_trend.update_layout(
                    title=f"{selected_display_cat} — Uzun Vadeli Değişim ({start_y}–{end_y})",
                    xaxis_title="Yıl",
                    yaxis_title="Değer",
                    template="plotly_dark",
                )
                st.plotly_chart(fig_trend, use_container_width=True)

            col_d1, col_d2 = st.columns(2)
            with col_d1:
                dev_pool = st.multiselect(
                    "Gelişmiş Ülkeler / Gruplar",
                    options=countries,
                    default=[c for c in ["United States", "Germany", "France", "Japan", "United Kingdom"] if c in countries],
                    key="tab_eda_dev",
                )
            with col_d2:
                devg_pool = st.multiselect(
                    "Gelişmekte Olan Ülkeler / Gruplar",
                    options=countries,
                    default=[c for c in [selected_country, "Brazil", "India", "China", "Indonesia"] if c in countries],
                    key="tab_eda_devg",
                )

            dev_idx = eda.build_group_normalized_index(df_range, dev_pool)
            devg_idx = eda.build_group_normalized_index(df_range, devg_pool)

            if not dev_idx.empty and not devg_idx.empty:
                fig_grp = go.Figure()
                fig_grp.add_scatter(x=dev_idx.index, y=dev_idx.values, mode="lines", name="Gelişmiş (Başlangıç=100)")
                fig_grp.add_scatter(x=devg_idx.index, y=devg_idx.values, mode="lines", name="Gelişmekte Olan (Başlangıç=100)")
                fig_grp.update_layout(
                    title="Normalize Üretim Endeksi Büyüme Seyri",
                    xaxis_title="Yıl",
                    yaxis_title="Endeks (Başlangıç = 100)",
                    template="plotly_dark",
                )
                st.plotly_chart(fig_grp, use_container_width=True)
                st.dataframe(eda.compute_growth_summary(dev_idx, devg_idx).round(2), use_container_width=True, hide_index=True)
            else:
                st.info("Büyüme hızı kıyaslaması için her iki grupta da en az bir seri seçin.")


# --- MODÜL 2: ZAMAN SERİSİ ANALİZİ ---
elif menu_option == "📈 Zaman Serisi & Kırılmalar":
    st.title("📈 Zaman Serisi Özellikleri ve Durağanlık")

    if df_filtered.shape[0] < 10:
        st.warning("Durağanlık testi ve analiz için lütfen daha geniş bir yıl aralığı seçin.")
    else:
        # Durağanlık Testi (ADF ve KPSS Testleri)
        tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["ADF & KPSS testleri", "Fark alma (differencing)", "Trend ayrıştırma (Decomposition)" , "Yapısal kırılma analizi", "Chow Testi", "Anomali Tespiti"])
        with tab1:
            st.subheader("🧪 Durağanlık Testleri (ADF & KPSS)")
            # Doğrudan ekrandaki df_filtered'ı veriyoruz, içeride hallediyor!
            test_results = ts.run_stationarity_tests_from_df(df_filtered)

            if "error" in test_results:
                st.warning(test_results["error"])
            else:
                col_adf, col_kpss = st.columns(2)

                with col_adf:
                    st.markdown("### 📊 ADF Testi")
                    adf = test_results["adf"]
                    st.write(f"- Test İstatistiği: `{adf['stat']:.4f}`")
                    st.write(f"- p-değeri: `{adf['p_value']:.4f}`")
                    if adf["is_stationary"]:
                        st.success("✅ Seri **Durağan**")
                    else:
                        st.warning("⚠️ Seri **Durağan Değil**")

                with col_kpss:
                    st.markdown("### 📉 KPSS Testi")
                    kpss_res = test_results["kpss"]
                    st.write(f"- Test İstatistiği: `{kpss_res['stat']:.4f}`")
                    st.write(f"- p-değeri: `{kpss_res['p_value']:.4f}`")
                    if kpss_res["is_stationary"]:
                        st.success("✅ Seri **Durağan**")
                    else:
                        st.warning("⚠️ Seri **Durağan Değil**")
        with tab2:
            st.subheader("📉 Fark Alma (Differencing) ile Durağanlık Dönüşümü")
            st.markdown(
                "Seri durağan değilse (birim kök içeriyorsa), ardışık yıllar arasındaki "
                "farkı alarak trendi ortadan kaldırabilir ve seriyi **durağan** hale getirebiliriz."
            )

            # Kullanıcıya fark türü seçtiriyoruz
            diff_option = st.radio(
                "Fark Alma Yöntemi Seçin:",
                [
                    "Normal Fark ($y_t - y_{t-1}$)",
                    r"Logaritmik Fark ($\Delta \log(y_t)$)",
                ],
                horizontal=True,
            )
            
            selected_diff_type = "Logaritmik Fark" if "Logaritmik" in diff_option else "Normal Fark"

            # Fonksiyonu çalıştır
            diff_results = ts.run_differencing_and_tests(df_filtered, diff_type=selected_diff_type)

            if "error" in diff_results:
                st.warning(diff_results["error"])
            else:
                trans_series = diff_results["transformed_series"]
                
                col_d1, col_d2 = st.columns(2)
                
                with col_d1:
                    st.markdown("### 📊 Farkı Alınmış Serinin ADF Testi")
                    adf = diff_results.get("adf", {})
                    st.write(f"- Test İstatistiği: `{adf.get('stat', 0):.4f}`")
                    st.write(f"- p-değeri: `{adf.get('p_value', 1):.4f}`")
                    if adf.get("is_stationary", False):
                        st.success("✅ **Harika!** Fark alındıktan sonra seri **Durağan** hale geldi.")
                    else:
                        st.warning("⚠️ Seri hâlâ durağan değil (ikinci fark gerekebilir).")

                with col_d2:
                    st.markdown("### 📉 Farkı Alınmış Serinin KPSS Testi")
                    kpss_res = diff_results.get("kpss", {})
                    st.write(f"- Test İstatistiği: `{kpss_res.get('stat', 0):.4f}`")
                    st.write(f"- p-değeri: `{kpss_res.get('p_value', 0):.4f}`")
                    if kpss_res.get("is_stationary", False):
                        st.success("✅ KPSS testine göre seri **Durağan**.")
                    else:
                        st.info("ℹ️ KPSS testi hala trend/yapı görebiliyor olabilir.")

                # Görselleştirme
                st.markdown("---")
                st.markdown("### 📈 Farkı Alınmış Zaman Serisi Grafiği")
                fig_diff = px.line(
                    x=trans_series.index,
                    y=trans_series.values,
                    title=f"{selected_country} - {selected_item} ({selected_diff_type})",
                    markers=True
                )
                fig_diff.update_layout(
                    template="plotly_white", 
                    xaxis_title="Yıl", 
                    yaxis_title="Fark Değeri"
                )
                st.plotly_chart(fig_diff, use_container_width=True)
        with tab3:
            st.subheader("📉 Trend Ayrıştırma (Decomposition)")
            st.markdown(
                "Yıllık verilerde mevsimsellik bulunmaz. Bu analiz, seriyi **Uzun Vadeli"
                " Trend** ve **Düzensiz Dalgalanmalar (Şoklar)** olarak ikiye ayırır."
            )
            decomp_results = ts.run_time_series_decomposition(df_filtered)

            if "error" in decomp_results:
                st.warning(decomp_results["error"])
            else:
                trend_vals = decomp_results["trend"]
                resid_vals = decomp_results["resid"]
                obs_vals = decomp_results["observed"]

                # 1. Uzun Vadeli Trend Grafiği
                st.markdown("### 📈 Uzun Vadeli Trend Bileşeni")
                fig_trend = px.line(
                    x=obs_vals.index,
                    y=trend_vals,
                    title=f"{selected_country} - {selected_item} Uzun Vadeli Trend",
                    markers=True,
                )
                fig_trend.update_layout(
                    template="plotly_white", xaxis_title="Yıl", yaxis_title="Trend Değeri"
                )
                st.plotly_chart(fig_trend, use_container_width=True)

                # 2. Düzensiz Dalgalanmalar / Kriz Şokları Grafiği
                st.markdown("### ⚡ Düzensiz Dalgalanmalar ve Şoklar (Residual)")
                st.markdown(
                    "Trendden sapan ani zirveler veya çukurlar, o yıllarda yaşanan majör"
                    " tarımsal veya ekonomik krizlerin birer habercisi olabilir."
                )
                fig_resid = px.bar(
                    x=obs_vals.index,
                    y=resid_vals,
                    title=f"{selected_country} - {selected_item} Kalıntı / Şok Analizi",
                )
                fig_resid.update_layout(
                    template="plotly_white", xaxis_title="Yıl", yaxis_title="Kalıntı Değer"
                )
                st.plotly_chart(fig_resid, use_container_width=True)
        with tab4:
            st.subheader("⚡ Yapısal Kırılma ve Rejim Değişikliği Analizi")
            st.markdown(
                "Bu analiz, tarımsal üretim endeksinde **ani yön değişikliklerine** ve"
                " dış şoklara (krizler, reformlar, iklimsel kırılmalar) işaret eden"
                " potansiyel kırılma yıllarını tespit eder."
            )

            break_results = ts.detect_structural_breaks(df_filtered)

            if "error" in break_results:
                st.warning(break_results["error"])
            else:
                obs_series = break_results["series"]
                roll_mean = break_results["rolling_mean"]
                breaks = break_results["breaks"]

                # Grafik Oluşturma
                fig_break = px.line(
                    x=obs_series.index,
                    y=obs_series.values,
                    title=f"{selected_country} - {selected_item} Yapısal Kırılma Tespiti",
                    markers=True,
                )

                # Hareketli ortalamayı ekleyelim
                fig_break.add_scatter(
                    x=obs_series.index,
                    y=roll_mean,
                    mode="lines",
                    name="3 Yıllık Hareketli Ortalama",
                    line=dict(dash="dash", color="orange"),
                )

                # Kırılma noktalarını vurgulayalım
                if not breaks.empty:
                    fig_break.add_scatter(
                        x=breaks.index,
                        y=obs_series.loc[breaks.index],
                        mode="markers",
                        name="Olası Kırılma / Şok Yılı",
                        marker=dict(size=12, color="red", symbol="x"),
                    )

                fig_break.update_layout(
                    template="plotly_white", xaxis_title="Yıl", yaxis_title="Değer"
                )
                st.plotly_chart(fig_break, use_container_width=True)

                # Bilgilendirme tablosu / metni
                if not breaks.empty:
                    st.markdown(
                        "### 📌 Tespit Edilen Kritik Eşik / Şok Yılları:"
                    )
                    for yr in breaks.index:
                        st.warning(
                            f"**{int(yr)}** yılında trendde standart sapmanın üzerine çıkan"
                            " keskin bir değişim/şok gözlendi."
                        )
                else:
                    st.info(
                        "Seçilen aralıkta belirgin bir ani yapısal kırılma eşiği aşılmadı,"
                        " seri daha istikrarlı bir trend izliyor."
                    )

        with tab5:
            start_y, end_y = int(selected_years[0]), int(selected_years[1])

            try:
                s_brk = ts.prepare_series(df_filtered, start_y, end_y)
            except ValueError:
                s_brk = pd.Series(dtype=float)

            if s_brk.empty or len(s_brk) < 12:
                st.info("Yapısal kırılma analizi için seçilen aralıkta en az 12 yıllık veri gerekli.")
            else:
                col_b1, col_b2 = st.columns(2)
                with col_b1:
                    max_breaks = st.slider("Maksimum Kırılma Sayısı (BIC)", 1, 5, 3, key="brk_max_k")
                with col_b2:
                    min_seg = st.slider("Minimum Rejim Uzunluğu (Yıl)", 3, 10, 5, key="brk_min_seg")

                bp_res = ts.detect_multiple_breaks(s_brk, max_breaks=max_breaks, min_segment=min_seg)
                detected_breaks = bp_res.get("breaks", [])

                default_candidates = [
                    y for y in [1973, 1979, 1991, 2008]
                    if int(s_brk.index.min()) < y < int(s_brk.index.max())
                ]
                chow_years = st.multiselect(
                    "Chow Testi — Kriz / Aday Yıllar",
                    options=list(range(int(s_brk.index.min()) + min_seg, int(s_brk.index.max()) - min_seg + 1)),
                    default=default_candidates,
                    key="chow_years",
                )

                fig_brk = go.Figure()
                fig_brk.add_scatter(x=s_brk.index, y=s_brk.values, mode="lines+markers", name="Seri", line=dict(color="royalblue"))

                for yr in detected_breaks:
                    fig_brk.add_vline(x=yr, line_dash="dash", line_color="gold", annotation_text=f"BP:{yr}")
                for yr in chow_years:
                    fig_brk.add_vline(x=yr, line_dash="dot", line_color="tomato", annotation_text=f"Chow:{yr}")

                fig_brk.update_layout(
                    title=f"{selected_country} ({selected_display_cat}) — Yapısal Kırılmalar",
                    xaxis_title="Yıl",
                    yaxis_title="Değer",
                    template="plotly_dark",
                )
                st.plotly_chart(fig_brk, use_container_width=True)

                if detected_breaks:
                    st.success(
                        f"BIC ile seçilen kırılma yılları ({bp_res['best_k']} kırılma): "
                        f"{', '.join(map(str, detected_breaks))}"
                    )
                if not bp_res.get("bic_table", pd.DataFrame()).empty:
                    st.dataframe(bp_res["bic_table"].round(3), use_container_width=True, hide_index=True)

                if chow_years:
                    chow_rows = [ts.chow_test(s_brk, yr) for yr in chow_years]
                    st.dataframe(pd.DataFrame(chow_rows).round(4), use_container_width=True, hide_index=True)

        with tab6:
            st.markdown("---")
            st.subheader("🚨 Anomali Tespiti (Adım 4.1 — Isolation Forest & Artık Analizi)")

            start_y, end_y = int(selected_years[0]), int(selected_years[1])

            try:
                s_anom = ts.prepare_series(df_filtered, start_y, end_y)
            except ValueError:
                s_anom = pd.Series(dtype=float)

            col_a1, col_a2 = st.columns(2)
            with col_a1:
                contamination = st.slider("Isolation Forest Oranı (contamination)", 0.02, 0.25, 0.08, 0.01, key="anom_cont")
            with col_a2:
                z_thresh = st.slider("Artık Z-Skor Eşiği", 1.5, 3.5, 2.0, 0.1, key="anom_z")

            anom_res = ts.detect_anomalies(s_anom, contamination=contamination, residual_z_threshold=z_thresh)

            if "error" in anom_res:
                st.warning(anom_res["error"])
            else:
                df_a = anom_res["df"]
                anom_rows = anom_res["anomalies"]

                fig_a = go.Figure()
                fig_a.add_scatter(
                    x=df_a["Yıl"], y=df_a["Değer"],
                    mode="lines+markers", name="Seri", line=dict(color="royalblue"),
                )
                fig_a.add_scatter(
                    x=df_a["Yıl"], y=df_a["Trend"],
                    mode="lines", name="Doğrusal Trend", line=dict(color="gray", dash="dash"),
                )

                neg = anom_rows[anom_rows["Artık (Residual)"] < 0]
                pos = anom_rows[anom_rows["Artık (Residual)"] >= 0]

                if not neg.empty:
                    fig_a.add_scatter(
                        x=neg["Yıl"], y=neg["Değer"],
                        mode="markers", name="Çöküş / Negatif Şok",
                        marker=dict(color="crimson", size=11, symbol="x"),
                    )
                if not pos.empty:
                    fig_a.add_scatter(
                        x=pos["Yıl"], y=pos["Değer"],
                        mode="markers", name="Rekor / Pozitif Şok",
                        marker=dict(color="gold", size=11, symbol="diamond"),
                    )

                fig_a.update_layout(
                    title=f"{selected_country} ({selected_display_cat}) — Anomali Tespiti",
                    xaxis_title="Yıl", yaxis_title="Değer", template="plotly_dark",
                )
                st.plotly_chart(fig_a, use_container_width=True)

                c1, c2, c3 = st.columns(3)
                c1.metric("Toplam Anomali", int(len(anom_rows)))
                c2.metric("Çöküş Yılı", int(len(neg)))
                c3.metric("Rekor / Şok Yılı", int(len(pos)))

                if not anom_rows.empty:
                    cols_show = ["Yıl", "Tip", "Değer", "YoY (%)", "Artık Z-Skor", "IF_Skor", "Tarihsel Not"]
                    st.dataframe(anom_rows[cols_show].round(3), use_container_width=True, hide_index=True)
                else:
                    st.info("Seçilen eşiklerle anomali bulunamadı.")
elif menu_option == "🤖 ARIMA Tahminleme":

    st.title("🤖 Zaman Serisi Tahminleme")
    st.markdown(
        "Geçmiş yıllar üzerinde model doğrulaması veya geleceğe yönelik "
        "tahmin yapabilirsiniz."
    )

    # Ortak senaryo ve pencere kontrolleri (tüm sekmeler aynı pencereyi kullanır)
    col_s1, col_s2 = st.columns(2)

    with col_s1:
        backtest_years = st.slider(
            "Mevcut yıllardan kaç yıl test edilsin?",
            min_value=1,
            max_value=10,
            value=3,
            key="backtest_years",
            help="Veri setinin seçilen bitiş yılındaki son yılları tahmin eder.",
        )

    with col_s2:
        future_years = st.slider(
            "İleriye kaç yıl tahmin yapılsın?",
            min_value=1,
            max_value=10,
            value=4,
            key="future_years",
            help="Seçilen bitiş yılından sonraki yılları tahmin eder.",
        )

    scenario = st.radio(
        "Tahmin senaryosu:",
        ["Mevcut yılları test et", "Geleceği tahmin et"],
        horizontal=True,
        key="forecast_scenario",
    )

    start_year, end_year = map(int, selected_years)

    if scenario == "Mevcut yılları test et":
        train_end = end_year - backtest_years
        test_start = train_end + 1
        test_end = end_year
        horizon = backtest_years

        if train_end < start_year:
            st.warning(
                "Test süresi seçilen eğitim aralığı için çok uzun. "
                "Yıl aralığını genişletin veya test yılını azaltın."
            )
            st.stop()

        train_years = (start_year, train_end)
        df_train = df_filtered[
            pd.to_numeric(df_filtered["year"], errors="coerce").between(start_year, train_end)
        ].copy()

        st.info(
            f"Eğitim: {start_year}–{train_end} | "
            f"Tahmin ve doğrulama: {test_start}–{test_end}"
        )

        actual_df = df_raw[
            (df_raw["country_or_area"] == selected_country)
            & (df_raw["category"] == selected_item)
        ].copy()
        actual_df["year"] = pd.to_numeric(actual_df["year"], errors="coerce")
        actual_df["value"] = pd.to_numeric(actual_df["value"], errors="coerce")

        actual = (
            actual_df[actual_df["year"].between(test_start, test_end)]
            .dropna(subset=["year", "value"])
            .groupby("year")["value"]
            .mean()
            .sort_index()
        )
    else:
        horizon = future_years
        train_years = (start_year, end_year)

        df_train = df_filtered[
            pd.to_numeric(df_filtered["year"], errors="coerce").between(start_year, end_year)
        ].copy()

        test_start = end_year + 1
        test_end = end_year + horizon

        st.info(
            f"Eğitim: {start_year}–{end_year} | "
            f"Gelecek tahmini: {test_start}–{test_end}"
        )
        actual = pd.Series(dtype=float)

    # Ortak model çıktıları (sekmeler arası senkron)
    arima_res = ts.run_auto_arima_forecast(
        df_train,
        train_years,
        forecast_horizon=horizon,
    )
    holt_res = ts.run_holt_forecast(
        df_raw=df_raw,
        df_filtered=df_train,
        country=selected_country,
        category=selected_item,
        selected_years=train_years,
        forecast_horizon=horizon,
    )
    prophet_res = ts.run_prophet_forecast(
        df_train,
        train_years,
        forecast_horizon=horizon,
    )

    ml_model_choice = "XGBoost"
    ml_res = ts.run_ml_tree_forecast(
        df_train,
        train_years,
        forecast_horizon=horizon,
        model_choice=ml_model_choice.lower(),
    )
    st.session_state.ml_res = ml_res 
    st.session_state.ml_model_choice = ml_model_choice 


    tab_arima, tab_prophet, tab_ml, tab_compare = st.tabs([
        "AutoARIMA & Holt",
        "Prophet",
        "XGBoost / LightGBM",
        "Karşılaştırma",
    ])

    with tab_arima:
        col_m1, col_m2 = st.columns(2)

        # ---------------- AutoARIMA ----------------
        with col_m1:
            st.subheader("📈 AutoARIMA Projeksiyonu")

            if "error" in arima_res:
                st.warning(arima_res["error"])
            else:
                obs = arima_res["observed"]
                fc = arima_res["forecast"]
                ci = arima_res["conf_int"]

                fig = go.Figure()
                fig.add_scatter(
                    x=obs.index, y=obs.values, mode="lines+markers",
                    name="Eğitim Verisi", line=dict(color="royalblue"),
                )
                fig.add_scatter(
                    x=[obs.index[-1], fc.index[0]], y=[obs.iloc[-1], fc.iloc[0]],
                    mode="lines", line=dict(color="green", dash="dash"),
                    showlegend=False, hoverinfo="skip",
                )
                fig.add_scatter(
                    x=fc.index, y=fc.values, mode="lines+markers",
                    name="ARIMA Tahmini", line=dict(color="green", dash="dash", width=3),
                )
                fig.add_scatter(
                    x=list(ci.index) + list(ci.index[::-1]),
                    y=list(ci["upper"]) + list(ci["lower"][::-1]),
                    fill="toself", fillcolor="rgba(0,128,0,0.12)",
                    line=dict(color="rgba(0,0,0,0)"), name="%95 Tahmin Aralığı",
                    hoverinfo="skip",
                )
                if not actual.empty:
                    fig.add_scatter(
                        x=[obs.index[-1], actual.index[0]], y=[obs.iloc[-1], actual.iloc[0]],
                        mode="lines", line=dict(color="red", dash="dot"),
                        showlegend=False, hoverinfo="skip",
                    )
                    fig.add_scatter(
                        x=actual.index, y=actual.values, mode="lines+markers",
                        name="Gerçek Değer", line=dict(color="red", width=2),
                    )
                fig.update_layout(
                    title=f"{selected_country} - AutoARIMA",
                    xaxis_title="Yıl", yaxis_title="Değer", template="plotly_dark",
                )
                st.plotly_chart(fig, use_container_width=True)

                result = pd.DataFrame({
                    "Yıl": fc.index,
                    "ARIMA Tahmini": fc.values,
                    "Alt Sınır": ci["lower"].values,
                    "Üst Sınır": ci["upper"].values,
                })
                if not actual.empty:
                    result["Gerçek Değer"] = actual.reindex(result["Yıl"]).to_numpy()
                    metrics = ts.calculate_metrics(actual, fc)
                    st.write("**ARIMA doğruluk ölçümleri**")
                    st.dataframe(pd.DataFrame([metrics]).round(3), use_container_width=True, hide_index=True)

                st.dataframe(result.round(3), use_container_width=True, hide_index=True)

        # ---------------- Holt ----------------
        with col_m2:
            st.subheader("📉 Holt Doğrusal Trend Projeksiyonu")

            if "error" in holt_res:
                st.warning(holt_res["error"])
            else:
                obs = holt_res["observed"]
                fc = holt_res["forecast"]

                fig = go.Figure()
                fig.add_scatter(
                    x=obs.index, y=obs.values, mode="lines+markers",
                    name="Eğitim Verisi", line=dict(color="royalblue"),
                )
                fig.add_scatter(
                    x=[obs.index[-1], fc.index[0]], y=[obs.iloc[-1], fc.iloc[0]],
                    mode="lines", line=dict(color="orange", dash="dash"),
                    showlegend=False, hoverinfo="skip",
                )
                fig.add_scatter(
                    x=fc.index, y=fc.values, mode="lines+markers",
                    name="Holt Tahmini", line=dict(color="orange", dash="dash", width=3),
                )
                if not actual.empty:
                    fig.add_scatter(
                        x=[obs.index[-1], actual.index[0]], y=[obs.iloc[-1], actual.iloc[0]],
                        mode="lines", line=dict(color="red", dash="dot"),
                        showlegend=False, hoverinfo="skip",
                    )
                    fig.add_scatter(
                        x=actual.index, y=actual.values, mode="lines+markers",
                        name="Gerçek Değer", line=dict(color="red", width=2),
                    )
                fig.update_layout(
                    title=f"{selected_country} - Holt",
                    xaxis_title="Yıl", yaxis_title="Değer", template="plotly_dark",
                )
                st.plotly_chart(fig, use_container_width=True)

                result = pd.DataFrame({
                    "Yıl": fc.index,
                    "Holt Tahmini": fc.values,
                })
                if not actual.empty:
                    result["Gerçek Değer"] = actual.reindex(result["Yıl"]).to_numpy()
                    metrics = ts.calculate_metrics(actual, fc)
                    st.write("**Holt doğruluk ölçümleri**")
                    st.dataframe(pd.DataFrame([metrics]).round(3), use_container_width=True, hide_index=True)

                st.dataframe(result.round(3), use_container_width=True, hide_index=True)

    with tab_prophet:
        st.title("Prophet Modeli")

        if "error" in prophet_res:
            st.warning(prophet_res["error"])
        else:
            obs = prophet_res["observed"]
            fc = prophet_res["forecast"]
            ci = prophet_res["conf_int"]

            fig = go.Figure()
            fig.add_scatter(
                x=obs.index, y=obs.values, mode="lines+markers",
                name="Eğitim Verisi", line=dict(color="royalblue"),
            )
            fig.add_scatter(
                x=[obs.index[-1], fc.index[0]], y=[obs.iloc[-1], fc.iloc[0]],
                mode="lines", line=dict(color="mediumpurple", dash="dash"),
                showlegend=False, hoverinfo="skip",
            )
            fig.add_scatter(
                x=fc.index, y=fc.values, mode="lines+markers",
                name="Prophet Tahmini", line=dict(color="mediumpurple", dash="dash", width=3),
            )
            fig.add_scatter(
                x=list(ci.index) + list(ci.index[::-1]),
                y=list(ci["upper"]) + list(ci["lower"][::-1]),
                fill="toself", fillcolor="rgba(147,112,219,0.15)",
                line=dict(color="rgba(0,0,0,0)"), name="%95 Tahmin Aralığı",
                hoverinfo="skip",
            )
            if not actual.empty:
                fig.add_scatter(
                    x=[obs.index[-1], actual.index[0]], y=[obs.iloc[-1], actual.iloc[0]],
                    mode="lines", line=dict(color="red", dash="dot"),
                    showlegend=False, hoverinfo="skip",
                )
                fig.add_scatter(
                    x=actual.index, y=actual.values, mode="lines+markers",
                    name="Gerçek Değer", line=dict(color="red", width=2),
                )
            fig.update_layout(
                title=f"{selected_country} - Prophet",
                xaxis_title="Yıl", yaxis_title="Değer", template="plotly_dark",
            )
            st.plotly_chart(fig, use_container_width=True)

            result = pd.DataFrame({
                "Yıl": fc.index,
                "Prophet Tahmini": fc.values,
                "Alt Sınır": ci["lower"].values,
                "Üst Sınır": ci["upper"].values,
            })
            if not actual.empty:
                result["Gerçek Değer"] = actual.reindex(result["Yıl"]).to_numpy()
                metrics = ts.calculate_metrics(actual, fc)
                st.write("**Prophet doğruluk ölçümleri**")
                st.dataframe(pd.DataFrame([metrics]).round(3), use_container_width=True, hide_index=True)

            st.dataframe(result.round(3), use_container_width=True, hide_index=True)

    with tab_ml:
        ml_model_choice = st.radio(
            "ML Ağaç Modeli:",
            ["XGBoost", "LightGBM"],
            horizontal=True,
            key="ml_tree_choice",
        )
        ml_res = ts.run_ml_tree_forecast(
            df_train,
            train_years,
            forecast_horizon=horizon,
            model_choice=ml_model_choice.lower(),
        )
        st.session_state.ml_res = ml_res 
        st.session_state.ml_model_choice = ml_model_choice 


        st.title(f"{ml_model_choice} (Kaymalı Pencere)")
        st.caption("Özellikler: lag_1, lag_2, lag_3, roll_mean_3, roll_std_3, growth_1")

        if "error" in ml_res:
            st.warning(ml_res["error"])
        else:
            obs = ml_res["observed"]
            fc = ml_res["forecast"]
            ci = ml_res["conf_int"]

            fig = go.Figure()
            fig.add_scatter(
                x=obs.index, y=obs.values, mode="lines+markers",
                name="Eğitim Verisi", line=dict(color="royalblue"),
            )
            fig.add_scatter(
                x=[obs.index[-1], fc.index[0]], y=[obs.iloc[-1], fc.iloc[0]],
                mode="lines", line=dict(color="teal", dash="dash"),
                showlegend=False, hoverinfo="skip",
            )
            fig.add_scatter(
                x=fc.index, y=fc.values, mode="lines+markers",
                name=f"{ml_model_choice} Tahmini", line=dict(color="teal", dash="dash", width=3),
            )
            fig.add_scatter(
                x=list(ci.index) + list(ci.index[::-1]),
                y=list(ci["upper"]) + list(ci["lower"][::-1]),
                fill="toself", fillcolor="rgba(0,128,128,0.15)",
                line=dict(color="rgba(0,0,0,0)"), name="%95 Tahmin Aralığı",
                hoverinfo="skip",
            )
            if not actual.empty:
                fig.add_scatter(
                    x=[obs.index[-1], actual.index[0]], y=[obs.iloc[-1], actual.iloc[0]],
                    mode="lines", line=dict(color="red", dash="dot"),
                    showlegend=False, hoverinfo="skip",
                )
                fig.add_scatter(
                    x=actual.index, y=actual.values, mode="lines+markers",
                    name="Gerçek Değer", line=dict(color="red", width=2),
                )
            fig.update_layout(
                title=f"{selected_country} - {ml_model_choice}",
                xaxis_title="Yıl", yaxis_title="Değer", template="plotly_dark",
            )
            st.plotly_chart(fig, use_container_width=True)

            result = pd.DataFrame({
                "Yıl": fc.index,
                f"{ml_model_choice} Tahmini": fc.values,
                "Alt Sınır": ci["lower"].values,
                "Üst Sınır": ci["upper"].values,
            })
            if not actual.empty:
                result["Gerçek Değer"] = actual.reindex(result["Yıl"]).to_numpy()
                metrics = ts.calculate_metrics(actual, fc)
                st.write(f"**{ml_model_choice} doğruluk ölçümleri**")
                st.dataframe(pd.DataFrame([metrics]).round(3), use_container_width=True, hide_index=True)

            st.dataframe(result.round(3), use_container_width=True, hide_index=True)
    with tab_compare:
        st.title("Model Karşılaştırması")
        ml_res = st.session_state.ml_res 
        ml_model_choice = st.session_state.ml_model_choice

        models = [
            ("AutoARIMA", arima_res),
            ("Holt", holt_res),
            ("Prophet", prophet_res),
            (ml_model_choice, ml_res),
        ]

        if not actual.empty:
            rows = []
            for name, res in models:
                if isinstance(res, dict) and "error" not in res:
                    m = ts.calculate_metrics(actual, res["forecast"])
                    m["Model"] = name
                    rows.append(m)
            if rows:
                st.dataframe(pd.DataFrame(rows).set_index("Model").round(3), use_container_width=True)
            else:
                st.info("Karşılaştırılabilecek metrik bulunamadı.")
        else:
            fc_years = list(range(train_years[1] + 1, train_years[1] + horizon + 1))
            wide = pd.DataFrame({"Yıl": fc_years})
            for name, res in models:
                if isinstance(res, dict) and "error" not in res:
                    wide[name] = res["forecast"].reindex(fc_years).to_numpy()
            st.info("Gelecek tahmini modunda gerçek değer yok; model tahminleri yan yana gösteriliyor:")
            st.dataframe(wide.round(3), use_container_width=True, hide_index=True)


elif menu_option == "🗺️ Ülke Karşılaştırmaları":
    st.subheader("🔗 Çapraz Ülke / Bölge Korelasyonları")

    df_corr_src = df_raw[df_raw["category"] == selected_item]
    all_countries = sorted(df_corr_src["country_or_area"].dropna().unique().tolist())

    default_corr = [
        c for c in [selected_country, "Turkey", "Brazil", "India", "China", "United States", "Germany"]
        if c in all_countries
    ]
    corr_countries = st.multiselect(
        "Korelasyon Matrisine Dahil Edilecek Ülkeler / Bölgeler",
        options=all_countries,
        default=list(dict.fromkeys(default_corr))[:6] or all_countries[:4],
        key="corr_countries",
    )

    col_c1, col_c2, col_c3 = st.columns(3)
    with col_c1:
        corr_method = st.selectbox("Yöntem", ["pearson", "spearman"], key="corr_method")
    with col_c2:
        corr_basis = st.radio(
            "Seri Bazı",
            ["Yıllık Değişim (% YoY)", "Ham Endeks Seviyesi"],
            horizontal=False,
            key="corr_basis",
        )
    with col_c3:
        min_overlap = st.slider("Min. Ortak Yıl", 5, 30, 10, key="corr_min_periods")

    corr_res = ts.compute_cross_country_correlation(
        df_raw=df_raw,
        category=selected_item,
        countries=corr_countries,
        year_range=(int(selected_years[0]), int(selected_years[1])),
        method=corr_method,
        use_returns=(corr_basis == "Yıllık Değişim (% YoY)"),
        min_periods=min_overlap,
    )

    if "error" in corr_res:
        st.info(corr_res["error"])
    else:
        corr_df = corr_res["corr_matrix"]

        fig_corr = go.Figure(
            data=go.Heatmap(
                z=corr_df.values,
                x=corr_df.columns,
                y=corr_df.index,
                zmin=-1,
                zmax=1,
                colorscale="RdBu_r",
                text=np.round(corr_df.values, 2),
                texttemplate="%{text}",
            )
        )
        fig_corr.update_layout(
            title=f"{selected_display_cat} — Korelasyon Matrisi ({corr_basis})",
            template="plotly_dark",
            height=520,
        )
        st.plotly_chart(fig_corr, use_container_width=True)

        pairs_df = corr_res["pairs_df"]
        if not pairs_df.empty:
            col_p1, col_p2 = st.columns(2)
            with col_p1:
                st.write("**En Paralel Hareket Eden Çiftler**")
                st.dataframe(pairs_df.head(5).round(3), use_container_width=True, hide_index=True)
            with col_p2:
                st.write("**En Zayıf / Ters Hareket Eden Çiftler**")
                st.dataframe(pairs_df.tail(5).sort_values("Korelasyon").round(3), use_container_width=True, hide_index=True)

