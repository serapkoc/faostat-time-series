import os
import numpy as np
import pandas as pd
import streamlit as st

PKL_FILE_PATH = "dataset/data_quality_report.pkl"
DATASET_PATH = "dataset/fao_data_production_indices.csv"

def detect_clean_and_save(df: pd.DataFrame,
    csv_path: str = DATASET_PATH, pkl_path: str = PKL_FILE_PATH
) -> dict:
    """1. CSV'deki tüm kolonlarda boş (NaN) ve negatif (<0) değerleri tespit eder.

    2. Tespit sonuçlarını ve kolon bazlı istatistikleri .pkl dosyasına kaydeder.
    3. Negatifleri NaN yapıp zaman serisi interpolasyonu (ve ffill/bfill) ile
    doldurur.
    4. Orijinal CSV dosyasının üzerine yeni temizlenmiş veriyi yazar.
    """
    if df is None or df.empty:
        df = pd.read_csv(csv_path)

    df.columns = df.columns.str.strip()

    original_row_count = len(df)
    issues_list = []
    missing_by_col = {}
    negative_by_col = {}
    zero_by_col = {}

    # Yıl sütunu düzeltmesi
    if "year" in df.columns:
        df["year"] = (
            pd.to_numeric(df["year"], errors="coerce").fillna(0).astype(int)
        )
    if "year" in df.columns:
        df["year_numeric"] = pd.to_numeric(df["year"], errors="coerce")
        # Yılı 0 veya NaN olan satırları bul ve rapora ekle
        invalid_year_mask = (
            df["year_numeric"].isna() | (df["year_numeric"] <= 0)
        )
        if invalid_year_mask.any():
            invalid_year_df = df[invalid_year_mask].copy()
            invalid_year_df["issue_column"] = "year"
            invalid_year_df["issue_type"] = (
                "Geçersiz/Sıfır Yıl Değeri (Silindi)"
            )
            issues_list.append(invalid_year_df)

        # Hatalı yılları veri setinden tamamen filtrele (sil)
        df = df[~invalid_year_mask].copy()
        df["year"] = df["year_numeric"].astype(int)
        df.drop(columns=["year_numeric"], inplace=True)

    numeric_cols = df.select_dtypes(include=[np.number]).columns

    # --- ADIM 1: TESPİT ET VE BİLGİLERİ HAZIRLA ---
    missing_by_col = {}
    negative_by_col = {}
    issues_list = []

    for col in df.columns:
        # Boş Değer Sayısı
        null_count = int(df[col].isna().sum())
        missing_by_col[col] = null_count

        if null_count > 0:
            missing_df = df[df[col].isna()].copy()
            missing_df["issue_column"] = col
            missing_df["issue_type"] = "Boş Değer (NaN)"
            issues_list.append(missing_df)

        # Negatif Değer Sayısı
        if col in numeric_cols:
            neg_count = int((df[col] < 0).sum())
            negative_by_col[col] = neg_count

            if neg_count > 0:
                neg_df = df[df[col] < 0].copy()
                neg_df["issue_column"] = col
                neg_df["issue_type"] = "Negatif Değer (< 0)"
                issues_list.append(neg_df)

            # 🟢 Sıfır (0) Değerler (Yıl hariç diğer sayısal kolonlar veya tümü)
            zero_count = int((df[col] == 0).sum())
            zero_by_col[col] = zero_count
            if zero_count > 0 and col != "year":
                z_df = df[df[col] == 0].copy()
                z_df["issue_column"] = col
                z_df["issue_type"] = "Sıfır Değeri (0)"
                issues_list.append(z_df)

    quality_issues_df = (
        pd.concat(issues_list, ignore_index=True)
        if issues_list
        else pd.DataFrame()
    )

    report_summary = {
        "original_rows": original_row_count,
        "total_rows": len(df),
        "deleted_rows_count": original_row_count - len(df),
        "total_columns": len(df.columns),
        "missing_total": sum(missing_by_col.values()),
        "negative_total": sum(negative_by_col.values()),
        "zero_total": sum(zero_by_col.values()),
        "missing_by_col": missing_by_col,
        "negative_by_col": negative_by_col,
        "zero_by_col": zero_by_col,  # Kolon bazlı sıfır sayıları rapora eklendi
        "issues_df": quality_issues_df,
    }

    # .pkl Dosyasına Raporu Kaydet
    os.makedirs(os.path.dirname(pkl_path), exist_ok=True)
    pd.to_pickle(report_summary, pkl_path)

    # --- ADIM 2: İNTERPOLASYON İLE DOLDURMA ---
    # Negatif değerleri önce NaN yap
    for col in numeric_cols:
        df.loc[df[col] < 0, col] = np.nan

    # Ülke ve Kategori bazında gruplayarak interpolasyon uygula
    group_cols = [
        c for c in ["country_or_area", "category"] if c in df.columns
    ]

    if group_cols:
        # transform kullanımı country_or_area ve category kolonlarının silinmesini engeller
        for col in numeric_cols:
            df[col] = df.groupby(group_cols)[col].transform(
                lambda g: g.interpolate(
                    method="linear", limit_direction="both"
                )
                .ffill()
                .bfill()
            )
    else:
        for col in numeric_cols:
            df[col] = (
                df[col]
                .interpolate(method="linear", limit_direction="both")
                .ffill()
                .bfill()
            )

    # --- ADIM 3: MEVCUT CSV DOSYASININ ÜZERİNE YAZ ---
    df.to_csv(csv_path, index=False)

    return report_summary


def render_quality_tab(df: pd.DataFrame, csv_path: str = DATASET_PATH, pkl_path: str = PKL_FILE_PATH):
    """'Boş & Negatif Değerler' sekmesi tıklandığında çalışan ana fonksiyon.

    1. .pkl dosyası varsa CSV'ye DOKUNMADAN doğrudan .pkl'den okur. 2. .pkl yoksa
    tarar, interpolasyonla CSV'yi günceller ve .pkl'yi oluşturur.
    """
    st.subheader("🔍 Veri Kalitesi: Boş ve Negatif Değer Analizi")

    # MANTIKSAL KONTROL: PKL DOSYASI VAR MI?
    if os.path.exists(pkl_path):
        st.info("ℹ️ Rapor doğrudan önbellekteki `.pkl` dosyasından okunuyor.")
        report = pd.read_pickle(pkl_path)
    else:
        st.warning(
            "⚠️ Bu aşamada Veri seti taranacak, interpolasyon uygulacak, Pickle dosyası oluşturulacak ve mevcut CSV güncellenecektir..."
        )
        with st.spinner("İşlem gerçekleştiriliyor..."):
            report = detect_clean_and_save(df,csv_path=csv_path, pkl_path=pkl_path)
            st.success(
                "✅ İşlem tamamlandı! Mevcut CSV veri seti interpolasyon ile güncellendi ve `.pkl` dosyası oluşturuldu."
            )
            st.cache_data.clear()  # Streamlit veri önbelleğini sıfırla

    if report is None:
        return

    # ÖZET METRİKLER
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Toplam Satır Sayısı", f"{report['total_rows']:,}")
    with col2:
        st.metric(
            "Toplam Boş (NaN) Değer", f"{report['missing_total']:,}"
        )
    with col3:
        st.metric(
            "Toplam Negatif (< 0) Değer", f"{report['negative_total']:,}"
        )
    with col4:
        st.metric(
            "Toplam Sıfır (0) Değer", f"{report['zero_total']:,}"
        )
    with col5:
        st.metric(
            "Toplam Silinen Yıl Kayıtları",
            f"{report.get('deleted_rows_count', 0):,}",
        )
    st.markdown("---")
    st.markdown("### 📊 Kolon Bazlı Eksik ve Negatif Değer Dağılımı")

    # KOLON BAZLI ÖZET TABLOSU
    col_summary = []
    for col in report["missing_by_col"].keys():
        m_count = report["missing_by_col"].get(col, 0)
        n_count = report["negative_by_col"].get(col, 0)
        z_count = report["zero_by_col"].get(col, 0)  # Sıfır sayıları
        col_summary.append(
            {
                "Kolon Adı": col,
                "Boş (NaN) Sayısı": m_count,
                "Negatif (< 0) Sayısı": n_count,
                "Sıfır (0) Sayısı": z_count,
                "Toplam Sorunlu Kayıt": m_count + n_count + z_count,
            }
        )

    summary_df = pd.DataFrame(col_summary)
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    # DETAYLI KAYIT TABLOSU
    if not report["issues_df"].empty:
        with st.expander("📄 Tespit Edilen Tüm Hatalı Kayıt Detayları"):
            st.dataframe(report["issues_df"], use_container_width=True)

import pandas as pd


def prepare_time_series_pivot(df: pd.DataFrame, target_country: str, target_category: str) -> pd.DataFrame:
    """Seçilen ülke ve kategoriye ait veriyi zaman serisi (Pivot) formatına dönüştürür.
    
    Yıl sütununu indeks yapar.
    """
    # 1. Sadece ilgili ülke ve kategoriyi filtrele
    subset = df[
        (df["country_or_area"] == target_country) & 
        (df["category"] == target_category)
    ].copy()

    if subset.empty:
        return pd.DataFrame()

    # 2. Pivot Table oluştur: Satırlar Yıl, Sütunlar Değer olsun
    # İleride birden fazla kategoriyi yan yana görmek istersen pivot hayat kurtarır
    pivot_df = subset.pivot_table(
        index="year", 
        columns="category", 
        values="value", 
        aggfunc="mean"
    )

    # 3. Yıl indeksini sayısal/zaman formatına sabitle ve sırala
    pivot_df.index = pd.to_numeric(pivot_df.index, errors="coerce")
    pivot_df = pivot_df.sort_index()

    return pivot_df

import numpy as np
import pandas as pd


def prepare_eda_dataframe(df_raw: pd.DataFrame) -> pd.DataFrame:
    """EDA grafikleri için yıl ve değer sütunlarını sayısal ve temiz hâle getirir."""
    if df_raw is None or df_raw.empty:
        return pd.DataFrame(columns=["country_or_area", "category", "year", "value"])

    df = df_raw.copy()
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["country_or_area", "category", "year", "value"])
    df["year"] = df["year"].astype(int)
    return df


def build_group_normalized_index(
    df_range: pd.DataFrame,
    pool: list[str],
) -> pd.Series:
    """Seçilen ülke/grup listesini başlangıç yılı = 100 normalize ederek ortalama endeks üretir."""
    if not pool or df_range.empty:
        return pd.Series(dtype=float)

    sub = df_range[df_range["country_or_area"].isin(pool)]
    if sub.empty:
        return pd.Series(dtype=float)

    piv = sub.pivot_table(
        index="year",
        columns="country_or_area",
        values="value",
        aggfunc="mean",
    ).sort_index()

    base = piv.bfill().iloc[0]
    valid_cols = base[base > 0].index
    if len(valid_cols) == 0:
        return pd.Series(dtype=float)

    norm = piv[valid_cols].div(base[valid_cols]).multiply(100.0)
    return norm.mean(axis=1).dropna()


def compute_growth_summary(dev_idx: pd.Series, devg_idx: pd.Series) -> pd.DataFrame:
    """Gelişmiş ve gelişmekte olan gruplar için YoY, CAGR ve toplam değişim özeti çıkarır."""
    def _metrics(label: str, s: pd.Series) -> dict:
        if s.empty or len(s) < 2:
            return {
                "Grup": label,
                "Yıllık Ortalama Büyüme (% YoY)": np.nan,
                "CAGR (% / yıl)": np.nan,
                "Toplam Değişim (%)": np.nan,
            }
        years = int(s.index[-1] - s.index[0])
        cagr = (
            ((s.iloc[-1] / s.iloc[0]) ** (1.0 / years) - 1.0) * 100.0
            if years > 0 and s.iloc[0] > 0
            else np.nan
        )
        return {
            "Grup": label,
            "Yıllık Ortalama Büyüme (% YoY)": float(s.pct_change().mean() * 100.0),
            "CAGR (% / yıl)": float(cagr) if pd.notna(cagr) else np.nan,
            "Toplam Değişim (%)": float((s.iloc[-1] / s.iloc[0] - 1.0) * 100.0),
        }

    return pd.DataFrame([
        _metrics("Gelişmiş", dev_idx),
        _metrics("Gelişmekte Olan", devg_idx),
    ])