import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.holtwinters import ExponentialSmoothing

# pmdarima kütüphanesini ARIMA için içe aktarıyoruz
try:
  from pmdarima import auto_arima
except ImportError:
  auto_arima = None


def run_stationarity_tests_from_df(df_filtered: pd.DataFrame) -> dict:
  """Arayüzden gelen filtrelenmiş DataFrame'i alır, 'value' sütununu çekerek

  otomatik olarak ADF ve KPSS testlerini çalıştırır.
  """
  # Seriyi doğrudan içeride hazırlıyoruz
  series = df_filtered.set_index("year")["value"] if "year" in df_filtered.columns else df_filtered["value"]
  clean_series = series.dropna()

  if len(clean_series) < 5:
    return {"error": "Test için veri noktası yetersiz (en az 5 yıl gerekli)."}

  results = {}

  # 1. ADF Testi
  try:
    adf_res = adfuller(clean_series, autolag="AIC")
    results["adf"] = {
        "stat": adf_res[0],
        "p_value": adf_res[1],
        "is_stationary": adf_res[1] < 0.05,
    }
  except Exception as e:
    results["adf"] = {"error": str(e)}

  # 2. KPSS Testi
  try:
    kpss_res = kpss(clean_series, regression="c", nlags="auto")
    results["kpss"] = {
        "stat": kpss_res[0],
        "p_value": kpss_res[1],
        "is_stationary": kpss_res[1] > 0.05,
    }
  except Exception as e:
    results["kpss"] = {"error": str(e)}

  return results

def run_differencing_and_tests(df_filtered: pd.DataFrame, diff_type: str = "Normal Fark") -> dict:
    """Seçilen serinin birinci farkını (normal veya logaritmik) alır

    ve farkı alınmış seri üzerinde durağanlık testlerini tekrar çalıştırır.
    """
    series = df_filtered.set_index("year")["value"] if "year" in df_filtered.columns else df_filtered["value"]
    clean_series = series.dropna()

    if len(clean_series) < 6:
        return {"error": "Fark alma ve test için veri noktası yetersiz."}

    # Fark türüne göre dönüştürme
    if diff_type == "Logaritmik Fark":
        # 0 veya negatif değerleri engellemek için güvenli log
        valid_series = clean_series[clean_series > 0]
        if len(valid_series) < len(clean_series):
            # Sıfır veya negatifler varsa küçük bir sabit ekleyebiliriz veya filtreleyebiliriz
            pass
        transformed = np.log(valid_series).diff().dropna()
    else:
        transformed = clean_series.diff().dropna()

    if len(transformed) < 5:
        return {"error": "Fark alındıktan sonra veri sayısı çok azaldı."}

    # Testleri yeniden çalıştır
    results = run_stationarity_tests_from_df(pd.DataFrame({"year": transformed.index, "value": transformed.values}))
    results["transformed_series"] = transformed

    return results

def run_time_series_decomposition(df_filtered: pd.DataFrame) -> dict:
  """Seçilen filtrelenmiş veri üzerinden trend ve kalıntı (residual)

  ayrıştırması yapar.
  """
  series = (
      df_filtered.set_index("year")["value"]
      if "year" in df_filtered.columns
      else df_filtered["value"]
  )
  clean_series = series.dropna()

  if len(clean_series) < 6:
    return {"error": "Trend ayrıştırma için en az 6 yıllık veri gereklidir."}

  try:
    # Yıllık veri olduğu için period değerini güvenli aralıkta belirliyoruz
    period_val = min(5, max(2, len(clean_series) // 3))
    decomposition = seasonal_decompose(
        clean_series, model="additive", period=period_val
    )

    return {
        "trend": decomposition.trend,
        "resid": decomposition.resid,
        "observed": clean_series,
    }
  except Exception as e:
    return {"error": f"Ayrıştırma başarısız oldu: {e}"}

def detect_structural_breaks(df_filtered: pd.DataFrame) -> dict:
  """Zaman serisinde rolling (hareketli) ortalama ve standart sapma

  kullanarak ani yön değişikliklerini ve kırılma sinyallerini tespit eder.
  """
  series = (
      df_filtered.set_index("year")["value"]
      if "year" in df_filtered.columns
      else df_filtered["value"]
  )
  clean_series = series.dropna()

  if len(clean_series) < 8:
    return {"error": "Yapısal kırılma analizi için en az 8 yıllık veri gerekir."}

  # Hareketli ortalama ve sapma ile kırılma eşiklerini hesaplayalım
  rolling_mean = clean_series.rolling(window=3, center=True).mean()
  rolling_std = clean_series.rolling(window=3, center=True).std()

  # Trend değişim hızını (birinci türev / fark) bulalım
  diff_series = clean_series.diff().abs()
  threshold = diff_series.mean() + (1.5 * diff_series.std())

  # Eşiği aşan yıllar olası kırılma/şok noktalarıdır
  potential_breaks = diff_series[diff_series > threshold]

  return {
      "series": clean_series,
      "rolling_mean": rolling_mean,
      "breaks": potential_breaks,
  }

def prepare_series(df, start_year, end_year):
    """Seçilen yıllar arasındaki yıllık seriyi hazırlar."""

    data = df[["year", "value"]].copy()
    data["year"] = pd.to_numeric(data["year"], errors="coerce")
    data["value"] = pd.to_numeric(data["value"], errors="coerce")

    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.dropna(subset=["year", "value"])
    data = data[data["year"].between(start_year, end_year)]

    if data.empty:
        raise ValueError("Seçilen aralıkta geçerli veri bulunamadı.")

    data["year"] = data["year"].astype(int)

    # Aynı yılda birden fazla kayıt varsa yıllık ortalama
    series = data.groupby("year")["value"].mean().sort_index()

    # Eksik yılları yalnızca aradaki yıllar için tamamla
    all_years = range(start_year, end_year + 1)
    series = series.reindex(all_years)
    series.index.name = "year"
    series = series.interpolate(method="linear", limit_area="inside")

    if series.isna().any():
        raise ValueError(
            "Eğitim aralığında eksik yıl veya değer var. "
            "Kaynak veriyi kontrol edin."
        )

    return series.astype(float)


def run_auto_arima_forecast(
    df_filtered,
    selected_years,
    forecast_horizon=2,
):
    """AutoARIMA: seçilen eğitim dönemi sonrasını tahmin eder."""

    if auto_arima is None:
        return {
            "error": "pmdarima yüklü değil. pip install pmdarima komutunu çalıştırın."
        }

    try:
        start_year, end_year = map(int, selected_years)
        horizon = int(forecast_horizon)

        if not 1 <= horizon <= 10:
            raise ValueError("Tahmin süresi 1–10 yıl arasında olmalıdır.")

        series = prepare_series(
            df_filtered, start_year, end_year
        )

        if len(series) < 6:
            raise ValueError("ARIMA için en az 6 yıllık eğitim verisi gerekli.")

        model = auto_arima(
            series.to_numpy(),
            seasonal=False,
            stepwise=True,
            suppress_warnings=True,
            error_action="ignore",
            max_p=3,
            max_q=3,
            max_d=2,
            information_criterion="aic",
        )

        predictions, conf_int = model.predict(
            n_periods=horizon,
            return_conf_int=True,
        )

        forecast_years = list(
            range(end_year + 1, end_year + horizon + 1)
        )

        observed = pd.Series(
            series.to_numpy(),
            index=series.index.astype(int),
            name="observed",
        )

        forecast = pd.Series(
            np.asarray(predictions, dtype=float),
            index=forecast_years,
            name="forecast",
        )

        intervals = pd.DataFrame(
            np.asarray(conf_int, dtype=float),
            index=forecast_years,
            columns=["lower", "upper"],
        )

        return {
            "model_name": "AutoARIMA",
            "observed": observed,
            "forecast": forecast,
            "conf_int": intervals,
            "order": model.order,
        }

    except Exception as e:
        return {"error": f"ARIMA hatası: {e}"}


def run_holt_forecast(
    df_raw,
    df_filtered,
    country,
    category,
    selected_years,
    forecast_horizon=2,
):
    """Holt doğrusal trend: seçilen eğitim dönemi sonrasını tahmin eder."""

    try:
        start_year, end_year = map(int, selected_years)
        horizon = int(forecast_horizon)

        if not 1 <= horizon <= 10:
            raise ValueError("Tahmin süresi 1–10 yıl arasında olmalıdır.")

        data = df_filtered.copy()

        if "country_or_area" in data.columns:
            data = data[data["country_or_area"] == country]

        if "category" in data.columns:
            data = data[data["category"] == category]

        series = prepare_series(data, start_year, end_year)

        if len(series) < 5:
            raise ValueError("Holt için en az 5 yıllık eğitim verisi gerekli.")

        model = ExponentialSmoothing(
            series,
            trend="add",
            damped_trend=True,
            seasonal=None,
            initialization_method="estimated",
        ).fit(optimized=True)

        predictions = model.forecast(horizon)

        forecast_years = list(
            range(end_year + 1, end_year + horizon + 1)
        )

        observed = pd.Series(
            series.to_numpy(),
            index=series.index.astype(int),
            name="observed",
        )

        forecast = pd.Series(
            np.asarray(predictions, dtype=float),
            index=forecast_years,
            name="forecast",
        )

        return {
            "model_name": "Holt Linear Trend",
            "observed": observed,
            "forecast": forecast,
        }

    except Exception as e:
        return {"error": f"Holt hatası: {e}"}


def calculate_metrics(actual, predicted):
    """Gerçek ve tahmin değerleri üzerinden MAE, RMSE ve MAPE hesaplar."""

    actual = pd.to_numeric(actual, errors="coerce")
    predicted = pd.to_numeric(predicted, errors="coerce")

    actual.index = pd.Index(actual.index).astype(int)
    predicted.index = pd.Index(predicted.index).astype(int)

    comparison = pd.concat(
        [
            actual.rename("actual"),
            predicted.rename("predicted"),
        ],
        axis=1,
        join="inner",
    ).dropna()

    if comparison.empty:
        return {
            "Bilgi": "Karşılaştırılabilecek gerçek değer bulunamadı."
        }

    errors = (
        comparison["actual"] - comparison["predicted"]
    ).to_numpy()

    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))

    actual_values = comparison["actual"].to_numpy()
    nonzero = np.abs(actual_values) > 1e-12

    mape = (
        float(
            np.mean(
                np.abs(errors[nonzero] / actual_values[nonzero])
            ) * 100
        )
        if nonzero.any()
        else None
    )

    return {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE (%)": mape,
    }

try:
    from prophet import Prophet
except ImportError:
    Prophet = None


def run_prophet_forecast(df_filtered, selected_years, forecast_horizon=2):
    if Prophet is None:
        return {"error": "prophet yüklü değil. pip install prophet komutunu çalıştırın."}

    try:
        start_year, end_year = map(int, selected_years)
        horizon = int(forecast_horizon)
        series = prepare_series(df_filtered, start_year, end_year)

        prophet_df = pd.DataFrame({
            "ds": pd.to_datetime(series.index.astype(int).astype(str) + "-01-01"),
            "y": series.to_numpy(dtype=float),
        })

        model = Prophet(
            yearly_seasonality=False,
            weekly_seasonality=False,
            daily_seasonality=False,
            changepoint_prior_scale=0.05,
            interval_width=0.95,
        )
        model.fit(prophet_df)

        future = model.make_future_dataframe(periods=horizon, freq="YS")
        pred = model.predict(future).tail(horizon)

        forecast_years = list(range(end_year + 1, end_year + horizon + 1))
        observed = pd.Series(series.to_numpy(dtype=float), index=series.index.astype(int), name="observed")
        forecast = pd.Series(pred["yhat"].to_numpy(dtype=float), index=forecast_years, name="forecast")
        conf_int = pd.DataFrame(
            {"lower": pred["yhat_lower"].to_numpy(dtype=float), "upper": pred["yhat_upper"].to_numpy(dtype=float)},
            index=forecast_years,
        )

        return {
            "model_name": "Prophet",
            "observed": observed,
            "forecast": forecast,
            "conf_int": conf_int,
        }
    except Exception as exc:
        return {"error": f"Prophet hatası: {exc}"}

try:
    from xgboost import XGBRegressor
except ImportError:
    XGBRegressor = None

try:
    from lightgbm import LGBMRegressor
except ImportError:
    LGBMRegressor = None


def _build_ml_features(series: pd.Series) -> pd.DataFrame:
    """Yıllık seriden lag, hareketli istatistik ve büyüme oranı özellikleri üretir."""
    df_feat = pd.DataFrame({"y": series.astype(float)})
    df_feat["lag_1"] = df_feat["y"].shift(1)
    df_feat["lag_2"] = df_feat["y"].shift(2)
    df_feat["lag_3"] = df_feat["y"].shift(3)

    # Veri sızıntısı olmaması için yalnızca geçmiş (shift(1)) pencereler kullanılır
    shifted = df_feat["y"].shift(1)
    df_feat["roll_mean_3"] = shifted.rolling(3).mean()
    df_feat["roll_std_3"] = shifted.rolling(3).std().fillna(0.0)
    df_feat["growth_1"] = df_feat["y"].pct_change().shift(1).replace([np.inf, -np.inf], np.nan)
    return df_feat


def run_ml_tree_forecast(
    df_filtered,
    selected_years,
    forecast_horizon=2,
    model_choice="xgboost",
):
    """XGBoost veya LightGBM ile kaymalı pencere (recursive) tahmin üretir."""
    choice = (model_choice or "xgboost").lower()

    if choice == "lightgbm":
        if LGBMRegressor is None:
            return {"error": "lightgbm yüklü değil. pip install lightgbm komutunu çalıştırın."}
    else:
        if XGBRegressor is None:
            return {"error": "xgboost yüklü değil. pip install xgboost komutunu çalıştırın."}

    try:
        start_year, end_year = map(int, selected_years)
        horizon = int(forecast_horizon)
        if not 1 <= horizon <= 10:
            raise ValueError("Tahmin süresi 1–10 yıl arasında olmalıdır.")

        series = prepare_series(df_filtered, start_year, end_year)
        if len(series) < 8:
            raise ValueError("ML lag/rolling modeli için en az 8 yıllık eğitim verisi gerekli.")

        feat_df = _build_ml_features(series).dropna()
        feature_cols = ["lag_1", "lag_2", "lag_3", "roll_mean_3", "roll_std_3", "growth_1"]

        if len(feat_df) < 4:
            raise ValueError("Özellik çıkarımı sonrası yeterli eğitim satırı kalmadı.")

        X_train = feat_df[feature_cols]
        y_train = feat_df["y"]

        if choice == "lightgbm":
            model = LGBMRegressor(
                n_estimators=120,
                learning_rate=0.05,
                max_depth=3,
                num_leaves=7,
                min_child_samples=2,
                random_state=42,
                verbose=-1,
            )
            model_label = "LightGBM"
        else:
            model = XGBRegressor(
                n_estimators=120,
                learning_rate=0.05,
                max_depth=3,
                subsample=0.9,
                colsample_bytree=0.9,
                random_state=42,
                verbosity=0,
            )
            model_label = "XGBoost"

        model.fit(X_train, y_train)

        # Eğitim içi artık (residual) std ile basit kaymalı pencere belirsizlik bandı
        train_preds = model.predict(X_train)
        resid_std = float(np.std(y_train.to_numpy(dtype=float) - train_preds, ddof=1)) if len(y_train) > 1 else 0.0

        history_vals = list(series.to_numpy(dtype=float))
        forecast_years = list(range(end_year + 1, end_year + horizon + 1))
        fc_values = []
        lowers = []
        uppers = []

        for step in range(1, horizon + 1):
            lag_1 = history_vals[-1]
            lag_2 = history_vals[-2]
            lag_3 = history_vals[-3]
            roll_mean_3 = float(np.mean(history_vals[-3:]))
            roll_std_3 = float(np.std(history_vals[-3:], ddof=1)) if len(history_vals) >= 3 else 0.0
            growth_1 = ((history_vals[-1] - history_vals[-2]) / history_vals[-2]) if history_vals[-2] != 0 else 0.0

            x_next = pd.DataFrame(
                [[lag_1, lag_2, lag_3, roll_mean_3, roll_std_3, growth_1]],
                columns=feature_cols,
            )
            pred_val = float(model.predict(x_next)[0])
            margin = 1.96 * resid_std * np.sqrt(step)

            fc_values.append(pred_val)
            lowers.append(pred_val - margin)
            uppers.append(pred_val + margin)
            history_vals.append(pred_val)

        observed = pd.Series(series.to_numpy(dtype=float), index=series.index.astype(int), name="observed")
        forecast = pd.Series(fc_values, index=forecast_years, name="forecast")
        conf_int = pd.DataFrame({"lower": lowers, "upper": uppers}, index=forecast_years)

        return {
            "model_name": model_label,
            "observed": observed,
            "forecast": forecast,
            "conf_int": conf_int,
            "features_used": feature_cols,
        }
    except Exception as exc:
        return {"error": f"ML tahmin hatası: {exc}"}

def _ols_rss(x: np.ndarray, y: np.ndarray) -> float:
    """Basit doğrusal trend (y ~ a + b*t) için artık kareler toplamını (RSS) döndürür."""
    design = np.column_stack([np.ones(len(x)), x])
    beta, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ beta
    return float(np.sum(resid ** 2))


def chow_test(series: pd.Series, break_year: int) -> dict:
    """Belirtilen kırılma yılı için Chow yapısal kırılma testi (F-istatistiği ve p-değeri)."""
    s = series.dropna().sort_index()
    years = s.index.to_numpy(dtype=float)
    y = s.to_numpy(dtype=float)

    idx_split = int(np.searchsorted(years, float(break_year)))
    n1, n2 = idx_split, len(y) - idx_split
    k = 2

    if n1 <= k or n2 <= k:
        return {
            "break_year": int(break_year),
            "f_stat": np.nan,
            "p_value": np.nan,
            "significant_5pct": False,
            "note": "Kırılma yılı için yeterli gözlem yok.",
        }

    rss_pooled = _ols_rss(years, y)
    rss_split = _ols_rss(years[:idx_split], y[:idx_split]) + _ols_rss(years[idx_split:], y[idx_split:])
    denom = rss_split / (n1 + n2 - 2 * k)

    if denom <= 0:
        return {
            "break_year": int(break_year),
            "f_stat": np.nan,
            "p_value": np.nan,
            "significant_5pct": False,
            "note": "Varyans sıfır.",
        }

    f_stat = ((rss_pooled - rss_split) / k) / denom

    try:
        from scipy.stats import f as f_dist
        p_val = float(f_dist.sf(f_stat, k, n1 + n2 - 2 * k))
    except ImportError:
        p_val = np.nan

    return {
        "break_year": int(break_year),
        "f_stat": float(f_stat),
        "p_value": p_val,
        "significant_5pct": bool(pd.notna(p_val) and p_val < 0.05),
        "note": "Anlamlı kırılma (p < 0.05)" if (pd.notna(p_val) and p_val < 0.05) else "Anlamlı kırılma yok",
    }


def detect_multiple_breaks(
    series: pd.Series,
    max_breaks: int = 3,
    min_segment: int = 5,
) -> dict:
    """Bai-Perron yaklaşımıyla (DP + BIC) çoklu yapısal kırılma yıllarını bulur."""
    s = series.dropna().sort_index()
    n = len(s)
    years = s.index.to_numpy(dtype=int)
    y = s.to_numpy(dtype=float)

    if n < min_segment * 2:
        return {"best_k": 0, "breaks": [], "bic_table": pd.DataFrame(), "error": "Seri çok kısa."}

    rss_mat = np.full((n, n), np.inf)
    t_idx = np.arange(n, dtype=float)
    for i in range(n):
        for j in range(i + min_segment, n + 1):
            rss_mat[i, j - 1] = _ols_rss(t_idx[i:j], y[i:j])

    max_m = min(int(max_breaks), (n // min_segment) - 1)
    dp = np.full((max_m + 1, n), np.inf)
    parent = np.full((max_m + 1, n), -1, dtype=int)
    dp[0, :] = rss_mat[0, :]

    for m in range(1, max_m + 1):
        for j in range((m + 1) * min_segment - 1, n):
            best_val = np.inf
            best_split = -1
            for split in range(m * min_segment - 1, j - min_segment + 1):
                val = dp[m - 1, split] + rss_mat[split + 1, j]
                if val < best_val:
                    best_val = val
                    best_split = split
            dp[m, j] = best_val
            parent[m, j] = best_split

    bic_rows = []
    for m in range(0, max_m + 1):
        rss_m = dp[m, n - 1]
        if not np.isfinite(rss_m) or rss_m <= 0:
            continue
        k_params = (m + 1) * 2 + m
        bic = n * np.log(rss_m / n) + k_params * np.log(n)
        bic_rows.append({"Kırılma Sayısı": m, "RSS": float(rss_m), "BIC": float(bic)})

    bic_df = pd.DataFrame(bic_rows)
    if bic_df.empty:
        return {"best_k": 0, "breaks": [], "bic_table": bic_df, "error": "BIC hesaplanamadı."}

    best_m = int(bic_df.loc[bic_df["BIC"].idxmin(), "Kırılma Sayısı"])

    splits = []
    curr = n - 1
    for m in range(best_m, 0, -1):
        sp = int(parent[m, curr])
        if sp < 0:
            break
        splits.append(int(years[sp + 1]))
        curr = sp
    splits.sort()

    return {
        "best_k": best_m,
        "breaks": splits,
        "bic_table": bic_df,
    }

try:
    from sklearn.ensemble import IsolationForest
except ImportError:
    IsolationForest = None


HISTORICAL_EVENTS_TR = {
    1973: "Petrol krizi / enerji şoku",
    1974: "Küresel emtia ve gübre fiyat sıçraması",
    1979: "İkinci petrol krizi",
    1991: "Sovyet bloğu çözülmesi / ticaret yeniden yapılanması",
    1994: "Bölgesel kuraklık / kur şoku",
    2001: "Ekonomik daralma / kur krizi",
    2007: "Küresel gıda fiyatları tırmanış başlangıcı",
    2008: "Küresel gıda ve finans krizi",
}


def detect_anomalies(
    series: pd.Series,
    contamination: float = 0.08,
    residual_z_threshold: float = 2.0,
) -> dict:
    """Isolation Forest ve trend-artık (residual) sinyallerini birleştirip anomali yıllarını bulur."""
    s = series.dropna().sort_index().astype(float)
    if len(s) < 10:
        return {"error": "Anomali tespiti için en az 10 yıllık veri gerekli."}

    years = s.index.to_numpy(dtype=int)
    vals = s.to_numpy(dtype=float)

    # 1) Doğrusal trend ve artık (residual)
    t = np.arange(len(vals), dtype=float)
    slope, intercept = np.polyfit(t, vals, 1)
    trend = intercept + slope * t
    resid = vals - trend
    resid_std = float(np.std(resid, ddof=1)) if len(resid) > 1 else 0.0
    resid_z = resid / resid_std if resid_std > 0 else np.zeros_like(resid)

    # 2) Yıllık büyüme oranı (YoY)
    yoy = pd.Series(vals, index=years).pct_change().fillna(0.0).to_numpy(dtype=float)

    # 3) Isolation Forest
    if IsolationForest is None:
        return {"error": "scikit-learn yüklü değil. pip install scikit-learn komutunu çalıştırın."}

    X = np.column_stack([vals, resid, yoy])
    iso = IsolationForest(
        contamination=float(contamination),
        random_state=42,
    )
    iso_pred = iso.fit_predict(X)          # -1: anomali, 1: normal
    iso_score = -iso.decision_function(X) # yüksek değer = daha aykırı

    df_out = pd.DataFrame({
        "Yıl": years,
        "Değer": vals,
        "Trend": trend,
        "Artık (Residual)": resid,
        "Artık Z-Skor": resid_z,
        "YoY (%)": yoy * 100.0,
        "IF_Skor": iso_score,
        "IF_Anomali": iso_pred == -1,
        "Z_Anomali": np.abs(resid_z) >= float(residual_z_threshold),
    })

    df_out["Anomali"] = df_out["IF_Anomali"] | df_out["Z_Anomali"]
    df_out["Tip"] = np.where(
        ~df_out["Anomali"],
        "Normal",
        np.where(df_out["Artık (Residual)"] < 0, "Çöküş / Negatif Şok", "Rekor / Pozitif Şok"),
    )
    df_out["Tarihsel Not"] = df_out["Yıl"].map(HISTORICAL_EVENTS_TR).fillna("Yerel/özel olay (kaynak kontrolü)")

    return {
        "df": df_out,
        "anomalies": df_out[df_out["Anomali"]].copy(),
        "slope": float(slope),
    }

def compute_cross_country_correlation(
    df_raw: pd.DataFrame,
    category: str,
    countries: list[str],
    year_range: tuple[int, int],
    method: str = "pearson",
    use_returns: bool = True,
    min_periods: int = 10,
) -> dict:
    """Seçilen ülkeler/bölgeler için zaman serisi korelasyon matrisi üretir."""
    if df_raw is None or df_raw.empty or len(countries) < 2:
        return {"error": "Korelasyon matrisi için en az 2 ülke/bölge seçin."}

    start_y, end_y = int(year_range[0]), int(year_range[1])
    df = df_raw.copy()
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["country_or_area", "category", "year", "value"])
    df["year"] = df["year"].astype(int)

    sub = df[
        (df["category"] == category)
        & (df["country_or_area"].isin(countries))
        & (df["year"].between(start_y, end_y))
    ]
    if sub.empty:
        return {"error": "Seçilen filtreler için korelasyon verisi bulunamadı."}

    piv = sub.pivot_table(
        index="year",
        columns="country_or_area",
        values="value",
        aggfunc="mean",
    ).sort_index()

    data = piv.pct_change(fill_method=None) if use_returns else piv
    corr = data.corr(method=method, min_periods=min_periods)

    # En yüksek ve en düşük (köşegen dışı) çiftleri çıkar
    pairs = []
    cols = list(corr.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = corr.iloc[i, j]
            if pd.notna(val):
                pairs.append({
                    "Ülke 1": cols[i],
                    "Ülke 2": cols[j],
                    "Korelasyon": float(val),
                })

    pairs_df = pd.DataFrame(pairs).sort_values("Korelasyon", ascending=False) if pairs else pd.DataFrame()

    return {
        "corr_matrix": corr,
        "pairs_df": pairs_df,
        "overlap_years": int(piv.dropna(how="all").shape[0]),
    }