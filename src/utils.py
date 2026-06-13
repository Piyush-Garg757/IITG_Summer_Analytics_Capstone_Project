"""
utils.py — data loading, imputation, denoising & feature engineering.

IIT Guwahati Summer Analytics 2025 — NDVI Land Cover Classification

Design notes:
    - Temporal interpolation fills gaps caused by cloud cover.
    - Savitzky-Golay filter smooths sensor noise while preserving edges.
    - Engineered features capture phenological signatures that a linear
      model (logistic regression) can exploit.
"""

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data(path: str) -> pd.DataFrame:
    """Read a CSV and return a cleaned dataframe."""
    df = pd.read_csv(path)
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    return df


def get_ndvi_cols(df: pd.DataFrame) -> list:
    """Return the 27 NDVI time-series column names in chronological order."""
    cols = sorted(c for c in df.columns if c.endswith("_N"))
    return cols


# ---------------------------------------------------------------------------
# Imputation
# ---------------------------------------------------------------------------

def impute_temporal(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    """
    Fill missing NDVI values using layered temporal interpolation.

    Strategy:
        1. Linear interpolation along the time axis (row-wise).
        2. Forward-fill + back-fill for edges that interpolation misses.
        3. Column-median fallback for any remaining NaN.
        4. Zero-fill as a final safety net.
    """
    ts = df[cols].copy()

    ts = ts.interpolate(axis=1, method="linear", limit_direction="both")
    ts = ts.ffill(axis=1).bfill(axis=1)

    med = ts.median()
    ts = ts.fillna(med)
    ts = ts.fillna(0.0)

    df[cols] = ts
    return df


# ---------------------------------------------------------------------------
# Denoising
# ---------------------------------------------------------------------------

def denoise_sg(df: pd.DataFrame, cols: list,
               win: int = 7, poly: int = 2) -> pd.DataFrame:
    """
    Apply Savitzky-Golay smoothing to each row's NDVI series.

    Parameters
    ----------
    win  : Window length (must be odd, <= number of columns).
    poly : Polynomial order.

    Savitzky-Golay is preferred over moving-average because it preserves
    seasonal peaks and troughs — a standard approach in remote-sensing
    NDVI literature.
    """
    n = len(cols)

    if win > n:
        win = n if n % 2 == 1 else n - 1
    if win % 2 == 0:
        win -= 1
    if win < 3:
        win = 3
    if poly >= win:
        poly = win - 1

    arr = df[cols].values.astype(float)
    sm = savgol_filter(arr, window_length=win, polyorder=poly, axis=1)
    df[cols] = sm
    return df


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def _safe_trapz(arr: np.ndarray) -> np.ndarray:
    """Trapezoidal integration compatible with numpy >= 2 and < 2."""
    try:
        return np.trapezoid(arr, axis=1)
    except AttributeError:
        return np.trapz(arr, axis=1)


def engineer_features(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    """
    Derive 43 features from the cleaned & smoothed NDVI series.

    Feature groups:
        a) Basic statistics — mean, std, min, max, range, median
        b) Seasonal aggregates — 4-season split with per-season stats
        c) Phenology — peak/trough indices, green-up & senescence rates
        d) Spectral — area under the NDVI curve (trapezoidal)
        e) Variability — coefficient of variation, kurtosis, skewness
        f) Rate of change — mean absolute first-difference
        g) Percentiles — p10, p25, p75, p90, IQR
        h) Ratios — max/mean, range/median
    """
    ts = df[cols].values.astype(float)
    n = ts.shape[1]

    # Basic statistics
    df["f_mean"] = np.nanmean(ts, axis=1)
    df["f_std"] = np.nanstd(ts, axis=1)
    df["f_min"] = np.nanmin(ts, axis=1)
    df["f_max"] = np.nanmax(ts, axis=1)
    df["f_range"] = df["f_max"] - df["f_min"]
    df["f_med"] = np.nanmedian(ts, axis=1)

    # Seasonal aggregates (winter / spring / summer / autumn)
    q = n // 4
    seasons = {
        "win": cols[:q],
        "spr": cols[q:2 * q],
        "sum": cols[2 * q:3 * q],
        "aut": cols[3 * q:],
    }
    for sn, sc in seasons.items():
        sv = df[sc].values.astype(float)
        df[f"f_{sn}_mean"] = np.nanmean(sv, axis=1)
        df[f"f_{sn}_max"] = np.nanmax(sv, axis=1)
        df[f"f_{sn}_std"] = np.nanstd(sv, axis=1)
        df[f"f_{sn}_var"] = np.nanvar(sv, axis=1)

    # Phenology indices and rates
    peak = np.argmax(ts, axis=1)
    trough = np.argmin(ts, axis=1)
    df["f_peak_idx"] = peak.astype(int)
    df["f_trough_idx"] = trough.astype(int)

    dist = np.abs(peak - trough).astype(float)
    dist[dist == 0] = 1.0
    df["f_greenup"] = (df["f_max"] - df["f_min"]) / dist

    post_peak_min = np.array([
        ts[i, p:].min() if p < n - 1 else ts[i, p]
        for i, p in enumerate(peak)
    ])
    post_dist = np.array([
        n - 1 - p if p < n - 1 else 1
        for p in peak
    ], dtype=float)
    df["f_senescence"] = (df["f_max"].values - post_peak_min) / post_dist

    # Area under curve
    df["f_auc"] = _safe_trapz(ts)

    # Coefficient of variation, skewness, kurtosis
    m = np.nanmean(ts, axis=1)
    m_safe = m.copy()
    m_safe[m_safe == 0] = 1e-9
    df["f_cv"] = np.nanstd(ts, axis=1) / np.abs(m_safe)

    mu = np.nanmean(ts, axis=1, keepdims=True)
    sig = np.nanstd(ts, axis=1, keepdims=True)
    sig[sig == 0] = 1e-9
    z = (ts - mu) / sig
    df["f_skew"] = np.nanmean(z ** 3, axis=1)
    df["f_kurt"] = np.nanmean(z ** 4, axis=1) - 3.0

    # Rate of change
    diffs = np.diff(ts, axis=1)
    df["f_mad"] = np.nanmean(np.abs(diffs), axis=1)
    df["f_max_diff"] = np.nanmax(np.abs(diffs), axis=1)

    spr_m = df["f_spr_mean"].values
    sum_m = df["f_sum_mean"].values
    aut_m = df["f_aut_mean"].values
    win_m = df["f_win_mean"].values
    df["f_spr_sum_delta"] = sum_m - spr_m
    df["f_sum_aut_delta"] = aut_m - sum_m
    df["f_win_spr_delta"] = spr_m - win_m

    # Percentile features
    df["f_p10"] = np.percentile(ts, 10, axis=1)
    df["f_p25"] = np.percentile(ts, 25, axis=1)
    df["f_p75"] = np.percentile(ts, 75, axis=1)
    df["f_p90"] = np.percentile(ts, 90, axis=1)
    df["f_iqr"] = df["f_p75"] - df["f_p25"]

    # Ratio features
    df["f_max_mean_ratio"] = df["f_max"] / (df["f_mean"].abs() + 1e-9)
    df["f_range_med_ratio"] = df["f_range"] / (df["f_med"].abs() + 1e-9)

    return df


# ---------------------------------------------------------------------------
# Full preprocessing pipeline
# ---------------------------------------------------------------------------

def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Run the complete cleaning -> denoising -> feature engineering pipeline."""
    cols = get_ndvi_cols(df)
    df = impute_temporal(df, cols)
    df = denoise_sg(df, cols)
    df = engineer_features(df, cols)
    return df
