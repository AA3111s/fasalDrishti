"""
FasalDrishti WS4 — Feature Engineering for Soybean Yield Prediction
====================================================================

Extracts seasonal, spectral, SAR, and weather features from multi-temporal
parcel-level time-series and assembles them into a model-ready feature matrix.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy import integrate
from sklearn.feature_selection import (
    SelectKBest,
    f_regression,
    mutual_info_regression,
)
from sklearn.preprocessing import MinMaxScaler, StandardScaler

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Feature extraction helpers
# ---------------------------------------------------------------------------


def _growing_degree_days(
    temp_ts: np.ndarray,
    t_base: float = 10.0,
    t_upper: float = 30.0,
) -> float:
    """Cumulative growing degree-days (GDD) for soybean.

    Parameters
    ----------
    temp_ts : np.ndarray
        Daily mean temperature time-series (°C).
    t_base : float
        Base temperature below which growth ceases.
    t_upper : float
        Upper-cutoff temperature.

    Returns
    -------
    float
        Total GDD over the season.
    """
    clamped = np.clip(temp_ts, t_base, t_upper)
    gdd = np.maximum(clamped - t_base, 0.0)
    return float(np.sum(gdd))


def _greenup_senescence_rates(
    vi_ts: np.ndarray,
    peak_idx: int,
) -> Tuple[float, float]:
    """Linear slope before (green-up) and after (senescence) the peak.

    Parameters
    ----------
    vi_ts : np.ndarray
        Vegetation-index time-series.
    peak_idx : int
        Index of the peak value.

    Returns
    -------
    Tuple[float, float]
        (greenup_rate, senescence_rate) — both expressed as absolute slopes.
    """
    if peak_idx <= 0:
        greenup = 0.0
    else:
        greenup = float(
            (vi_ts[peak_idx] - vi_ts[0]) / peak_idx
        )

    tail = len(vi_ts) - peak_idx - 1
    if tail <= 0:
        senescence = 0.0
    else:
        senescence = float(
            (vi_ts[peak_idx] - vi_ts[-1]) / tail
        )
    return greenup, abs(senescence)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def extract_seasonal_features(
    ndvi_ts: np.ndarray,
    evi_ts: np.ndarray,
    sar_ts: Dict[str, np.ndarray],
    weather_ts: Dict[str, np.ndarray],
) -> Dict[str, float]:
    """Derive per-parcel seasonal features from multi-temporal inputs.

    Parameters
    ----------
    ndvi_ts : np.ndarray, shape (T,)
        NDVI time-series (one value per composite period).
    evi_ts : np.ndarray, shape (T,)
        EVI time-series.
    sar_ts : dict
        Must contain keys ``'vh'`` and ``'vv'``, each np.ndarray of shape (T,).
    weather_ts : dict
        Must contain ``'rainfall'`` (mm), ``'temperature'`` (°C),
        ``'cloud_cover'`` (fraction 0-1), each np.ndarray of shape (T,).

    Returns
    -------
    Dict[str, float]
        Feature dictionary ready for tabular modelling.
    """
    ndvi_ts = np.asarray(ndvi_ts, dtype=np.float64)
    evi_ts = np.asarray(evi_ts, dtype=np.float64)
    vh = np.asarray(sar_ts["vh"], dtype=np.float64)
    vv = np.asarray(sar_ts["vv"], dtype=np.float64)
    rain = np.asarray(weather_ts["rainfall"], dtype=np.float64)
    temp = np.asarray(weather_ts["temperature"], dtype=np.float64)
    cloud = np.asarray(weather_ts["cloud_cover"], dtype=np.float64)

    # --- spectral (Sentinel-2) features ---
    peak_ndvi = float(np.nanmax(ndvi_ts))
    mean_ndvi = float(np.nanmean(ndvi_ts))
    integrated_ndvi = float(integrate.trapezoid(ndvi_ts))

    peak_idx_ndvi = int(np.nanargmax(ndvi_ts))
    days_to_peak = peak_idx_ndvi  # in composite steps
    greenup_rate, senescence_rate = _greenup_senescence_rates(ndvi_ts, peak_idx_ndvi)

    peak_evi = float(np.nanmax(evi_ts))
    mean_evi = float(np.nanmean(evi_ts))

    # --- SAR (Sentinel-1) features ---
    peak_vh = float(np.nanmax(vh))
    mean_vh = float(np.nanmean(vh))
    mean_vv = float(np.nanmean(vv))

    # Avoid division by zero for VH/VV ratio
    with np.errstate(divide="ignore", invalid="ignore"):
        vhvv = np.where(np.abs(vv) > 1e-9, vh / vv, 0.0)
    mean_vhvv_ratio = float(np.nanmean(vhvv))

    # --- weather features ---
    cumulative_rainfall = float(np.nansum(rain))
    mean_temperature = float(np.nanmean(temp))
    total_gdd = _growing_degree_days(temp)
    cloud_cover_fraction = float(np.nanmean(cloud))

    features: Dict[str, float] = {
        # Sentinel-2
        "peak_ndvi": peak_ndvi,
        "mean_ndvi": mean_ndvi,
        "integrated_ndvi": integrated_ndvi,
        "peak_evi": peak_evi,
        "mean_evi": mean_evi,
        "days_to_peak": float(days_to_peak),
        "greenup_rate": greenup_rate,
        "senescence_rate": senescence_rate,
        # Sentinel-1
        "peak_vh": peak_vh,
        "mean_vh": mean_vh,
        "mean_vv": mean_vv,
        "mean_vhvv_ratio": mean_vhvv_ratio,
        # Weather / ERA5
        "cumulative_rainfall": cumulative_rainfall,
        "mean_temperature": mean_temperature,
        "total_gdd": total_gdd,
        "cloud_cover_fraction": cloud_cover_fraction,
    }

    logger.debug("Extracted %d seasonal features", len(features))
    return features


def normalize_features(
    X: np.ndarray,
    method: Literal["standard", "minmax"] = "standard",
    scaler: Optional[Union[StandardScaler, MinMaxScaler]] = None,
) -> Tuple[np.ndarray, Union[StandardScaler, MinMaxScaler]]:
    """Normalize feature matrix.

    Parameters
    ----------
    X : np.ndarray, shape (n_samples, n_features)
        Raw feature matrix.
    method : {'standard', 'minmax'}
        Scaling strategy.
    scaler : optional
        Pre-fitted scaler (for inference). If ``None`` a new scaler is fitted.

    Returns
    -------
    Tuple[np.ndarray, scaler]
        Scaled feature matrix and the fitted scaler (for later re-use).
    """
    if scaler is not None:
        logger.info("Using pre-fitted %s scaler", type(scaler).__name__)
        return scaler.transform(X), scaler

    if method == "standard":
        scaler = StandardScaler()
    elif method == "minmax":
        scaler = MinMaxScaler()
    else:
        raise ValueError(f"Unknown normalization method: {method}")

    X_scaled = scaler.fit_transform(X)
    logger.info("Fitted %s scaler on %d samples", method, X.shape[0])
    return X_scaled, scaler


def select_features(
    X: np.ndarray,
    y: np.ndarray,
    method: Literal["mutual_info", "f_regression"] = "mutual_info",
    k: int = 15,
    feature_names: Optional[List[str]] = None,
) -> Tuple[np.ndarray, List[str], np.ndarray]:
    """Univariate feature selection.

    Parameters
    ----------
    X : np.ndarray, shape (n, d)
    y : np.ndarray, shape (n,)
    method : {'mutual_info', 'f_regression'}
    k : int
        Number of features to keep.
    feature_names : list of str, optional
        Original feature names (used for logging).

    Returns
    -------
    Tuple[np.ndarray, List[str], np.ndarray]
        (X_selected, selected_feature_names, scores)
    """
    k = min(k, X.shape[1])

    score_fn = {
        "mutual_info": mutual_info_regression,
        "f_regression": f_regression,
    }
    if method not in score_fn:
        raise ValueError(f"Unknown selection method: {method}")

    selector = SelectKBest(score_func=score_fn[method], k=k)
    X_sel = selector.fit_transform(X, y)

    mask = selector.get_support()
    scores = selector.scores_

    if feature_names is not None:
        selected_names = [n for n, m in zip(feature_names, mask) if m]
    else:
        selected_names = [f"f{i}" for i in np.where(mask)[0]]

    logger.info(
        "Selected %d / %d features (%s): %s",
        k,
        X.shape[1],
        method,
        selected_names,
    )
    return X_sel, selected_names, scores


def create_feature_matrix(
    parcels_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Assemble the full feature matrix from a parcels DataFrame.

    ``parcels_df`` is expected to have one row per parcel with at least the
    following columns (each containing an array / list / Series):

    - ``ndvi_ts``, ``evi_ts``
    - ``vh_ts``, ``vv_ts``
    - ``rainfall_ts``, ``temperature_ts``, ``cloud_cover_ts``
    - ``yield_tha`` — observed yield (target, tonnes/ha)

    Parameters
    ----------
    parcels_df : pd.DataFrame
        Parcel-level DataFrame.

    Returns
    -------
    Tuple[pd.DataFrame, np.ndarray]
        (feature_matrix, yield_array)  where ``feature_matrix`` has one row
        per parcel and columns named after the extracted features.
    """
    records: List[Dict[str, float]] = []
    yields: List[float] = []

    for idx, row in parcels_df.iterrows():
        try:
            feats = extract_seasonal_features(
                ndvi_ts=np.array(row["ndvi_ts"]),
                evi_ts=np.array(row["evi_ts"]),
                sar_ts={
                    "vh": np.array(row["vh_ts"]),
                    "vv": np.array(row["vv_ts"]),
                },
                weather_ts={
                    "rainfall": np.array(row["rainfall_ts"]),
                    "temperature": np.array(row["temperature_ts"]),
                    "cloud_cover": np.array(row["cloud_cover_ts"]),
                },
            )
            records.append(feats)
            yields.append(float(row["yield_tha"]))
        except Exception:
            logger.warning("Skipping parcel %s due to extraction error", idx, exc_info=True)

    feature_df = pd.DataFrame(records)
    y = np.array(yields, dtype=np.float64)

    logger.info(
        "Built feature matrix: %d parcels × %d features",
        feature_df.shape[0],
        feature_df.shape[1],
    )
    return feature_df, y
