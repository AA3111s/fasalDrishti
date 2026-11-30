"""
FasalDrishti WS3 — Sowing-Date, Peak, and Harvest Detection
============================================================

Extracts key Kharif crop phenology dates (SOS, POS, EOS), growing season
length, and double-logistic curve fits from NDVI time-series.
"""

from __future__ import annotations

import logging
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.signal import savgol_filter

logger = logging.getLogger(__name__)

DateLike = Union[str, date, datetime, pd.Timestamp]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _prepare_series(
    ndvi_ts: Union[np.ndarray, Sequence[float], pd.Series],
    dates: Union[Sequence[DateLike], pd.DatetimeIndex, pd.Series],
) -> Tuple[np.ndarray, pd.DatetimeIndex, np.ndarray]:
    """Validate, sort, and interpolate an NDVI time-series and its dates."""
    y = np.asarray(ndvi_ts, dtype=np.float64)
    d = pd.to_datetime(dates)
    if len(y) != len(d):
        raise ValueError(
            f"ndvi_ts length ({len(y)}) must match dates length ({len(d)})."
        )
    if len(y) < 3:
        raise ValueError("At least 3 observations are required for phenology analysis.")

    order = np.argsort(d.to_numpy())
    d = d[order]
    y = y[order]

    if np.isnan(y).any():
        y = (
            pd.Series(y)
            .interpolate(method="linear", limit_direction="both")
            .to_numpy(dtype=np.float64)
        )
        y = np.nan_to_num(y, nan=0.0)

    t = (d - d[0]).days.to_numpy(dtype=np.float64)
    return y, d, t


def _double_logistic_fn(
    t: np.ndarray,
    v_base: float,
    v_amp: float,
    t_sos: float,
    k_sos: float,
    t_eos: float,
    k_eos: float,
) -> np.ndarray:
    """Six-parameter double-logistic phenology curve."""
    greenup = 1.0 / (1.0 + np.exp(-np.clip(k_sos * (t - t_sos), -50.0, 50.0)))
    senescence = 1.0 / (1.0 + np.exp(-np.clip(k_eos * (t - t_eos), -50.0, 50.0)))
    return v_base + v_amp * (greenup - senescence)


def _smooth_series(y: np.ndarray) -> np.ndarray:
    """Apply Savitzky-Golay smoothing when series length permits."""
    n = len(y)
    if n >= 7:
        win = min(7, n if n % 2 == 1 else n - 1)
        return savgol_filter(y, window_length=win, polyorder=2)
    if n >= 5:
        return savgol_filter(y, window_length=5, polyorder=2)
    return y.copy()


def _trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    """Compatibility wrapper for NumPy trapezoid integration."""
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Curve fitting & phenology date detection
# ---------------------------------------------------------------------------


def double_logistic_fit(
    ndvi_ts: Union[np.ndarray, Sequence[float], pd.Series],
    dates: Union[Sequence[DateLike], pd.DatetimeIndex, pd.Series],
) -> Dict[str, Any]:
    """Fit a 6-parameter double-logistic curve to an NDVI time-series.

    Parameters
    ----------
    ndvi_ts : array-like
        Observed NDVI values.
    dates : array-like
        Corresponding observation dates.

    Returns
    -------
    dict[str, Any]
        Dictionary with keys:
        - ``fitted_ndvi`` (np.ndarray): Fitted NDVI values at observation dates.
        - ``params`` (dict[str, float]): Fitted parameters (``v_base``, ``v_amp``,
          ``t_sos``, ``k_sos``, ``t_eos``, ``k_eos``).
        - ``r2`` (float): Coefficient of determination.
        - ``rmse`` (float): Root mean squared error.
        - ``dates`` (pd.DatetimeIndex): Sorted observation dates.
    """
    y, d, t = _prepare_series(ndvi_ts, dates)
    t_max = float(t[-1]) if t[-1] > 0 else 1.0

    v_min = float(np.min(y))
    v_max = float(np.max(y))
    v_amp_init = max(v_max - v_min, 0.05)
    peak_idx = int(np.argmax(y))
    t_peak = float(t[peak_idx])

    p0 = [
        v_min,
        v_amp_init,
        max(t_peak * 0.4, 1.0),
        0.15,
        min(t_peak + (t_max - t_peak) * 0.5, t_max - 1.0),
        0.15,
    ]
    bounds = (
        [-0.2, 0.01, 0.0, 0.01, 0.0, 0.01],
        [0.8, 1.2, t_max, 2.0, t_max * 1.2, 2.0],
    )

    try:
        popt, _ = curve_fit(
            _double_logistic_fn,
            t,
            y,
            p0=p0,
            bounds=bounds,
            maxfev=5000,
        )
        fitted = _double_logistic_fn(t, *popt)
        params = {
            "v_base": float(popt[0]),
            "v_amp": float(popt[1]),
            "t_sos": float(popt[2]),
            "k_sos": float(popt[3]),
            "t_eos": float(popt[4]),
            "k_eos": float(popt[5]),
        }
    except Exception as exc:
        logger.warning("Double-logistic fit failed (%s); falling back to smoothed series.", exc)
        fitted = _smooth_series(y)
        params = {
            "v_base": v_min,
            "v_amp": v_amp_init,
            "t_sos": p0[2],
            "k_sos": p0[3],
            "t_eos": p0[4],
            "k_eos": p0[5],
        }

    ss_res = float(np.sum((y - fitted) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    rmse = float(np.sqrt(np.mean((y - fitted) ** 2)))

    return {
        "fitted_ndvi": fitted,
        "params": params,
        "r2": float(r2),
        "rmse": rmse,
        "dates": d,
    }


def detect_peak_date(
    ndvi_ts: Union[np.ndarray, Sequence[float], pd.Series],
    dates: Union[Sequence[DateLike], pd.DatetimeIndex, pd.Series],
) -> pd.Timestamp:
    """Detect the peak-of-season (POS) date corresponding to maximum NDVI.

    Parameters
    ----------
    ndvi_ts : array-like
        Observed NDVI values.
    dates : array-like
        Corresponding observation dates.

    Returns
    -------
    pd.Timestamp
        Estimated peak vegetative date.
    """
    fit_res = double_logistic_fit(ndvi_ts, dates)
    peak_idx = int(np.argmax(fit_res["fitted_ndvi"]))
    return pd.Timestamp(fit_res["dates"][peak_idx])


def detect_sowing_date(
    ndvi_ts: Union[np.ndarray, Sequence[float], pd.Series],
    dates: Union[Sequence[DateLike], pd.DatetimeIndex, pd.Series],
    threshold_ratio: float = 0.2,
) -> pd.Timestamp:
    """Detect the start-of-season / sowing date (SOS) using amplitude thresholding.

    Identifies the date on the ascending limb (prior to peak NDVI) where the
    fitted NDVI crosses ``min_pre + threshold_ratio * (peak - min_pre)``.

    Parameters
    ----------
    ndvi_ts : array-like
        Observed NDVI values.
    dates : array-like
        Corresponding observation dates.
    threshold_ratio : float, default=0.2
        Fraction of seasonal amplitude above pre-peak baseline.

    Returns
    -------
    pd.Timestamp
        Estimated sowing/emergence date.
    """
    fit_res = double_logistic_fit(ndvi_ts, dates)
    fitted = fit_res["fitted_ndvi"]
    d = fit_res["dates"]

    peak_idx = int(np.argmax(fitted))
    if peak_idx == 0:
        return pd.Timestamp(d[0])

    ascending = fitted[: peak_idx + 1]
    min_pre = float(np.min(ascending))
    peak_val = float(fitted[peak_idx])
    threshold = min_pre + threshold_ratio * max(peak_val - min_pre, 0.0)

    above = np.where(ascending >= threshold)[0]
    sos_idx = int(above[0]) if len(above) > 0 else 0
    return pd.Timestamp(d[sos_idx])


def detect_harvest_date(
    ndvi_ts: Union[np.ndarray, Sequence[float], pd.Series],
    dates: Union[Sequence[DateLike], pd.DatetimeIndex, pd.Series],
    threshold_ratio: float = 0.2,
) -> pd.Timestamp:
    """Detect the end-of-season / harvest date (EOS) using amplitude thresholding.

    Identifies the date on the descending limb (after peak NDVI) where the
    fitted NDVI drops below ``min_post + threshold_ratio * (peak - min_post)``.

    Parameters
    ----------
    ndvi_ts : array-like
        Observed NDVI values.
    dates : array-like
        Corresponding observation dates.
    threshold_ratio : float, default=0.2
        Fraction of seasonal amplitude above post-peak baseline.

    Returns
    -------
    pd.Timestamp
        Estimated harvest/senescence date.
    """
    fit_res = double_logistic_fit(ndvi_ts, dates)
    fitted = fit_res["fitted_ndvi"]
    d = fit_res["dates"]

    peak_idx = int(np.argmax(fitted))
    if peak_idx >= len(fitted) - 1:
        return pd.Timestamp(d[-1])

    descending = fitted[peak_idx:]
    min_post = float(np.min(descending))
    peak_val = float(fitted[peak_idx])
    threshold = min_post + threshold_ratio * max(peak_val - min_post, 0.0)

    below = np.where(descending <= threshold)[0]
    eos_idx = peak_idx + int(below[0]) if len(below) > 0 else len(fitted) - 1
    return pd.Timestamp(d[eos_idx])


def compute_growing_season_length(
    sowing: DateLike,
    harvest: DateLike,
) -> int:
    """Compute growing season length (LOS) in days between sowing and harvest.

    Parameters
    ----------
    sowing : date-like
        Sowing / start-of-season date.
    harvest : date-like
        Harvest / end-of-season date.

    Returns
    -------
    int
        Number of days between ``sowing`` and ``harvest``.
    """
    sowing_ts = pd.Timestamp(sowing)
    harvest_ts = pd.Timestamp(harvest)
    days = int((harvest_ts - sowing_ts).days)
    if days < 0:
        raise ValueError(
            f"Harvest date ({harvest_ts.date()}) precedes sowing date ({sowing_ts.date()})."
        )
    return days


def phenology_metrics(
    ndvi_ts: Union[np.ndarray, Sequence[float], pd.Series],
    dates: Union[Sequence[DateLike], pd.DatetimeIndex, pd.Series],
) -> Dict[str, Any]:
    """Extract a comprehensive suite of phenological metrics from NDVI time-series.

    Parameters
    ----------
    ndvi_ts : array-like
        Observed NDVI values.
    dates : array-like
        Corresponding observation dates.

    Returns
    -------
    dict[str, Any]
        Dictionary containing ``sowing_date``, ``peak_date``, ``harvest_date``,
        ``growing_season_length``, ``base_ndvi``, ``peak_ndvi``, ``amplitude``,
        ``greenup_rate``, ``senescence_rate``, ``integral_ndvi``,
        ``fitted_ndvi``, ``fit_r2``, and ``fit_rmse``.
    """
    y, d, t = _prepare_series(ndvi_ts, dates)
    fit_res = double_logistic_fit(y, d)
    fitted = fit_res["fitted_ndvi"]

    sowing_date = detect_sowing_date(y, d)
    peak_date = detect_peak_date(y, d)
    harvest_date = detect_harvest_date(y, d)
    los = compute_growing_season_length(sowing_date, harvest_date)

    sos_idx = int(np.argmin(np.abs((d - sowing_date).days.to_numpy())))
    peak_idx = int(np.argmax(fitted))
    eos_idx = int(np.argmin(np.abs((d - harvest_date).days.to_numpy())))

    base_ndvi = float(min(fitted[sos_idx], fitted[eos_idx]))
    peak_ndvi = float(fitted[peak_idx])
    amplitude = float(max(peak_ndvi - base_ndvi, 0.0))

    greenup_days = max(int((peak_date - sowing_date).days), 1)
    senescence_days = max(int((harvest_date - peak_date).days), 1)
    greenup_rate = float((peak_ndvi - float(fitted[sos_idx])) / greenup_days)
    senescence_rate = float((peak_ndvi - float(fitted[eos_idx])) / senescence_days)

    season_slice = slice(min(sos_idx, eos_idx), max(sos_idx, eos_idx) + 1)
    integral_ndvi = _trapezoid(
        np.maximum(fitted[season_slice] - base_ndvi, 0.0),
        t[season_slice],
    )

    return {
        "sowing_date": sowing_date,
        "peak_date": peak_date,
        "harvest_date": harvest_date,
        "growing_season_length": los,
        "base_ndvi": base_ndvi,
        "peak_ndvi": peak_ndvi,
        "amplitude": amplitude,
        "greenup_rate": greenup_rate,
        "senescence_rate": senescence_rate,
        "integral_ndvi": integral_ndvi,
        "fitted_ndvi": fitted,
        "fit_r2": fit_res["r2"],
        "fit_rmse": fit_res["rmse"],
    }


def plot_phenology(
    ndvi_ts: Union[np.ndarray, Sequence[float], pd.Series],
    dates: Union[Sequence[DateLike], pd.DatetimeIndex, pd.Series],
    metrics: Dict[str, Any],
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Plot observed NDVI, fitted double-logistic curve, and phenology dates.

    Parameters
    ----------
    ndvi_ts : array-like
        Observed NDVI values.
    dates : array-like
        Corresponding observation dates.
    metrics : dict[str, Any]
        Output dictionary from :func:`phenology_metrics`.
    save_path : str, Path, or None, optional
        If provided, saves the figure to this path.

    Returns
    -------
    matplotlib.figure.Figure
        The generated matplotlib Figure.
    """
    y, d, _ = _prepare_series(ndvi_ts, dates)

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.scatter(d, y, color="#2b5c8f", s=28, alpha=0.75, label="Observed NDVI", zorder=3)

    if "fitted_ndvi" in metrics and len(metrics["fitted_ndvi"]) == len(d):
        ax.plot(
            d,
            metrics["fitted_ndvi"],
            color="#1b7837",
            linewidth=2.2,
            label="Double-Logistic Fit",
            zorder=4,
        )

    markers = [
        ("sowing_date", "#d95f02", "Sowing (SOS)"),
        ("peak_date", "#7570b3", "Peak (POS)"),
        ("harvest_date", "#e7298a", "Harvest (EOS)"),
    ]
    for key, color, label in markers:
        if key in metrics and metrics[key] is not None:
            dt = pd.Timestamp(metrics[key])
            ax.axvline(dt, color=color, linestyle="--", linewidth=1.6, label=f"{label}: {dt.strftime('%Y-%m-%d')}")

    los = metrics.get("growing_season_length", "N/A")
    peak_ndvi = metrics.get("peak_ndvi")
    info_lines = [f"LOS: {los} days"]
    if peak_ndvi is not None:
        info_lines.append(f"Peak NDVI: {peak_ndvi:.3f}")
    if "amplitude" in metrics:
        info_lines.append(f"Amplitude: {metrics['amplitude']:.3f}")

    ax.text(
        0.02,
        0.95,
        "\n".join(info_lines),
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "alpha": 0.85, "edgecolor": "#cccccc"},
    )

    ax.set_title("Crop Phenology Profile (NDVI)")
    ax.set_xlabel("Date")
    ax.set_ylabel("NDVI")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    fig.autofmt_xdate()
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    return fig
