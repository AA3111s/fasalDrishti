"""Temporal gap filling and smoothing for cloudy satellite vegetation time series."""

from __future__ import annotations

import logging
from typing import Any, Tuple, Union

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.signal import savgol_filter
from scipy.sparse.linalg import spsolve

logger = logging.getLogger(__name__)

SeriesOrArray = Union[np.ndarray, pd.Series]


def _to_array(ts: SeriesOrArray) -> Tuple[np.ndarray, pd.Index | None, str | None]:
    """Extract a float64 1-D numpy array along with optional pandas Series metadata."""
    if isinstance(ts, pd.Series):
        return ts.to_numpy(dtype=float, copy=True), ts.index, (
            str(ts.name) if ts.name is not None else None
        )
    return np.asarray(ts, dtype=float).copy(), None, None


def _wrap_output(
    arr: np.ndarray,
    index: pd.Index | None,
    name: str | None,
) -> SeriesOrArray:
    """Restore a ``pandas.Series`` if the original input was a Series."""
    if index is not None:
        return pd.Series(arr, index=index, name=name)
    return arr


def _extract_time_axis(ts: SeriesOrArray, length: int) -> np.ndarray:
    """Return numeric time coordinates in days for harmonic regression."""
    if isinstance(ts, pd.Series) and isinstance(ts.index, pd.DatetimeIndex):
        deltas = (ts.index - ts.index[0]).total_seconds() / 86400.0
        return np.asarray(deltas, dtype=float)
    return np.arange(length, dtype=float)


def linear_interpolation(ts: SeriesOrArray) -> SeriesOrArray:
    """Fill missing (NaN/inf) values in a 1-D time series via linear interpolation.

    Leading and trailing NaNs are extrapolated using nearest-endpoint values
    (``np.interp`` behaviour). If all values are NaN, the input is returned
    unchanged.

    Args:
        ts: 1-D ``numpy.ndarray`` or ``pandas.Series``.

    Returns:
        Gap-filled time series matching the input type.
    """
    arr, index, name = _to_array(ts)
    if arr.size == 0:
        return _wrap_output(arr, index, name)

    valid = np.isfinite(arr)
    if not np.any(valid):
        logger.warning("linear_interpolation received an all-NaN series.")
        return _wrap_output(arr, index, name)
    if np.all(valid):
        return _wrap_output(arr, index, name)

    x_all = np.arange(arr.size, dtype=float)
    filled = np.interp(x_all, x_all[valid], arr[valid])
    return _wrap_output(filled, index, name)


def savitzky_golay_smooth(
    ts: SeriesOrArray,
    window: int = 5,
    polyorder: int = 2,
) -> SeriesOrArray:
    """Gap-fill and smooth a 1-D time series using a Savitzky–Golay filter.

    Missing values are first filled via :func:`linear_interpolation`. If
    ``window`` exceeds the series length or is even, it is automatically
    adjusted to the largest valid odd integer ``<= len(ts)``.

    Args:
        ts: 1-D ``numpy.ndarray`` or ``pandas.Series``.
        window: Odd filter window length (default ``5``).
        polyorder: Polynomial order fitted inside each window (default ``2``).

    Returns:
        Smoothed time series matching the input type.
    """
    arr, index, name = _to_array(ts)
    if arr.size == 0 or not np.any(np.isfinite(arr)):
        return _wrap_output(arr, index, name)

    filled = np.asarray(linear_interpolation(arr), dtype=float)
    n = filled.size

    win = min(window, n)
    if win % 2 == 0:
        win -= 1

    if win < 3 or win <= polyorder:
        logger.debug(
            "Series length (%d) too short for Savitzky-Golay (window=%d, polyorder=%d); "
            "returning linearly interpolated series.",
            n,
            window,
            polyorder,
        )
        return _wrap_output(filled, index, name)

    smoothed = savgol_filter(filled, window_length=win, polyorder=polyorder, mode="interp")
    return _wrap_output(smoothed, index, name)


def harmonic_regression(
    ts: SeriesOrArray,
    n_harmonics: int = 2,
    period: float = 365.25,
) -> SeriesOrArray:
    """Reconstruct a time series using ordinary least-squares harmonic regression.

    Fits the Fourier series:
    ``y(t) = c0 + sum_{k=1..n_harmonics} [a_k cos(2*pi*k*t/period) + b_k sin(2*pi*k*t/period)]``
    using only finite observations and evaluates across all time steps.

    Args:
        ts: 1-D ``numpy.ndarray`` or ``pandas.Series`` (if ``DatetimeIndex``,
            time is measured in days; otherwise index steps are used).
        n_harmonics: Number of harmonic pairs (default ``2``).
        period: Fundamental period in the same units as time ``t`` (default
            ``365.25`` days).

    Returns:
        Reconstructed time series matching the input type.
    """
    arr, index, name = _to_array(ts)
    if arr.size == 0:
        return _wrap_output(arr, index, name)

    valid = np.isfinite(arr)
    n_valid = int(valid.sum())
    n_params = 1 + 2 * n_harmonics
    if n_valid == 0:
        logger.warning("harmonic_regression received an all-NaN series.")
        return _wrap_output(arr, index, name)
    if n_valid < n_params:
        logger.debug(
            "Too few valid points (%d) for %d harmonic parameters; falling back to linear interpolation.",
            n_valid,
            n_params,
        )
        return linear_interpolation(ts)

    t = _extract_time_axis(ts, arr.size)
    columns = [np.ones_like(t)]
    for k in range(1, n_harmonics + 1):
        angle = 2.0 * np.pi * k * t / period
        columns.append(np.cos(angle))
        columns.append(np.sin(angle))
    design = np.column_stack(columns)

    coeffs, _, _, _ = np.linalg.lstsq(design[valid], arr[valid], rcond=None)
    reconstructed = design @ coeffs
    return _wrap_output(reconstructed, index, name)


def whittaker_smooth(
    ts: SeriesOrArray,
    lmbda: float = 100.0,
    d: int = 2,
) -> SeriesOrArray:
    """Gap-fill and smooth a 1-D time series with the Whittaker–Henderson smoother.

    Solves ``(W + lmbda * D^T D) z = W y`` where ``W`` has weight ``1`` for
    finite observations and ``0`` for missing (``NaN``) observations, naturally
    interpolating gaps while controlling roughness via ``lmbda``.

    Args:
        ts: 1-D ``numpy.ndarray`` or ``pandas.Series``.
        lmbda: Smoothing penalty parameter (larger values yield smoother curves).
        d: Difference order (default ``2``).

    Returns:
        Smoothed time series matching the input type.
    """
    arr, index, name = _to_array(ts)
    n = arr.size
    if n == 0 or not np.any(np.isfinite(arr)):
        return _wrap_output(arr, index, name)
    if n <= d:
        return linear_interpolation(ts)

    valid = np.isfinite(arr)
    weights = valid.astype(float)
    y_clean = np.where(valid, arr, 0.0)

    # Construct d-th order finite difference matrix D of shape (n - d, n)
    eye = sparse.eye(n, format="csc")
    diff_mat = eye
    for _ in range(d):
        diff_mat = diff_mat[1:] - diff_mat[:-1]

    w_diag = sparse.diags(weights, 0, shape=(n, n), format="csc")
    system_matrix = w_diag + lmbda * (diff_mat.T @ diff_mat)
    smoothed = spsolve(system_matrix, weights * y_clean)
    return _wrap_output(np.asarray(smoothed, dtype=float), index, name)


def compare_gap_filling(
    ts: SeriesOrArray,
    ground_truth: SeriesOrArray,
) -> pd.DataFrame:
    """Benchmark all gap-filling methods against a known ground-truth series.

    Evaluates :func:`linear_interpolation`, :func:`savitzky_golay_smooth`,
    :func:`harmonic_regression`, and :func:`whittaker_smooth` on ``ts`` and
    reports ``rmse``, ``mae``, ``bias``, and ``r2`` both overall and on the
    missing (``NaN``) gap positions.

    Args:
        ts: Observed 1-D series containing ``NaN`` gaps.
        ground_truth: Reference complete 1-D series of the same length.

    Returns:
        ``pandas.DataFrame`` indexed by method name with error metrics.
    """
    arr_obs, _, _ = _to_array(ts)
    arr_gt, _, _ = _to_array(ground_truth)

    if arr_obs.size != arr_gt.size:
        raise ValueError(
            f"Length mismatch: ts has {arr_obs.size} elements, ground_truth has {arr_gt.size}."
        )

    gap_mask = ~np.isfinite(arr_obs) & np.isfinite(arr_gt)
    valid_gt = np.isfinite(arr_gt)

    methods = {
        "linear_interpolation": linear_interpolation,
        "savitzky_golay": savitzky_golay_smooth,
        "harmonic_regression": harmonic_regression,
        "whittaker_smooth": whittaker_smooth,
    }

    rows: list[dict[str, Any]] = []
    for name, fn in methods.items():
        pred = np.asarray(fn(ts), dtype=float)
        eval_mask = valid_gt & np.isfinite(pred)

        err_all = pred[eval_mask] - arr_gt[eval_mask]
        rmse_all = float(np.sqrt(np.mean(err_all**2))) if err_all.size else np.nan
        mae_all = float(np.mean(np.abs(err_all))) if err_all.size else np.nan
        bias_all = float(np.mean(err_all)) if err_all.size else np.nan

        ss_res = float(np.sum(err_all**2))
        ss_tot = float(np.sum((arr_gt[eval_mask] - np.mean(arr_gt[eval_mask])) ** 2))
        r2_all = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else np.nan

        gap_eval = gap_mask & np.isfinite(pred)
        if np.any(gap_eval):
            err_gap = pred[gap_eval] - arr_gt[gap_eval]
            rmse_gap = float(np.sqrt(np.mean(err_gap**2)))
            mae_gap = float(np.mean(np.abs(err_gap)))
        else:
            rmse_gap = np.nan
            mae_gap = np.nan

        rows.append(
            {
                "method": name,
                "rmse": rmse_all,
                "mae": mae_all,
                "bias": bias_all,
                "r2": r2_all,
                "gap_rmse": rmse_gap,
                "gap_mae": mae_gap,
                "n_gaps": int(gap_mask.sum()),
            }
        )

    df = pd.DataFrame(rows).set_index("method")
    logger.info("Gap-filling comparison complete:\n%s", df.to_string())
    return df
