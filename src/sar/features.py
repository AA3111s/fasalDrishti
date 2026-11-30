"""FasalDrishti WS2 — SAR Feature Engineering.

Computes dual-polarization SAR vegetation indices (VV/VH ratio, RVI,
Cross-Ratio, RFDI), temporal summary statistics from backscatter time-series,
and spatial GLCM texture features from SAR imagery.

Supports ``numpy.ndarray``, ``pandas.Series``, scalar floats, and Google Earth
Engine ``ee.Image`` objects where applicable.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Sequence, Union

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

try:
    import ee

    _EE_AVAILABLE = True
except ImportError:  # pragma: no cover - optional in local/offline environments
    ee = None  # type: ignore[assignment]
    _EE_AVAILABLE = False

logger = logging.getLogger(__name__)

ArrayOrScalar = Union[np.ndarray, pd.Series, float, int, Any]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _is_ee_image(obj: Any) -> bool:
    """Return True if *obj* is a Google Earth Engine ``ee.Image`` instance."""
    return _EE_AVAILABLE and ee is not None and isinstance(obj, ee.Image)


def _to_linear(val: Union[np.ndarray, pd.Series, float, int]) -> np.ndarray:
    """Convert dB values to linear power."""
    return np.power(10.0, np.asarray(val, dtype=np.float64) / 10.0)


def _wrap_like(result: np.ndarray, ref: Any) -> Any:
    """Preserve ``pd.Series`` index or scalar float when *ref* is not an ndarray."""
    if isinstance(ref, pd.Series):
        return pd.Series(result, index=ref.index, name=ref.name)
    if np.isscalar(ref):
        return float(result)
    return result


# ---------------------------------------------------------------------------
# Polarization indices & ratios
# ---------------------------------------------------------------------------


def compute_vv_vh_ratio(
    vv: ArrayOrScalar,
    vh: ArrayOrScalar,
    in_db: bool = True,
    eps: float = 1e-10,
) -> ArrayOrScalar:
    """Compute the VV / VH polarization ratio.

    In decibel space, ``VV_dB - VH_dB`` is equivalent to
    ``10 * log10(VV_lin / VH_lin)``. In linear space, computes ``VV / VH``.

    Parameters
    ----------
    vv : np.ndarray, pd.Series, float, or ee.Image
        VV backscatter.
    vh : np.ndarray, pd.Series, float, or ee.Image
        VH backscatter.
    in_db : bool, default=True
        Whether inputs are in decibels (dB).
    eps : float, default=1e-10
        Small constant to prevent division by zero in linear mode.

    Returns
    -------
    np.ndarray, pd.Series, float, or ee.Image
        VV/VH ratio in the same unit convention as *in_db*.
    """
    if _is_ee_image(vv) and _is_ee_image(vh):
        logger.debug("Computing GEE VV/VH ratio (in_db=%s)", in_db)
        if in_db:
            return vv.subtract(vh).rename("VV_VH_ratio")
        return vv.divide(vh.max(eps)).rename("VV_VH_ratio")

    vv_arr = np.asarray(vv, dtype=np.float64)
    vh_arr = np.asarray(vh, dtype=np.float64)
    if in_db:
        res = vv_arr - vh_arr
    else:
        denom = np.where(np.abs(vh_arr) > eps, vh_arr, np.sign(vh_arr) * eps + eps)
        res = vv_arr / denom
    return _wrap_like(res, vv)


def compute_rvi(
    vv: ArrayOrScalar,
    vh: ArrayOrScalar,
    in_db: bool = True,
    eps: float = 1e-10,
) -> ArrayOrScalar:
    """Compute the dual-pol Radar Vegetation Index (RVI).

    Defined for dual-polarization Sentinel-1 (VV, VH) in linear power as:
    :math:`\\text{RVI} = \\frac{4 \\cdot \\sigma^0_{\\text{VH}}}{\\sigma^0_{\\text{VV}} + \\sigma^0_{\\text{VH}}}`.

    Parameters
    ----------
    vv : np.ndarray, pd.Series, float, or ee.Image
        VV backscatter.
    vh : np.ndarray, pd.Series, float, or ee.Image
        VH backscatter.
    in_db : bool, default=True
        Whether inputs are in decibels (dB). Converted to linear power internally.
    eps : float, default=1e-10
        Small constant to guard against zero division.

    Returns
    -------
    np.ndarray, pd.Series, float, or ee.Image
        Dual-pol RVI values (typically in ``[0, 1]`` for vegetation).
    """
    if _is_ee_image(vv) and _is_ee_image(vh):
        logger.debug("Computing GEE dual-pol RVI (in_db=%s)", in_db)
        vv_lin = ee.Image(10.0).pow(vv.divide(10.0)) if in_db else vv
        vh_lin = ee.Image(10.0).pow(vh.divide(10.0)) if in_db else vh
        denom = vv_lin.add(vh_lin).max(eps)
        return vh_lin.multiply(4.0).divide(denom).rename("RVI")

    vv_lin = _to_linear(vv) if in_db else np.asarray(vv, dtype=np.float64)
    vh_lin = _to_linear(vh) if in_db else np.asarray(vh, dtype=np.float64)
    denom = np.maximum(vv_lin + vh_lin, eps)
    res = (4.0 * vh_lin) / denom
    return _wrap_like(res, vv)


def compute_cross_ratio(
    vv: ArrayOrScalar,
    vh: ArrayOrScalar,
    in_db: bool = True,
    eps: float = 1e-10,
) -> ArrayOrScalar:
    """Compute the Cross-Polarization Ratio (VH / VV).

    In decibel space, computes ``VH_dB - VV_dB``. In linear space, computes
    ``VH / VV``. Increases with canopy volume scattering during crop growth.

    Parameters
    ----------
    vv : np.ndarray, pd.Series, float, or ee.Image
        VV backscatter.
    vh : np.ndarray, pd.Series, float, or ee.Image
        VH backscatter.
    in_db : bool, default=True
        Whether inputs are in decibels (dB).
    eps : float, default=1e-10
        Small constant to prevent division by zero in linear mode.

    Returns
    -------
    np.ndarray, pd.Series, float, or ee.Image
        Cross-polarization ratio.
    """
    if _is_ee_image(vv) and _is_ee_image(vh):
        logger.debug("Computing GEE Cross-Ratio VH/VV (in_db=%s)", in_db)
        if in_db:
            return vh.subtract(vv).rename("CR")
        return vh.divide(vv.max(eps)).rename("CR")

    vv_arr = np.asarray(vv, dtype=np.float64)
    vh_arr = np.asarray(vh, dtype=np.float64)
    if in_db:
        res = vh_arr - vv_arr
    else:
        denom = np.where(np.abs(vv_arr) > eps, vv_arr, np.sign(vv_arr) * eps + eps)
        res = vh_arr / denom
    return _wrap_like(res, vv)


def compute_radar_forest_degradation_index(
    vv: ArrayOrScalar,
    vh: ArrayOrScalar,
    in_db: bool = True,
    eps: float = 1e-10,
) -> ArrayOrScalar:
    """Compute the Radar Forest Degradation Index (RFDI).

    Defined in linear power as:
    :math:`\\text{RFDI} = \\frac{\\sigma^0_{\\text{VV}} - \\sigma^0_{\\text{VH}}}{\\sigma^0_{\\text{VV}} + \\sigma^0_{\\text{VH}}}`.

    Ranges from near 0 for dense canopy volume scattering to near 1 for bare
    or degraded surfaces.

    Parameters
    ----------
    vv : np.ndarray, pd.Series, float, or ee.Image
        VV backscatter.
    vh : np.ndarray, pd.Series, float, or ee.Image
        VH backscatter.
    in_db : bool, default=True
        Whether inputs are in decibels (dB). Converted to linear power internally.
    eps : float, default=1e-10
        Small constant to guard against zero division.

    Returns
    -------
    np.ndarray, pd.Series, float, or ee.Image
        RFDI values.
    """
    if _is_ee_image(vv) and _is_ee_image(vh):
        logger.debug("Computing GEE RFDI (in_db=%s)", in_db)
        vv_lin = ee.Image(10.0).pow(vv.divide(10.0)) if in_db else vv
        vh_lin = ee.Image(10.0).pow(vh.divide(10.0)) if in_db else vh
        denom = vv_lin.add(vh_lin).max(eps)
        return vv_lin.subtract(vh_lin).divide(denom).rename("RFDI")

    vv_lin = _to_linear(vv) if in_db else np.asarray(vv, dtype=np.float64)
    vh_lin = _to_linear(vh) if in_db else np.asarray(vh, dtype=np.float64)
    denom = np.maximum(vv_lin + vh_lin, eps)
    res = (vv_lin - vh_lin) / denom
    return _wrap_like(res, vv)


# ---------------------------------------------------------------------------
# Temporal feature extraction
# ---------------------------------------------------------------------------


def extract_temporal_features(
    ts: Union[np.ndarray, pd.Series, Sequence[float]],
    dates: Optional[Union[Sequence[Any], pd.Index]] = None,
) -> Dict[str, Any]:
    """Extract temporal summary statistics from a 1D SAR backscatter time-series.

    Computes ``mean``, ``std``, ``min``, ``max``, ``range``, ``slope``,
    ``peak_value``, ``peak_date``, and ``integral``.

    Parameters
    ----------
    ts : np.ndarray, pd.Series, or Sequence[float]
        1D time-series of backscatter or index values.
    dates : Sequence or pd.Index, optional
        Timestamps corresponding to *ts*. If omitted and *ts* is a
        ``pd.Series``, ``ts.index`` is used; otherwise integer indices
        ``0..N-1`` are used.

    Returns
    -------
    dict of str to float or Any
        Dictionary containing ``mean``, ``std``, ``min``, ``max``, ``range``,
        ``slope``, ``peak_value``, ``peak_date``, and ``integral``.
    """
    if dates is None and isinstance(ts, pd.Series):
        date_seq = list(ts.index)
    elif dates is not None:
        date_seq = list(dates)
    else:
        date_seq = None

    arr = np.asarray(ts, dtype=np.float64).ravel()
    if arr.size == 0:
        raise ValueError("Input time-series `ts` must not be empty.")

    if date_seq is not None and len(date_seq) != arr.size:
        raise ValueError(
            f"Length of `dates` ({len(date_seq)}) must match length of `ts` ({arr.size})."
        )

    valid_mask = ~np.isnan(arr)
    if not np.any(valid_mask):
        logger.warning("Time-series contains only NaN values; returning NaN features")
        return {
            "mean": float("nan"),
            "std": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
            "range": float("nan"),
            "slope": float("nan"),
            "peak_value": float("nan"),
            "peak_date": None,
            "integral": float("nan"),
        }

    valid_vals = arr[valid_mask]
    valid_x = np.flatnonzero(valid_mask).astype(np.float64)

    mean_val = float(np.mean(valid_vals))
    std_val = float(np.std(valid_vals, ddof=0))
    min_val = float(np.min(valid_vals))
    max_val = float(np.max(valid_vals))
    range_val = max_val - min_val

    if valid_vals.size >= 2:
        slope_val = float(np.polyfit(valid_x, valid_vals, 1)[0])
        trapz_fn = getattr(np, "trapezoid", None) or np.trapz
        integral_val = float(trapz_fn(valid_vals, x=valid_x))
    else:
        slope_val = 0.0
        integral_val = 0.0

    local_peak_pos = int(np.argmax(valid_vals))
    orig_peak_idx = int(np.flatnonzero(valid_mask)[local_peak_pos])
    peak_date = date_seq[orig_peak_idx] if date_seq is not None else orig_peak_idx

    logger.debug(
        "Extracted temporal features (n_valid=%d, mean=%.4f, peak=%.4f)",
        valid_vals.size,
        mean_val,
        max_val,
    )
    return {
        "mean": mean_val,
        "std": std_val,
        "min": min_val,
        "max": max_val,
        "range": range_val,
        "slope": slope_val,
        "peak_value": max_val,
        "peak_date": peak_date,
        "integral": integral_val,
    }


# ---------------------------------------------------------------------------
# Spatial GLCM texture features
# ---------------------------------------------------------------------------


def compute_texture_features(
    image: Union[np.ndarray, Any],
    kernel_size: int = 7,
    levels: int = 16,
) -> Union[Dict[str, np.ndarray], Any]:
    """Compute local GLCM texture features for a 2D SAR image.

    Computes horizontal (0-degree, offset 1) Grey-Level Co-occurrence Matrix
    (GLCM) texture metrics within a ``kernel_size x kernel_size`` sliding
    window: ``contrast``, ``dissimilarity``, ``homogeneity``, ``energy``,
    ``entropy``, and ``correlation``.

    For ``ee.Image`` inputs, delegates to ``ee.Image.glcmTexture``.

    Parameters
    ----------
    image : np.ndarray or ee.Image
        2D SAR image array or GEE image.
    kernel_size : int, default=7
        Odd spatial window size (>= 3).
    levels : int, default=16
        Number of quantization grey levels for numpy GLCM computation.

    Returns
    -------
    dict of str to np.ndarray, or ee.Image
        Mapping of texture metric names to 2D arrays of the same shape as
        *image*, or an ``ee.Image`` with GLCM bands.
    """
    if not isinstance(kernel_size, int) or kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError(f"kernel_size must be an odd integer >= 3, got {kernel_size!r}")

    if _is_ee_image(image):
        logger.info("Computing GEE GLCM texture features (kernel_size=%d)", kernel_size)
        quantized = image.multiply(10.0).toInt32()
        return quantized.glcmTexture(size=kernel_size // 2)

    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array for compute_texture_features, got shape {arr.shape}")

    logger.debug(
        "Computing numpy GLCM texture features (shape=%s, kernel_size=%d, levels=%d)",
        arr.shape,
        kernel_size,
        levels,
    )

    finite_mask = np.isfinite(arr)
    if not np.any(finite_mask):
        zeros = np.zeros_like(arr, dtype=np.float64)
        return {
            name: zeros.copy()
            for name in ("contrast", "dissimilarity", "homogeneity", "energy", "entropy", "correlation")
        }

    vmin = float(np.nanmin(arr))
    vmax = float(np.nanmax(arr))
    if vmax - vmin < 1e-12:
        q = np.zeros(arr.shape, dtype=np.int32)
    else:
        scaled = (np.where(finite_mask, arr, vmin) - vmin) / (vmax - vmin)
        q = np.clip((scaled * (levels - 1)).astype(np.int32), 0, levels - 1)

    pad = kernel_size // 2
    padded = np.pad(q, pad_width=pad, mode="reflect")
    windows = sliding_window_view(padded, (kernel_size, kernel_size))  # (H, W, K, K)

    # Horizontal co-occurrence pairs (i, j) within each window
    left = windows[..., :, :-1].reshape(arr.shape[0], arr.shape[1], -1)
    right = windows[..., :, 1:].reshape(arr.shape[0], arr.shape[1], -1)

    h, w, n_pairs = left.shape
    pair_idx = left * levels + right  # values in [0, levels^2 - 1]

    # Build normalized GLCM per pixel via bincount over flattened pixels
    flat_pairs = pair_idx.reshape(h * w, n_pairs)
    offsets = np.arange(h * w)[:, None] * (levels * levels)
    counts = np.bincount((flat_pairs + offsets).ravel(), minlength=h * w * levels * levels)
    glcm = counts.reshape(h, w, levels, levels).astype(np.float64)
    # Symmetrize and normalize
    glcm = glcm + np.swapaxes(glcm, -2, -1)
    glcm_sum = glcm.sum(axis=(-2, -1), keepdims=True)
    glcm = np.where(glcm_sum > 0.0, glcm / np.maximum(glcm_sum, 1e-12), 0.0)

    idx = np.arange(levels, dtype=np.float64)
    ii, jj = np.meshgrid(idx, idx, indexing="ij")
    diff = ii - jj
    abs_diff = np.abs(diff)

    contrast = np.sum(glcm * (diff ** 2), axis=(-2, -1))
    dissimilarity = np.sum(glcm * abs_diff, axis=(-2, -1))
    homogeneity = np.sum(glcm / (1.0 + diff ** 2), axis=(-2, -1))
    energy = np.sqrt(np.sum(glcm ** 2, axis=(-2, -1)))
    with np.errstate(divide="ignore", invalid="ignore"):
        log_p = np.where(glcm > 0.0, np.log2(glcm), 0.0)
    entropy = -np.sum(glcm * log_p, axis=(-2, -1))

    # GLCM correlation
    px = glcm.sum(axis=-1)  # (H, W, levels)
    py = glcm.sum(axis=-2)  # (H, W, levels)
    mu_x = np.sum(px * idx, axis=-1, keepdims=True)
    mu_y = np.sum(py * idx, axis=-1, keepdims=True)
    var_x = np.sum(px * (idx - mu_x) ** 2, axis=-1)
    var_y = np.sum(py * (idx - mu_y) ** 2, axis=-1)
    denom_corr = np.sqrt(var_x * var_y)

    num_corr = np.sum(
        glcm * (ii[None, None, :, :] - mu_x[..., None]) * (jj[None, None, :, :] - mu_y[..., None]),
        axis=(-2, -1),
    )
    correlation = np.where(denom_corr > 1e-12, num_corr / np.maximum(denom_corr, 1e-12), 1.0)

    return {
        "contrast": contrast,
        "dissimilarity": dissimilarity,
        "homogeneity": homogeneity,
        "energy": energy,
        "entropy": entropy,
        "correlation": correlation,
    }
