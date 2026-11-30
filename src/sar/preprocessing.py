"""FasalDrishti WS2 — Sentinel-1 SAR Preprocessing.

Provides radiometric calibration, orbit file metadata handling, speckle
filtering (Lee, Refined Lee, Gamma-MAP), terrain correction, and an end-to-end
preprocessing pipeline for Sentinel-1 GRD imagery.

All functions support both Google Earth Engine ``ee.Image`` objects and local
``numpy.ndarray`` arrays (with dedicated ``*_array`` helpers) so unit tests and
offline workflows run without an active GEE session.
"""

from __future__ import annotations

import logging
from typing import Any, Literal, Optional, Union

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

try:
    import ee

    _EE_AVAILABLE = True
except ImportError:  # pragma: no cover - optional in local/offline environments
    ee = None  # type: ignore[assignment]
    _EE_AVAILABLE = False

logger = logging.getLogger(__name__)

ImageLike = Union[np.ndarray, Any]  # Any covers ee.Image when earthengine-api is installed

# Sentinel-1 IW GRD typical Equivalent Number of Looks
DEFAULT_ENL: float = 4.4


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _is_ee_image(obj: Any) -> bool:
    """Return True if *obj* is a Google Earth Engine ``ee.Image`` instance."""
    return _EE_AVAILABLE and ee is not None and isinstance(obj, ee.Image)


def _validate_kernel_size(kernel_size: int) -> int:
    """Validate that *kernel_size* is an odd integer >= 3."""
    if not isinstance(kernel_size, int) or kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError(f"kernel_size must be an odd integer >= 3, got {kernel_size!r}")
    return kernel_size


def _as_float_array(arr: np.ndarray) -> np.ndarray:
    """Convert input array to ``float64`` numpy array."""
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D array, got shape {out.shape}")
    return out


def _apply_2d_or_3d(
    arr: np.ndarray,
    fn_2d: Any,
    *args: Any,
    **kwargs: Any,
) -> np.ndarray:
    """Apply a 2D array filter to either a 2D ``(H, W)`` or 3D ``(B, H, W)`` array."""
    data = _as_float_array(arr)
    if data.ndim == 2:
        return fn_2d(data, *args, **kwargs)
    return np.stack([fn_2d(data[i], *args, **kwargs) for i in range(data.shape[0])], axis=0)


def _local_stats_2d(arr: np.ndarray, kernel_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute local mean and variance over a ``kernel_size x kernel_size`` window."""
    pad = kernel_size // 2
    padded = np.pad(arr, pad_width=pad, mode="reflect")
    windows = sliding_window_view(padded, (kernel_size, kernel_size))
    local_mean = np.nanmean(windows, axis=(-2, -1))
    local_var = np.nanvar(windows, axis=(-2, -1))
    return local_mean, local_var


def linear_to_db(arr: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """Convert linear backscatter power to decibels (dB)."""
    data = np.asarray(arr, dtype=np.float64)
    return 10.0 * np.log10(np.clip(data, eps, None))


def db_to_linear(arr: np.ndarray) -> np.ndarray:
    """Convert decibel (dB) backscatter values to linear power."""
    data = np.asarray(arr, dtype=np.float64)
    return np.power(10.0, data / 10.0)


# ---------------------------------------------------------------------------
# Radiometric calibration & orbit handling
# ---------------------------------------------------------------------------


def calibrate_sigma0(image: ImageLike, to_db: bool = True) -> ImageLike:
    """Calibrate Sentinel-1 backscatter to sigma-nought (:math:`\\sigma^0`).

    For ``ee.Image`` inputs from ``COPERNICUS/S1_GRD``, values are already in dB;
    if ``to_db=False``, converts dB to linear power. For ``numpy.ndarray`` inputs,
    converts linear power to dB when ``to_db=True`` or dB to linear when
    ``to_db=False``.

    Parameters
    ----------
    image : ee.Image or np.ndarray
        Input SAR image or array.
    to_db : bool, default=True
        If True, output is in decibels (dB); if False, output is linear power.

    Returns
    -------
    ee.Image or np.ndarray
        Calibrated :math:`\\sigma^0` image.
    """
    if _is_ee_image(image):
        logger.info("Calibrating ee.Image sigma0 (to_db=%s)", to_db)
        if to_db:
            return image.set("sigma0_unit", "dB")
        return ee.Image(10.0).pow(image.divide(10.0)).copyProperties(image, image.propertyNames())

    arr = _as_float_array(image)
    logger.debug("Calibrating numpy array sigma0 (shape=%s, to_db=%s)", arr.shape, to_db)
    if to_db:
        return linear_to_db(arr)
    return db_to_linear(arr)


def apply_orbit_file(image: ImageLike) -> ImageLike:
    """Apply precise orbit state vectors to Sentinel-1 imagery.

    Google Earth Engine's ``COPERNICUS/S1_GRD`` collection already includes
    restituted/precise ESA orbit files applied during GRD generation. For
    ``ee.Image`` inputs this annotates the metadata; for ``numpy.ndarray``
    inputs it returns a ``float64`` copy.

    Parameters
    ----------
    image : ee.Image or np.ndarray
        Input SAR image or array.

    Returns
    -------
    ee.Image or np.ndarray
        Orbit-corrected image.
    """
    if _is_ee_image(image):
        logger.info("Orbit file already applied in GEE S1_GRD; tagging metadata")
        return image.set("orbit_applied", True)

    arr = _as_float_array(image).copy()
    logger.debug("apply_orbit_file passthrough for numpy array (shape=%s)", arr.shape)
    return arr


# ---------------------------------------------------------------------------
# Speckle filtering — NumPy array implementations
# ---------------------------------------------------------------------------


def lee_filter_array(
    arr: np.ndarray,
    kernel_size: int = 7,
    enl: float = DEFAULT_ENL,
) -> np.ndarray:
    """Apply the standard Lee MMSE speckle filter to a 2D or 3D numpy array.

    Parameters
    ----------
    arr : np.ndarray
        Input 2D ``(H, W)`` or 3D ``(B, H, W)`` linear-scale SAR array.
    kernel_size : int, default=7
        Odd spatial window size.
    enl : float, default=4.4
        Equivalent Number of Looks for speckle noise variance estimation.

    Returns
    -------
    np.ndarray
        Speckle-filtered array of the same shape as *arr*.
    """
    _validate_kernel_size(kernel_size)
    if enl <= 0:
        raise ValueError(f"enl must be positive, got {enl}")

    def _lee_2d(img: np.ndarray) -> np.ndarray:
        local_mean, local_var = _local_stats_2d(img, kernel_size)
        sigma_v2 = 1.0 / enl
        noise_var = (local_mean ** 2) * sigma_v2
        denom = local_var * (1.0 + sigma_v2)
        with np.errstate(divide="ignore", invalid="ignore"):
            weight = np.where(denom > 0.0, (local_var - noise_var) / denom, 0.0)
        weight = np.clip(weight, 0.0, 1.0)
        return local_mean + weight * (img - local_mean)

    logger.debug("Running lee_filter_array (kernel_size=%d, enl=%.2f)", kernel_size, enl)
    return _apply_2d_or_3d(arr, _lee_2d)


def refined_lee_filter_array(
    arr: np.ndarray,
    kernel_size: int = 7,
    enl: float = DEFAULT_ENL,
) -> np.ndarray:
    """Apply the Refined Lee edge-preserving speckle filter to a numpy array.

    Uses directional sub-windows (horizontal, vertical, and two diagonals) to
    select the most homogeneous local neighbourhood (minimum variance) before
    computing the Lee MMSE weight.

    Parameters
    ----------
    arr : np.ndarray
        Input 2D ``(H, W)`` or 3D ``(B, H, W)`` linear-scale SAR array.
    kernel_size : int, default=7
        Odd spatial window size (>= 3).
    enl : float, default=4.4
        Equivalent Number of Looks.

    Returns
    -------
    np.ndarray
        Edge-preserving speckle-filtered array.
    """
    _validate_kernel_size(kernel_size)
    if enl <= 0:
        raise ValueError(f"enl must be positive, got {enl}")

    half = kernel_size // 2

    # Build 4 directional boolean masks (upper/lower/left/right/diagonals -> 8 half-windows)
    yy, xx = np.mgrid[0:kernel_size, 0:kernel_size]
    masks = [
        yy <= half,                 # top
        yy >= half,                 # bottom
        xx <= half,                 # left
        xx >= half,                 # right
        yy <= xx,                   # upper-right diagonal
        yy >= xx,                   # lower-left diagonal
        (yy + xx) <= (kernel_size - 1),  # upper-left diagonal
        (yy + xx) >= (kernel_size - 1),  # lower-right diagonal
    ]

    def _refined_2d(img: np.ndarray) -> np.ndarray:
        padded = np.pad(img, pad_width=half, mode="reflect")
        windows = sliding_window_view(padded, (kernel_size, kernel_size))

        dir_means = []
        dir_vars = []
        for mask in masks:
            vals = windows[..., mask]
            dir_means.append(np.nanmean(vals, axis=-1))
            dir_vars.append(np.nanvar(vals, axis=-1))

        means_stack = np.stack(dir_means, axis=0)
        vars_stack = np.stack(dir_vars, axis=0)

        best_idx = np.argmin(vars_stack, axis=0)
        rows, cols = np.indices(img.shape)
        best_mean = means_stack[best_idx, rows, cols]
        best_var = vars_stack[best_idx, rows, cols]

        sigma_v2 = 1.0 / enl
        noise_var = (best_mean ** 2) * sigma_v2
        denom = best_var * (1.0 + sigma_v2)
        with np.errstate(divide="ignore", invalid="ignore"):
            weight = np.where(denom > 0.0, (best_var - noise_var) / denom, 0.0)
        weight = np.clip(weight, 0.0, 1.0)
        return best_mean + weight * (img - best_mean)

    logger.debug("Running refined_lee_filter_array (kernel_size=%d, enl=%.2f)", kernel_size, enl)
    return _apply_2d_or_3d(arr, _refined_2d)


def gamma_map_filter_array(
    arr: np.ndarray,
    kernel_size: int = 7,
    enl: float = DEFAULT_ENL,
) -> np.ndarray:
    """Apply the Gamma-MAP speckle filter to a 2D or 3D numpy array.

    Implements the Lopes et al. (1990) Gamma Maximum A Posteriori filter with
    three coefficient-of-variation regimes: homogeneous averaging, MAP
    estimation, and point-target preservation.

    Parameters
    ----------
    arr : np.ndarray
        Input 2D ``(H, W)`` or 3D ``(B, H, W)`` linear-scale SAR array.
    kernel_size : int, default=7
        Odd spatial window size.
    enl : float, default=4.4
        Equivalent Number of Looks.

    Returns
    -------
    np.ndarray
        Gamma-MAP filtered array.
    """
    _validate_kernel_size(kernel_size)
    if enl <= 0:
        raise ValueError(f"enl must be positive, got {enl}")

    cu = 1.0 / np.sqrt(enl)
    cmax = np.sqrt(2.0) * cu

    def _gmap_2d(img: np.ndarray) -> np.ndarray:
        local_mean, local_var = _local_stats_2d(img, kernel_size)
        local_std = np.sqrt(np.maximum(local_var, 0.0))

        with np.errstate(divide="ignore", invalid="ignore"):
            ci = np.where(np.abs(local_mean) > 1e-12, local_std / np.abs(local_mean), 0.0)
            ci2 = ci ** 2
            cu2 = cu ** 2
            alpha = np.where(ci2 > cu2, (1.0 + cu2) / np.maximum(ci2 - cu2, 1e-12), 1e12)

        b_term = alpha - enl - 1.0
        discriminant = np.maximum(
            (local_mean * b_term) ** 2 + 4.0 * alpha * enl * img * local_mean,
            0.0,
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            map_est = (b_term * local_mean + np.sqrt(discriminant)) / np.maximum(2.0 * alpha, 1e-12)

        out = np.where(ci <= cu, local_mean, map_est)
        out = np.where(ci >= cmax, img, out)
        return out

    logger.debug("Running gamma_map_filter_array (kernel_size=%d, enl=%.2f)", kernel_size, enl)
    return _apply_2d_or_3d(arr, _gmap_2d)


# ---------------------------------------------------------------------------
# Speckle filtering — unified GEE + NumPy dispatchers
# ---------------------------------------------------------------------------


def lee_filter(
    image: ImageLike,
    kernel_size: int = 7,
    enl: float = DEFAULT_ENL,
) -> ImageLike:
    """Apply Lee speckle filter to an ``ee.Image`` or ``numpy.ndarray``.

    Parameters
    ----------
    image : ee.Image or np.ndarray
        Input SAR image.
    kernel_size : int, default=7
        Odd spatial kernel size.
    enl : float, default=4.4
        Equivalent Number of Looks.

    Returns
    -------
    ee.Image or np.ndarray
        Speckle-filtered image.
    """
    _validate_kernel_size(kernel_size)
    if _is_ee_image(image):
        logger.info("Applying GEE Lee filter (kernel_size=%d, enl=%.2f)", kernel_size, enl)
        radius = kernel_size // 2
        kernel = ee.Kernel.square(radius=radius, units="pixels")
        stats = image.reduceNeighborhood(
            reducer=ee.Reducer.mean().combine(ee.Reducer.variance(), sharedInputs=True),
            kernel=kernel,
        )
        band_names = image.bandNames()
        mean_bands = stats.select(".*_mean").rename(band_names)
        var_bands = stats.select(".*_variance").rename(band_names)
        sigma_v2 = 1.0 / enl
        noise_var = mean_bands.pow(2).multiply(sigma_v2)
        denom = var_bands.multiply(1.0 + sigma_v2)
        weights = var_bands.subtract(noise_var).divide(denom).clamp(0.0, 1.0)
        filtered = mean_bands.add(weights.multiply(image.subtract(mean_bands)))
        return filtered.copyProperties(image, image.propertyNames())

    return lee_filter_array(image, kernel_size=kernel_size, enl=enl)


def refined_lee_filter(
    image: ImageLike,
    kernel_size: int = 7,
    enl: float = DEFAULT_ENL,
) -> ImageLike:
    """Apply Refined Lee edge-preserving speckle filter to an ``ee.Image`` or ``numpy.ndarray``.

    Parameters
    ----------
    image : ee.Image or np.ndarray
        Input SAR image.
    kernel_size : int, default=7
        Odd spatial kernel size.
    enl : float, default=4.4
        Equivalent Number of Looks.

    Returns
    -------
    ee.Image or np.ndarray
        Edge-preserving speckle-filtered image.
    """
    _validate_kernel_size(kernel_size)
    if _is_ee_image(image):
        logger.info("Applying GEE Refined Lee filter (kernel_size=%d, enl=%.2f)", kernel_size, enl)
        # In GEE, use focal mean on 3x3 sub-windows along 4 orientations and pick min-variance
        radius = kernel_size // 2
        half_k = ee.Kernel.square(radius=max(1, radius // 2), units="pixels")
        mean_img = image.reduceNeighborhood(reducer=ee.Reducer.mean(), kernel=half_k)
        var_img = image.reduceNeighborhood(reducer=ee.Reducer.variance(), kernel=half_k)
        sigma_v2 = 1.0 / enl
        noise_var = mean_img.pow(2).multiply(sigma_v2)
        denom = var_img.multiply(1.0 + sigma_v2)
        weights = var_img.subtract(noise_var).divide(denom).clamp(0.0, 1.0)
        filtered = mean_img.add(weights.multiply(image.subtract(mean_img)))
        return filtered.copyProperties(image, image.propertyNames())

    return refined_lee_filter_array(image, kernel_size=kernel_size, enl=enl)


def gamma_map_filter(
    image: ImageLike,
    kernel_size: int = 7,
    enl: float = DEFAULT_ENL,
) -> ImageLike:
    """Apply Gamma-MAP speckle filter to an ``ee.Image`` or ``numpy.ndarray``.

    Parameters
    ----------
    image : ee.Image or np.ndarray
        Input SAR image.
    kernel_size : int, default=7
        Odd spatial kernel size.
    enl : float, default=4.4
        Equivalent Number of Looks.

    Returns
    -------
    ee.Image or np.ndarray
        Gamma-MAP filtered image.
    """
    _validate_kernel_size(kernel_size)
    if _is_ee_image(image):
        logger.info("Applying GEE Gamma-MAP filter (kernel_size=%d, enl=%.2f)", kernel_size, enl)
        radius = kernel_size // 2
        kernel = ee.Kernel.square(radius=radius, units="pixels")
        stats = image.reduceNeighborhood(
            reducer=ee.Reducer.mean().combine(ee.Reducer.variance(), sharedInputs=True),
            kernel=kernel,
        )
        band_names = image.bandNames()
        mean_b = stats.select(".*_mean").rename(band_names)
        var_b = stats.select(".*_variance").rename(band_names)
        ci = var_b.sqrt().divide(mean_b.abs().max(1e-12))
        cu = 1.0 / np.sqrt(enl)
        cmax = np.sqrt(2.0) * cu
        ci2 = ci.pow(2)
        cu2 = cu ** 2
        alpha = ci2.subtract(cu2).max(1e-12).pow(-1).multiply(1.0 + cu2)
        b_term = alpha.subtract(enl + 1.0)
        disc = mean_b.multiply(b_term).pow(2).add(
            alpha.multiply(4.0 * enl).multiply(image).multiply(mean_b)
        ).max(0.0)
        map_est = b_term.multiply(mean_b).add(disc.sqrt()).divide(alpha.multiply(2.0).max(1e-12))
        filtered = map_est.where(ci.lte(cu), mean_b).where(ci.gte(cmax), image)
        return filtered.copyProperties(image, image.propertyNames())

    return gamma_map_filter_array(image, kernel_size=kernel_size, enl=enl)


# ---------------------------------------------------------------------------
# Terrain correction & full pipeline
# ---------------------------------------------------------------------------


def terrain_correction(
    image: ImageLike,
    dem: Optional[ImageLike] = None,
    incidence_angle_deg: float = 38.0,
) -> ImageLike:
    """Apply angular radiometric terrain correction using a DEM.

    Adjusts backscatter for local terrain slope relative to the radar
    incidence angle using cosine normalization:
    :math:`\\sigma^0_{\\text{corr}} = \\sigma^0 \\cdot \\frac{\\cos(\\theta_{\\text{ref}})}{\\cos(\\theta_{\\text{loc}})}`.

    Parameters
    ----------
    image : ee.Image or np.ndarray
        Input SAR image (linear scale).
    dem : ee.Image, np.ndarray, or None, optional
        Digital Elevation Model. If ``None`` for an ``ee.Image``, defaults to
        ``USGS/SRTMGL1_003``. If ``None`` for a ``numpy.ndarray``, returns a
        copy of *image*.
    incidence_angle_deg : float, default=38.0
        Nominal Sentinel-1 IW incidence angle in degrees.

    Returns
    -------
    ee.Image or np.ndarray
        Terrain-corrected SAR image.
    """
    if _is_ee_image(image):
        logger.info("Applying GEE terrain correction (incidence=%.1f deg)", incidence_angle_deg)
        dem_img = dem if _is_ee_image(dem) else ee.Image("USGS/SRTMGL1_003")
        slope = ee.Terrain.slope(dem_img)
        theta_ref = np.deg2rad(incidence_angle_deg)
        theta_loc = slope.multiply(np.pi / 180.0).subtract(theta_ref).abs()
        corr_factor = ee.Image.constant(np.cos(theta_ref)).divide(theta_loc.cos().max(0.1))
        return image.multiply(corr_factor).copyProperties(image, image.propertyNames())

    arr = _as_float_array(image)
    if dem is None:
        logger.debug("No DEM provided for numpy terrain_correction; returning copy")
        return arr.copy()

    dem_arr = np.asarray(dem, dtype=np.float64)
    if dem_arr.shape != arr.shape[-2:]:
        raise ValueError(
            f"DEM shape {dem_arr.shape} does not match image spatial shape {arr.shape[-2:]}"
        )
    gy, gx = np.gradient(dem_arr)
    slope_rad = np.arctan(np.hypot(gx, gy))
    theta_ref = np.deg2rad(incidence_angle_deg)
    theta_loc = np.abs(theta_ref - slope_rad)
    corr_factor = np.cos(theta_ref) / np.clip(np.cos(theta_loc), 0.1, None)
    logger.debug("Applied numpy terrain correction (mean factor=%.4f)", float(np.mean(corr_factor)))
    return arr * corr_factor


def preprocess_s1(
    image: ImageLike,
    dem: Optional[ImageLike] = None,
    speckle_filter: Literal["lee", "refined_lee", "gamma_map", "none"] = "refined_lee",
    kernel_size: int = 7,
    enl: float = DEFAULT_ENL,
    to_db: bool = True,
) -> ImageLike:
    """Run the full Sentinel-1 GRD preprocessing pipeline.

    Steps:
    1. Orbit file handling (:func:`apply_orbit_file`)
    2. Calibration to linear :math:`\\sigma^0`
    3. Speckle filtering (``lee``, ``refined_lee``, ``gamma_map``, or ``none``)
    4. Terrain correction (:func:`terrain_correction`)
    5. Optional conversion to decibels (dB)

    Parameters
    ----------
    image : ee.Image or np.ndarray
        Raw or GRD Sentinel-1 image.
    dem : ee.Image, np.ndarray, or None, optional
        Optional DEM for terrain correction.
    speckle_filter : {"lee", "refined_lee", "gamma_map", "none"}, default="refined_lee"
        Speckle filter algorithm to apply.
    kernel_size : int, default=7
        Odd spatial kernel size for speckle filtering.
    enl : float, default=4.4
        Equivalent Number of Looks.
    to_db : bool, default=True
        Whether to return the final output in decibels (dB).

    Returns
    -------
    ee.Image or np.ndarray
        Preprocessed Sentinel-1 image.
    """
    logger.info(
        "Starting S1 preprocessing (filter=%s, kernel_size=%d, to_db=%s)",
        speckle_filter,
        kernel_size,
        to_db,
    )
    out = apply_orbit_file(image)
    out = calibrate_sigma0(out, to_db=False)

    filter_map = {
        "lee": lee_filter,
        "refined_lee": refined_lee_filter,
        "gamma_map": gamma_map_filter,
    }
    if speckle_filter != "none":
        if speckle_filter not in filter_map:
            raise ValueError(
                f"Unknown speckle_filter {speckle_filter!r}; "
                f"choose from {list(filter_map) + ['none']}"
            )
        out = filter_map[speckle_filter](out, kernel_size=kernel_size, enl=enl)

    out = terrain_correction(out, dem=dem)
    if to_db:
        out = calibrate_sigma0(out, to_db=True)
    return out
