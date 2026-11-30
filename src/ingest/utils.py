"""Utility helpers for satellite data ingestion and spatial/temporal processing."""

from __future__ import annotations

import logging
from typing import Any, Mapping, Tuple, Union

import numpy as np
import pandas as pd

from src.config import CRS_EPSG, KHARIF_SEASONS

try:
    import ee  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover - optional in offline/test environments
    ee = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

CRSInput = Union[str, int]
TimeSeriesInput = Union[np.ndarray, pd.Series, list[float]]


def date_range_kharif(year: int) -> Tuple[str, str]:
    """Return ISO start and end dates for the Kharif growing season of ``year``.

    Checks ``KHARIF_SEASONS`` from :mod:`src.config` first and falls back to the
    standard June 1 – November 30 window for any other year.

    Args:
        year: Calendar year (e.g. ``2022``).

    Returns:
        Tuple of ``(start_date, end_date)`` in ``YYYY-MM-DD`` format.

    Raises:
        ValueError: If ``year`` is outside a plausible range (< 1980 or > 2100).
    """
    if year < 1980 or year > 2100:
        raise ValueError(f"Year {year} is out of valid range [1980, 2100].")

    for season in KHARIF_SEASONS:
        if season.year == year:
            logger.debug("Using configured Kharif window for %d: %s -> %s", year, season.start, season.end)
            return season.start, season.end

    start = f"{year}-06-01"
    end = f"{year}-11-30"
    logger.debug("Using default Kharif window for %d: %s -> %s", year, start, end)
    return start, end


def _normalize_crs(crs: CRSInput) -> str:
    """Normalise an EPSG integer or string CRS into an authority string."""
    if isinstance(crs, int):
        return f"EPSG:{crs}"
    return crs


def reproject_geometry(
    geom: Any,
    src_crs: CRSInput,
    dst_crs: CRSInput = CRS_EPSG,
) -> Any:
    """Reproject a Shapely geometry or GeoJSON mapping between coordinate systems.

    Args:
        geom: A Shapely geometry instance or a GeoJSON-like mapping.
        src_crs: Source CRS (e.g. ``"EPSG:32643"`` or ``32643``).
        dst_crs: Destination CRS (defaults to ``CRS_EPSG`` / WGS-84).

    Returns:
        Reprojected Shapely geometry (or GeoJSON dict if a mapping was passed).

    Raises:
        ImportError: If ``pyproj`` or ``shapely`` is not installed.
    """
    try:
        from pyproj import Transformer
        from shapely.geometry import mapping, shape
        from shapely.ops import transform
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "pyproj and shapely are required for reproject_geometry()."
        ) from exc

    src = _normalize_crs(src_crs)
    dst = _normalize_crs(dst_crs)

    is_mapping = isinstance(geom, Mapping)
    shp = shape(geom) if is_mapping else geom

    if src == dst:
        return dict(geom) if is_mapping else shp

    transformer = Transformer.from_crs(src, dst, always_xy=True)
    reprojected = transform(transformer.transform, shp)
    logger.debug("Reprojected geometry from %s to %s", src, dst)
    return mapping(reprojected) if is_mapping else reprojected


def parcel_to_ee_geometry(gdf_row: Any) -> Any:
    """Convert a GeoDataFrame row, Series, or geometry into an ``ee.Geometry``.

    Supports:
    - A ``pandas.Series`` / GeoDataFrame row with a ``geometry`` attribute or key.
    - A Shapely geometry object.
    - A GeoJSON-like ``dict`` containing ``type`` and ``coordinates``.

    Args:
        gdf_row: Parcel row or geometry representation.

    Returns:
        An ``ee.Geometry`` instance in WGS-84.

    Raises:
        ImportError: If ``earthengine-api`` is not installed.
        ValueError: If geometry cannot be extracted or converted.
    """
    if ee is None:
        raise ImportError(
            "earthengine-api is required for parcel_to_ee_geometry()."
        )

    geom: Any
    if isinstance(gdf_row, Mapping):
        if "type" in gdf_row and "coordinates" in gdf_row:
            return ee.Geometry(dict(gdf_row))
        if "geometry" in gdf_row:
            geom = gdf_row["geometry"]
        else:
            raise ValueError("Mapping does not contain 'geometry' or GeoJSON fields.")
    elif hasattr(gdf_row, "geometry"):
        geom = gdf_row.geometry
    else:
        geom = gdf_row

    if isinstance(geom, Mapping) and "type" in geom and "coordinates" in geom:
        return ee.Geometry(dict(geom))

    try:
        from shapely.geometry import mapping
    except ImportError as exc:  # pragma: no cover
        raise ImportError("shapely is required to convert geometry objects.") from exc

    geojson = mapping(geom)
    return ee.Geometry(geojson)


def validate_time_series(
    ts: TimeSeriesInput,
    min_valid_fraction: float = 0.3,
    value_range: Tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Validate a 1-D vegetation index or weather time series.

    Checks length, missing-value (NaN/inf) fraction, optional physical bounds,
    and whether the series has enough valid observations for downstream gap
    filling.

    Args:
        ts: 1-D array, ``pandas.Series``, or list of floats.
        min_valid_fraction: Minimum fraction of finite observations required
            for ``is_valid`` to be ``True``.
        value_range: Optional ``(min_val, max_val)`` inclusive bounds check.

    Returns:
        Dictionary containing ``is_valid``, ``length``, ``valid_count``,
        ``nan_count``, ``valid_fraction``, ``out_of_range_count``, and
        ``issues`` (list of human-readable diagnostic strings).
    """
    arr = np.asarray(ts, dtype=float)
    issues: list[str] = []

    if arr.ndim != 1:
        issues.append(f"Expected 1-D array, got {arr.ndim}-D.")
        arr = arr.ravel()

    length = int(arr.size)
    if length == 0:
        issues.append("Time series is empty.")
        return {
            "is_valid": False,
            "length": 0,
            "valid_count": 0,
            "nan_count": 0,
            "valid_fraction": 0.0,
            "out_of_range_count": 0,
            "issues": issues,
        }

    finite_mask = np.isfinite(arr)
    valid_count = int(finite_mask.sum())
    nan_count = length - valid_count
    valid_fraction = float(valid_count / length)

    if valid_fraction < min_valid_fraction:
        issues.append(
            f"Valid fraction {valid_fraction:.2%} is below threshold {min_valid_fraction:.2%}."
        )

    out_of_range_count = 0
    if value_range is not None and valid_count > 0:
        low, high = value_range
        valid_vals = arr[finite_mask]
        out_mask = (valid_vals < low) | (valid_vals > high)
        out_of_range_count = int(out_mask.sum())
        if out_of_range_count > 0:
            issues.append(
                f"{out_of_range_count} values fall outside [{low}, {high}]."
            )

    if isinstance(ts, pd.Series) and isinstance(ts.index, pd.DatetimeIndex) and not ts.index.is_monotonic_increasing:
        issues.append("DatetimeIndex is not monotonically increasing.")

    is_valid = len(issues) == 0
    if not is_valid:
        logger.debug("Time series validation failed: %s", "; ".join(issues))

    return {
        "is_valid": is_valid,
        "length": length,
        "valid_count": valid_count,
        "nan_count": nan_count,
        "valid_fraction": valid_fraction,
        "out_of_range_count": out_of_range_count,
        "issues": issues,
    }
