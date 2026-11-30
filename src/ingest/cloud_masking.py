"""Sentinel-2 cloud masking methods and comparison utilities for Google Earth Engine."""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

try:
    import ee  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover - optional in offline/test environments
    ee = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

# Sentinel-2 Scene Classification Layer (SCL) classes to mask out:
# 1: Saturated/defective, 2: Dark area pixels, 3: Cloud shadows,
# 8: Cloud medium probability, 9: Cloud high probability,
# 10: Thin cirrus, 11: Snow/ice
SCL_INVALID_CLASSES: list[int] = [1, 2, 3, 8, 9, 10, 11]
SCL_VALID_CLASSES: list[int] = [4, 5, 6, 7]


def _require_ee() -> None:
    """Raise a clear ImportError if ``earthengine-api`` is unavailable."""
    if ee is None:
        raise ImportError(
            "earthengine-api is required for Earth Engine cloud masking operations."
        )


def mask_scl(image: Any) -> Any:
    """Mask clouds, shadows, and defective pixels using the Sentinel-2 ``SCL`` band.

    Retains vegetation (4), bare soils/not-vegetated (5), water (6), and
    unclassified (7) pixels.

    Args:
        image: Sentinel-2 L2A ``ee.Image`` containing the ``SCL`` band.

    Returns:
        Cloud-masked ``ee.Image`` with original properties preserved.
    """
    _require_ee()
    scl = image.select("SCL")
    valid_mask = (
        scl.eq(4)
        .Or(scl.eq(5))
        .Or(scl.eq(6))
        .Or(scl.eq(7))
    )
    return image.updateMask(valid_mask).copyProperties(image, image.propertyNames())


def mask_s2cloudless(image: Any, prob_threshold: int = 40) -> Any:
    """Mask clouds using s2cloudless cloud probability (``COPERNICUS/S2_CLOUD_PROBABILITY``).

    Expects ``image`` to have a ``probability`` band (e.g. from joining
    ``COPERNICUS/S2_CLOUD_PROBABILITY``) or looks up the matching image by
    ``system:index`` if ``probability`` is not already present.

    Args:
        image: Sentinel-2 ``ee.Image``.
        prob_threshold: Maximum allowed cloud probability percentage (0–100).
            Pixels with ``probability >= prob_threshold`` are masked.

    Returns:
        Cloud-masked ``ee.Image`` with original properties preserved.
    """
    _require_ee()
    if not 0 <= prob_threshold <= 100:
        raise ValueError(f"prob_threshold must be in [0, 100], got {prob_threshold}.")

    band_names = image.bandNames()
    has_prob = band_names.contains("probability")

    def _from_joined() -> Any:
        return image.select("probability")

    def _from_collection() -> Any:
        s2_cloud = (
            ee.ImageCollection("COPERNICUS/S2_CLOUD_PROBABILITY")
            .filter(ee.Filter.eq("system:index", image.get("system:index")))
            .first()
        )
        return ee.Image(
            ee.Algorithms.If(
                s2_cloud,
                ee.Image(s2_cloud).select("probability"),
                ee.Image.constant(0).rename("probability"),
            )
        )

    prob_band = ee.Image(ee.Algorithms.If(has_prob, _from_joined(), _from_collection()))
    cloud_free = prob_band.lt(prob_threshold)
    return image.updateMask(cloud_free).copyProperties(image, image.propertyNames())


def mask_qa60(image: Any) -> Any:
    """Mask opaque and cirrus clouds using the Sentinel-2 ``QA60`` bitmask band.

    Bit 10 (``1 << 10``) indicates opaque clouds and bit 11 (``1 << 11``)
    indicates cirrus clouds.

    Args:
        image: Sentinel-2 ``ee.Image`` containing the ``QA60`` band.

    Returns:
        Cloud-masked ``ee.Image`` with original properties preserved.
    """
    _require_ee()
    qa = image.select("QA60")
    cloud_bit_mask = 1 << 10
    cirrus_bit_mask = 1 << 11
    mask = qa.bitwiseAnd(cloud_bit_mask).eq(0).And(qa.bitwiseAnd(cirrus_bit_mask).eq(0))
    return image.updateMask(mask).copyProperties(image, image.propertyNames())


def compute_cloud_fraction(
    image_collection: Any,
    geometry: Any,
    scale: int = 100,
) -> pd.DataFrame:
    """Compute per-image cloud fraction over ``geometry`` for a Sentinel-2 collection.

    Uses the ``SCL`` band (classes 8, 9, 10 for cloud/cirrus and 3 for shadow)
    when available, falling back to ``QA60`` bitmask.

    Args:
        image_collection: Sentinel-2 ``ee.ImageCollection``.
        geometry: Target ``ee.Geometry`` AOI.
        scale: Reduction scale in metres (default ``100`` for fast regional stats).

    Returns:
        ``pandas.DataFrame`` with columns ``date``, ``system_index``,
        ``cloud_fraction``, and ``cloudy_pixel_pct_meta``.
    """
    _require_ee()

    def _per_image(img: Any) -> Any:
        scl = img.select("SCL")
        is_cloudy = scl.eq(3).Or(scl.eq(8)).Or(scl.eq(9)).Or(scl.eq(10)).rename("cloudy")
        stats = is_cloudy.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=geometry,
            scale=scale,
            maxPixels=1e8,
            bestEffort=True,
        )
        return ee.Feature(
            None,
            {
                "date": img.date().format("YYYY-MM-dd"),
                "system_index": img.get("system:index"),
                "cloud_fraction": stats.get("cloudy"),
                "cloudy_pixel_pct_meta": img.get("CLOUDY_PIXEL_PERCENTAGE"),
            },
        )

    fc = image_collection.map(_per_image)
    features = fc.getInfo().get("features", [])
    rows = [feat.get("properties", {}) for feat in features]
    df = pd.DataFrame(rows)
    if not df.empty and "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)
    logger.info("Computed cloud fraction for %d Sentinel-2 scenes.", len(df))
    return df


def compare_masking_methods(
    image_collection: Any = None,
    geometry: Any = None,
    prob_threshold: int = 40,
    scale: int = 100,
) -> pd.DataFrame:
    """Compare SCL, s2cloudless, and QA60 cloud masking methods on an ImageCollection.

    For each method, computes the mean fraction of valid (unmasked) pixels
    retained across the collection over ``geometry``. If ``image_collection``
    or ``geometry`` is ``None`` (e.g. offline dry-run), returns a structured
    placeholder comparison table noting GEE was not provided.

    Args:
        image_collection: Optional Sentinel-2 ``ee.ImageCollection``.
        geometry: Optional ``ee.Geometry`` AOI.
        prob_threshold: Cloud probability threshold for ``mask_s2cloudless``.
        scale: Reduction scale in metres.

    Returns:
        ``pandas.DataFrame`` comparing ``method``, ``mean_valid_fraction``,
        ``mean_masked_fraction``, and ``scene_count``.
    """
    if image_collection is None or geometry is None or ee is None:
        logger.warning(
            "compare_masking_methods called without active GEE collection/geometry; "
            "returning empty comparison schema."
        )
        return pd.DataFrame(
            columns=["method", "mean_valid_fraction", "mean_masked_fraction", "scene_count"]
        )

    _require_ee()
    methods = {
        "SCL": mask_scl,
        f"s2cloudless_p{prob_threshold}": lambda img: mask_s2cloudless(img, prob_threshold),
        "QA60": mask_qa60,
    }

    results: list[dict[str, Any]] = []
    for name, mask_fn in methods.items():
        masked_col = image_collection.map(mask_fn)

        def _valid_frac(img: Any) -> Any:
            valid = img.select("B4").mask().rename("valid")
            stats = valid.reduceRegion(
                reducer=ee.Reducer.mean(),
                geometry=geometry,
                scale=scale,
                maxPixels=1e8,
                bestEffort=True,
            )
            return ee.Feature(None, {"valid_fraction": stats.get("valid")})

        fc = masked_col.map(_valid_frac)
        features = fc.getInfo().get("features", [])
        vals = [
            f["properties"]["valid_fraction"]
            for f in features
            if f.get("properties", {}).get("valid_fraction") is not None
        ]
        mean_valid = float(sum(vals) / len(vals)) if vals else 0.0
        results.append(
            {
                "method": name,
                "mean_valid_fraction": mean_valid,
                "mean_masked_fraction": 1.0 - mean_valid,
                "scene_count": len(features),
            }
        )

    df = pd.DataFrame(results)
    logger.info("Completed cloud masking comparison across %d methods.", len(df))
    return df
