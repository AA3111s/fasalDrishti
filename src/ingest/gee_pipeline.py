"""Google Earth Engine data ingestion pipeline for Sehore district (FasalDrishti)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from src.config import (
    PATHS,
    S2_BANDS,
    SAR_POLARISATIONS,
    SEHORE_BOUNDS,
    SENTINEL1_COLLECTION,
    SENTINEL2_COLLECTION,
    TARGET_RESOLUTION_M,
)
from src.ingest.cloud_masking import mask_qa60, mask_s2cloudless, mask_scl
from src.ingest.utils import date_range_kharif, parcel_to_ee_geometry
from src.ingest.weather_data import NASAPowerClient

try:
    import ee  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover - allows clean import without earthengine-api
    ee = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)


class SehoreDataPipeline:
    """End-to-end satellite & weather ingestion pipeline for Sehore district.

    Supports Google Earth Engine acquisition (Sentinel-2 L2A, Sentinel-1 GRD),
    vegetation index computation (NDVI, EVI, NDWI), parcel-level time-series
    extraction, NASA POWER weather ingestion, Drive/local export, and a local
    synthetic/interim Parquet fallback via :meth:`run_with_synthetic`.
    """

    def __init__(
        self,
        bounds: Mapping[str, float] | None = None,
        project: str | None = None,
    ) -> None:
        """Initialise the Sehore data pipeline.

        Args:
            bounds: Optional AOI bounding box with ``min_lon``, ``max_lon``,
                ``min_lat``, ``max_lat``. Defaults to ``SEHORE_BOUNDS``.
            project: Optional Google Cloud project ID for Earth Engine.
        """
        self.bounds: dict[str, float] = (
            dict(bounds) if bounds is not None else dict(SEHORE_BOUNDS)
        )
        self.project = project
        self._initialized = False
        self.aoi: Any = None
        self.weather_client = NASAPowerClient()

    @staticmethod
    def _ensure_ee_imported() -> None:
        """Raise a clear ImportError if ``earthengine-api`` is not installed."""
        if ee is None:
            raise ImportError(
                "earthengine-api is not installed. Install it or use run_with_synthetic()."
            )

    def initialize_gee(
        self,
        project: str | None = None,
        opt_url: str | None = None,
    ) -> bool:
        """Authenticate/initialise the Google Earth Engine Python client.

        Args:
            project: Optional Google Cloud project ID (overrides ``self.project``).
            opt_url: Optional Earth Engine endpoint URL (e.g. high-volume endpoint).

        Returns:
            ``True`` if initialisation succeeded, ``False`` otherwise.
        """
        if ee is None:
            logger.warning("earthengine-api is not installed; GEE unavailable.")
            return False

        target_project = project or self.project
        init_kwargs: dict[str, Any] = {}
        if target_project:
            init_kwargs["project"] = target_project
        if opt_url:
            init_kwargs["opt_url"] = opt_url

        try:
            ee.Initialize(**init_kwargs)
            self._initialized = True
            logger.info("Google Earth Engine initialized successfully.")
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "GEE initialization failed (%s). Call ee.Authenticate() or use "
                "run_with_synthetic() for offline execution.",
                exc,
            )
            self._initialized = False
            return False

    def define_aoi(self, bounds: Mapping[str, float] | None = None) -> Any:
        """Define the Sehore Area of Interest as an ``ee.Geometry.Rectangle``.

        Args:
            bounds: Optional bounding-box mapping overriding ``self.bounds``.
                Defaults to ``SEHORE_BOUNDS`` from :mod:`src.config`.

        Returns:
            ``ee.Geometry.Rectangle`` covering the study area.
        """
        self._ensure_ee_imported()
        bbox = dict(bounds) if bounds is not None else self.bounds
        self.aoi = ee.Geometry.Rectangle(
            [bbox["min_lon"], bbox["min_lat"], bbox["max_lon"], bbox["max_lat"]]
        )
        logger.info("Defined AOI geometry: %s", bbox)
        return self.aoi

    def _get_aoi(self, aoi: Any = None) -> Any:
        """Return provided AOI, cached ``self.aoi``, or build from ``self.bounds``."""
        if aoi is not None:
            return aoi
        if self.aoi is not None:
            return self.aoi
        return self.define_aoi()

    def fetch_sentinel2(
        self,
        aoi: Any = None,
        start_date: str | None = None,
        end_date: str | None = None,
        year: int = 2023,
        cloud_pct_max: float = 80.0,
        cloud_mask_method: str | None = "scl",
    ) -> Any:
        """Fetch Sentinel-2 Level-2A imagery for the AOI and date window.

        Args:
            aoi: Optional ``ee.Geometry`` (defaults to :meth:`define_aoi`).
            start_date: ISO start date (defaults to Kharif start for ``year``).
            end_date: ISO end date (defaults to Kharif end for ``year``).
            year: Kharif year used when ``start_date``/``end_date`` are omitted.
            cloud_pct_max: Scene-level ``CLOUDY_PIXEL_PERCENTAGE`` filter.
            cloud_mask_method: One of ``"scl"``, ``"s2cloudless"``, ``"qa60"``,
                or ``None`` to skip pixel-level masking.

        Returns:
            Filtered (and optionally cloud-masked) ``ee.ImageCollection``.
        """
        self._ensure_ee_imported()
        region = self._get_aoi(aoi)
        if start_date is None or end_date is None:
            default_start, default_end = date_range_kharif(year)
            start_date = start_date or default_start
            end_date = end_date or default_end

        collection = (
            ee.ImageCollection(SENTINEL2_COLLECTION)
            .filterBounds(region)
            .filterDate(start_date, end_date)
            .filter(ee.Filter.lte("CLOUDY_PIXEL_PERCENTAGE", cloud_pct_max))
        )

        if cloud_mask_method == "scl":
            collection = collection.map(mask_scl)
        elif cloud_mask_method == "s2cloudless":
            collection = collection.map(mask_s2cloudless)
        elif cloud_mask_method == "qa60":
            collection = collection.map(mask_qa60)
        elif cloud_mask_method is not None:
            raise ValueError(
                f"Unknown cloud_mask_method '{cloud_mask_method}'. "
                "Expected 'scl', 's2cloudless', 'qa60', or None."
            )

        logger.info(
            "Configured Sentinel-2 collection (%s) for %s to %s (mask=%s).",
            SENTINEL2_COLLECTION,
            start_date,
            end_date,
            cloud_mask_method,
        )
        return collection

    def fetch_sentinel1(
        self,
        aoi: Any = None,
        start_date: str | None = None,
        end_date: str | None = None,
        year: int = 2023,
        orbit_pass: str | None = "DESCENDING",
        polarisations: Sequence[str] | None = None,
    ) -> Any:
        """Fetch Sentinel-1 GRD IW SAR imagery for the AOI and date window.

        Args:
            aoi: Optional ``ee.Geometry`` (defaults to :meth:`define_aoi`).
            start_date: ISO start date (defaults to Kharif start for ``year``).
            end_date: ISO end date (defaults to Kharif end for ``year``).
            year: Kharif year used when ``start_date``/``end_date`` are omitted.
            orbit_pass: ``"ASCENDING"``, ``"DESCENDING"``, or ``None``.
            polarisations: Polarisation bands to select (defaults to
                ``SAR_POLARISATIONS`` from :mod:`src.config`).

        Returns:
            Filtered ``ee.ImageCollection`` of Sentinel-1 GRD backscatter (dB).
        """
        self._ensure_ee_imported()
        region = self._get_aoi(aoi)
        if start_date is None or end_date is None:
            default_start, default_end = date_range_kharif(year)
            start_date = start_date or default_start
            end_date = end_date or default_end

        pols = list(polarisations) if polarisations is not None else list(SAR_POLARISATIONS)
        collection = (
            ee.ImageCollection(SENTINEL1_COLLECTION)
            .filterBounds(region)
            .filterDate(start_date, end_date)
            .filter(ee.Filter.eq("instrumentMode", "IW"))
        )

        for pol in pols:
            collection = collection.filter(
                ee.Filter.listContains("transmitterReceiverPolarisation", pol)
            )
        if orbit_pass is not None:
            collection = collection.filter(
                ee.Filter.eq("orbitProperties_pass", orbit_pass)
            )

        collection = collection.select(pols)
        logger.info(
            "Configured Sentinel-1 collection (%s, %s, orbit=%s) for %s to %s.",
            SENTINEL1_COLLECTION,
            pols,
            orbit_pass,
            start_date,
            end_date,
        )
        return collection

    def fetch_weather(
        self,
        bounds: Mapping[str, float] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        year: int = 2023,
        grid_step: float = 0.5,
    ) -> pd.DataFrame:
        """Fetch daily agro-meteorological data for the AOI via NASA POWER.

        Args:
            bounds: Bounding-box dict (defaults to ``self.bounds``).
            start_date: ISO start date (defaults to Kharif start for ``year``).
            end_date: ISO end date (defaults to Kharif end for ``year``).
            year: Kharif year used when ``start_date``/``end_date`` are omitted.
            grid_step: Grid sampling step in degrees.

        Returns:
            ``pandas.DataFrame`` with daily weather variables and derived
            ``gdd`` and ``cumulative_rainfall_mm`` columns.
        """
        if start_date is None or end_date is None:
            default_start, default_end = date_range_kharif(year)
            start_date = start_date or default_start
            end_date = end_date or default_end

        bbox = dict(bounds) if bounds is not None else self.bounds
        df = self.weather_client.fetch_for_aoi(
            bounds=bbox,
            start_date=start_date,
            end_date=end_date,
            grid_step=grid_step,
        )
        if not df.empty and {"T2M_MIN", "T2M_MAX"}.issubset(df.columns):
            df["gdd"] = self.weather_client.compute_gdd(df["T2M_MIN"], df["T2M_MAX"])
        if not df.empty and "PRECTOTCORR" in df.columns:
            df["cumulative_rainfall_mm"] = df.groupby(["lat", "lon"])["PRECTOTCORR"].transform(
                self.weather_client.compute_cumulative_rainfall
            )
        return df

    def compute_indices(
        self,
        image_collection: Any,
        scale_factor: float = 1e-4,
    ) -> Any:
        """Compute NDVI, EVI, and NDWI bands for every image in a Sentinel-2 collection.

        Args:
            image_collection: Sentinel-2 ``ee.ImageCollection``.
            scale_factor: Multiplicative reflectance scale factor for Sentinel-2
                SR bands (default ``1e-4``).

        Returns:
            ``ee.ImageCollection`` with ``NDVI``, ``EVI``, and ``NDWI`` bands added.
        """
        self._ensure_ee_imported()
        blue_b = S2_BANDS["blue"]
        green_b = S2_BANDS["green"]
        red_b = S2_BANDS["red"]
        nir_b = S2_BANDS["nir"]

        def _add_indices(image: Any) -> Any:
            scaled = image.select([blue_b, green_b, red_b, nir_b]).multiply(scale_factor)
            blue = scaled.select(blue_b)
            green = scaled.select(green_b)
            red = scaled.select(red_b)
            nir = scaled.select(nir_b)

            ndvi = nir.subtract(red).divide(nir.add(red)).rename("NDVI")
            evi = scaled.expression(
                "2.5 * ((NIR - RED) / (NIR + 6.0 * RED - 7.5 * BLUE + 1.0))",
                {"NIR": nir, "RED": red, "BLUE": blue},
            ).rename("EVI")
            ndwi = green.subtract(nir).divide(green.add(nir)).rename("NDWI")

            return image.addBands([ndvi, evi, ndwi]).copyProperties(
                image, image.propertyNames()
            )

        logger.debug("Mapping NDVI, EVI, NDWI computation over ImageCollection.")
        return image_collection.map(_add_indices)

    def extract_parcel_timeseries(
        self,
        image_collection: Any,
        parcels: Any,
        bands: Sequence[str] | None = None,
        scale: int = TARGET_RESOLUTION_M,
        parcel_id_col: str = "parcel_id",
    ) -> pd.DataFrame:
        """Extract zonal mean time series for each parcel across an ImageCollection.

        Args:
            image_collection: ``ee.ImageCollection`` (e.g. output of
                :meth:`compute_indices`).
            parcels: Either an ``ee.FeatureCollection`` or a ``geopandas.GeoDataFrame``
                (or iterable of parcel rows/dicts).
            bands: Band names to extract (defaults to ``["NDVI", "EVI", "NDWI"]``).
            scale: Spatial reduction scale in metres (defaults to
                ``TARGET_RESOLUTION_M`` = 10 m).
            parcel_id_col: Column/property name identifying each parcel.

        Returns:
            ``pandas.DataFrame`` with columns ``date``, ``parcel_id_col``, and
            each requested band.
        """
        self._ensure_ee_imported()
        target_bands = list(bands) if bands is not None else ["NDVI", "EVI", "NDWI"]

        if isinstance(parcels, pd.DataFrame):
            ee_features = []
            for idx, row in parcels.iterrows():
                geom = parcel_to_ee_geometry(row)
                pid = row[parcel_id_col] if parcel_id_col in row else idx
                ee_features.append(ee.Feature(geom, {parcel_id_col: str(pid)}))
            parcel_fc = ee.FeatureCollection(ee_features)
        else:
            parcel_fc = parcels

        def _reduce_image(image: Any) -> Any:
            date_str = image.date().format("YYYY-MM-dd")
            reduced = image.select(target_bands).reduceRegions(
                collection=parcel_fc,
                reducer=ee.Reducer.mean(),
                scale=scale,
            )
            return reduced.map(lambda feat: feat.set("date", date_str))

        flattened = image_collection.map(_reduce_image).flatten()
        info = flattened.getInfo()
        rows = [feat.get("properties", {}) for feat in info.get("features", [])]
        df = pd.DataFrame(rows)
        if not df.empty and "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
            df = df.sort_values([parcel_id_col, "date"]).reset_index(drop=True)
        logger.info("Extracted %d parcel-date observations.", len(df))
        return df

    def export_to_drive(
        self,
        ee_object: Any,
        description: str,
        folder: str = "FasalDrishti",
        file_name_prefix: str | None = None,
        scale: int = TARGET_RESOLUTION_M,
        region: Any = None,
        file_format: str = "GeoTIFF",
    ) -> Any:
        """Start an asynchronous Earth Engine export task to Google Drive.

        Args:
            ee_object: ``ee.Image`` or ``ee.FeatureCollection`` to export.
            description: Human-readable Earth Engine task description.
            folder: Destination Google Drive folder name.
            file_name_prefix: Output filename prefix (defaults to ``description``).
            scale: Export pixel resolution in metres (for images).
            region: Optional ``ee.Geometry`` export region (for images).
            file_format: ``"GeoTIFF"`` for images or ``"CSV"``/``"GeoJSON"`` for tables.

        Returns:
            Started ``ee.batch.Task`` handle.
        """
        self._ensure_ee_imported()
        prefix = file_name_prefix or description

        if isinstance(ee_object, ee.FeatureCollection):
            task = ee.batch.Export.table.toDrive(
                collection=ee_object,
                description=description,
                folder=folder,
                fileNamePrefix=prefix,
                fileFormat=file_format if file_format != "GeoTIFF" else "CSV",
            )
        else:
            export_region = self._get_aoi(region)
            task = ee.batch.Export.image.toDrive(
                image=ee_object,
                description=description,
                folder=folder,
                fileNamePrefix=prefix,
                scale=scale,
                region=export_region,
                fileFormat=file_format,
                maxPixels=1e10,
            )

        task.start()
        logger.info("Started GEE Drive export task '%s' -> Drive/%s/%s", description, folder, prefix)
        return task

    def export_to_local(
        self,
        data: pd.DataFrame,
        output_path: Path | str | None = None,
        filename: str = "sehore_timeseries.parquet",
    ) -> Path:
        """Persist extracted tabular data locally to Parquet or CSV.

        Args:
            data: ``pandas.DataFrame`` to write.
            output_path: Full output file path. If ``None``, writes to
                ``PATHS.data_interim / filename``.
            filename: Default filename when ``output_path`` is ``None``.

        Returns:
            Resolved ``Path`` to the written file.
        """
        target = Path(output_path) if output_path is not None else PATHS.data_interim / filename
        target.parent.mkdir(parents=True, exist_ok=True)

        if target.suffix.lower() == ".csv":
            data.to_csv(target, index=False)
        else:
            data.to_parquet(target, index=False)

        logger.info("Exported %d rows locally to %s", len(data), target)
        return target

    def run_with_synthetic(
        self,
        data_dir: Path | str | None = None,
        pattern: str = "*.parquet",
    ) -> dict[str, pd.DataFrame]:
        """Fallback loader that reads pre-generated synthetic/interim Parquet files.

        Scans ``data/interim/*.parquet`` (or ``data_dir``) so downstream
        phenology, SAR, and anomaly modules can run without live GEE access.

        Args:
            data_dir: Directory to search (defaults to ``PATHS.data_interim``).
            pattern: Glob pattern for Parquet files (default ``"*.parquet"``).

        Returns:
            Dictionary mapping file stem to loaded ``pandas.DataFrame``.

        Raises:
            FileNotFoundError: If no matching Parquet files are found.
        """
        search_dir = Path(data_dir) if data_dir is not None else PATHS.data_interim
        parquet_files = sorted(search_dir.glob(pattern))

        if not parquet_files:
            raise FileNotFoundError(
                f"No synthetic/interim files matching '{pattern}' found in {search_dir}."
            )

        datasets: dict[str, pd.DataFrame] = {}
        for path in parquet_files:
            df = pd.read_parquet(path)
            datasets[path.stem] = df
            logger.info("Loaded synthetic dataset '%s' (%d rows) from %s", path.stem, len(df), path)

        return datasets
