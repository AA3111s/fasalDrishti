"""NASA POWER agro-meteorological weather data client for FasalDrishti."""

from __future__ import annotations

import json
import logging
from typing import Any, Mapping, Sequence, Union
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd

from src.config import SEHORE_BOUNDS

try:
    import httpx
except ImportError:  # pragma: no cover - urllib fallback always available
    httpx = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

NumericSeries = Union[float, np.ndarray, pd.Series]

DEFAULT_POWER_PARAMS: list[str] = [
    "T2M_MIN",
    "T2M_MAX",
    "T2M",
    "PRECTOTCORR",
    "RH2M",
    "ALLSKY_SFC_SW_DWN",
]


class NASAPowerClient:
    """Client for fetching daily agro-meteorological data from NASA POWER.

    Uses the NASA POWER Daily Point API (``/api/temporal/daily/point``) with
    ``httpx`` when available and falls back to ``urllib.request``.
    """

    BASE_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
    FILL_VALUE = -999.0

    def __init__(
        self,
        community: str = "AG",
        timeout: float = 30.0,
    ) -> None:
        """Initialise the NASA POWER client.

        Args:
            community: NASA POWER user community (``"AG"`` for agroclimatology).
            timeout: HTTP request timeout in seconds.
        """
        self.community = community
        self.timeout = timeout

    @staticmethod
    def _format_date(date_str: str) -> str:
        """Convert ``YYYY-MM-DD`` (or ``YYYYMMDD``) to ``YYYYMMDD``."""
        return date_str.replace("-", "").strip()

    def _get_json(self, url: str, params: Mapping[str, str]) -> dict[str, Any]:
        """Execute a GET request and return the parsed JSON payload."""
        if httpx is not None:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.get(url, params=params)
                response.raise_for_status()
                return dict(response.json())

        full_url = f"{url}?{urlencode(params)}"
        try:
            with urlopen(full_url, timeout=self.timeout) as resp:  # noqa: S310
                return dict(json.loads(resp.read().decode("utf-8")))
        except (HTTPError, URLError) as exc:
            logger.error("NASA POWER request failed for %s: %s", full_url, exc)
            raise

    def fetch_daily(
        self,
        lat: float,
        lon: float,
        start_date: str,
        end_date: str,
        params: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        """Fetch daily meteorological variables for a single lat/lon point.

        Args:
            lat: Latitude in decimal degrees.
            lon: Longitude in decimal degrees.
            start_date: Start date (``YYYY-MM-DD`` or ``YYYYMMDD``).
            end_date: End date (``YYYY-MM-DD`` or ``YYYYMMDD``).
            params: NASA POWER parameter names. Defaults to
                ``DEFAULT_POWER_PARAMS``.

        Returns:
            ``pandas.DataFrame`` with a ``date`` column (``datetime64[ns]``),
            ``lat``, ``lon``, and one column per requested parameter. Fill
            values (``-999.0``) are converted to ``NaN``.
        """
        selected_params = list(params) if params is not None else list(DEFAULT_POWER_PARAMS)
        query = {
            "parameters": ",".join(selected_params),
            "community": self.community,
            "longitude": f"{lon:.4f}",
            "latitude": f"{lat:.4f}",
            "start": self._format_date(start_date),
            "end": self._format_date(end_date),
            "format": "JSON",
        }

        logger.info(
            "Fetching NASA POWER daily data for (%.4f, %.4f) from %s to %s",
            lat,
            lon,
            start_date,
            end_date,
        )
        payload = self._get_json(self.BASE_URL, query)
        param_dict = payload.get("properties", {}).get("parameter", {})

        if not param_dict:
            logger.warning("Empty parameter payload from NASA POWER for (%.4f, %.4f)", lat, lon)
            return pd.DataFrame(columns=["date", "lat", "lon", *selected_params])

        df = pd.DataFrame(param_dict)
        df.index = pd.to_datetime(df.index, format="%Y%m%d", errors="coerce")
        df.index.name = "date"
        df = df.reset_index().sort_values("date").reset_index(drop=True)
        df = df.replace(self.FILL_VALUE, np.nan)
        df["lat"] = lat
        df["lon"] = lon
        return df

    def fetch_for_aoi(
        self,
        bounds: Mapping[str, float] | None = None,
        start_date: str = "2023-06-01",
        end_date: str = "2023-11-30",
        grid_step: float = 0.5,
        params: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        """Fetch daily weather across a regular grid covering an AOI bounding box.

        Args:
            bounds: Mapping with ``min_lon``, ``max_lon``, ``min_lat``, ``max_lat``.
                Defaults to ``SEHORE_BOUNDS`` from :mod:`src.config`.
            start_date: Start date (``YYYY-MM-DD``).
            end_date: End date (``YYYY-MM-DD``).
            grid_step: Sampling step in degrees (NASA POWER resolution is ~0.5 deg).
            params: Optional list of NASA POWER parameters.

        Returns:
            Combined ``pandas.DataFrame`` across all sampled grid points.
        """
        bbox = dict(bounds) if bounds is not None else dict(SEHORE_BOUNDS)
        lats = np.arange(bbox["min_lat"], bbox["max_lat"] + grid_step * 0.5, grid_step)
        lons = np.arange(bbox["min_lon"], bbox["max_lon"] + grid_step * 0.5, grid_step)

        if lats.size == 0:
            lats = np.array([(bbox["min_lat"] + bbox["max_lat"]) / 2.0])
        if lons.size == 0:
            lons = np.array([(bbox["min_lon"] + bbox["max_lon"]) / 2.0])

        frames: list[pd.DataFrame] = []
        for lat in lats:
            for lon in lons:
                df_pt = self.fetch_daily(
                    lat=float(lat),
                    lon=float(lon),
                    start_date=start_date,
                    end_date=end_date,
                    params=params,
                )
                frames.append(df_pt)

        if not frames:
            return pd.DataFrame()

        combined = pd.concat(frames, ignore_index=True)
        logger.info(
            "Fetched %d total weather rows across %d grid points.",
            len(combined),
            len(frames),
        )
        return combined

    @staticmethod
    def compute_gdd(
        tmin: NumericSeries,
        tmax: NumericSeries,
        base_temp: float = 10.0,
        upper_temp: float | None = 30.0,
    ) -> NumericSeries:
        """Compute daily Growing Degree Days (GDD).

        Uses ``max(((tmin_c + tmax_c) / 2) - base_temp, 0)``, optionally
        clamping ``tmax`` at ``upper_temp`` (standard for Kharif crops such as
        soybean and maize).

        Args:
            tmin: Daily minimum temperature(s) in °C.
            tmax: Daily maximum temperature(s) in °C.
            base_temp: Base developmental threshold in °C (default ``10.0``).
            upper_temp: Optional upper temperature cap in °C (default ``30.0``).

        Returns:
            GDD values matching the input container type.
        """
        is_series = isinstance(tmin, pd.Series) or isinstance(tmax, pd.Series)
        index = tmin.index if isinstance(tmin, pd.Series) else (
            tmax.index if isinstance(tmax, pd.Series) else None
        )

        tmin_arr = np.asarray(tmin, dtype=float)
        tmax_arr = np.asarray(tmax, dtype=float)

        if upper_temp is not None:
            tmax_adj = np.minimum(tmax_arr, upper_temp)
            tmin_adj = np.minimum(tmin_arr, upper_temp)
        else:
            tmax_adj = tmax_arr
            tmin_adj = tmin_arr

        tmean = (tmin_adj + tmax_adj) / 2.0
        gdd = np.maximum(tmean - base_temp, 0.0)
        gdd = np.where(np.isnan(tmin_arr) | np.isnan(tmax_arr), np.nan, gdd)

        if is_series:
            return pd.Series(gdd, index=index, name="gdd")
        if np.ndim(tmin) == 0 and np.ndim(tmax) == 0:
            return float(gdd)
        return gdd

    @staticmethod
    def compute_cumulative_rainfall(
        daily_rainfall: Union[np.ndarray, pd.Series, Sequence[float]],
    ) -> Union[np.ndarray, pd.Series]:
        """Compute cumulative rainfall (mm) over a daily precipitation series.

        Missing daily values (``NaN``) are treated as ``0.0`` during summation,
        while preserving ``NaN`` positions in the output if the entire prefix is
        missing.

        Args:
            daily_rainfall: Sequence, array, or ``pandas.Series`` of daily
                rainfall values (mm/day).

        Returns:
            Cumulative rainfall matching the input type (``pd.Series`` or
            ``np.ndarray``).
        """
        if isinstance(daily_rainfall, pd.Series):
            filled = daily_rainfall.fillna(0.0).clip(lower=0.0)
            cum = filled.cumsum()
            cum.name = "cumulative_rainfall_mm"
            return cum

        arr = np.asarray(daily_rainfall, dtype=float)
        clean = np.where(np.isfinite(arr), np.maximum(arr, 0.0), 0.0)
        return np.cumsum(clean)
