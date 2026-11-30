"""
FasalDrishti WS5 — Crop Loss & Anomaly Detection
=================================================

Detects vegetation anomalies from Sentinel-2 NDVI trajectories, classifies
probable loss causes using multi-sensor fusion (NDVI, Sentinel-1 SAR, rainfall,
and elevation), estimates yield-loss severity, provides early-warning alerts,
and evaluates detection timeliness against official assessments.
"""

from __future__ import annotations

import json
import logging
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

LossCause = Literal["drought", "waterlogging", "pest_disease", "normal"]
SeverityCategory = Literal["none", "mild", "moderate", "severe", "catastrophic"]
WarningLevel = Literal["none", "watch", "warning", "critical"]

ArrayLike = Union[Sequence[float], np.ndarray, pd.Series]
DateLike = Union[str, date, datetime, pd.Timestamp]


def _to_1d_float_array(values: ArrayLike, name: str = "series") -> np.ndarray:
    """Convert an array-like input to a 1-D float64 NumPy array."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-dimensional, got shape {arr.shape}.")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty.")
    return arr


def _parse_date(value: DateLike) -> pd.Timestamp:
    """Parse a date-like value into a timezone-naive ``pd.Timestamp``."""
    ts = pd.Timestamp(value)
    if pd.isna(ts):
        raise ValueError(f"Invalid date value: {value!r}")
    if ts.tzinfo is not None:
        ts = ts.tz_localize(None)
    return ts.normalize()


class CropLossDetector:
    """Multi-sensor crop anomaly and yield-loss detector for Kharif crops.

    Parameters
    ----------
    min_std : float, default=0.02
        Minimum standard deviation floor used when computing z-scores to prevent
        division by near-zero variance in flat baseline periods.
    """

    def __init__(self, min_std: float = 0.02) -> None:
        if min_std <= 0:
            raise ValueError("min_std must be strictly positive.")
        self.min_std = float(min_std)

    def compute_expected_trajectory(
        self,
        historical_ndvi_ts: Union[np.ndarray, pd.DataFrame, Sequence[ArrayLike]],
        dates: Sequence[DateLike],
    ) -> Dict[str, Any]:
        """Compute expected seasonal NDVI trajectory from historical observations.

        Parameters
        ----------
        historical_ndvi_ts : array-like or pd.DataFrame
            2-D matrix of historical NDVI time-series with shape
            ``(n_seasons, n_dates)`` (or a DataFrame whose columns correspond to
            ``dates``).
        dates : Sequence[DateLike]
            Ordered sequence of observation dates matching the time axis.

        Returns
        -------
        Dict[str, Any]
            Dictionary containing:
            - ``dates``: list of ISO date strings
            - ``mean``: expected mean NDVI trajectory (1-D ``np.ndarray``)
            - ``median``: expected median NDVI trajectory (1-D ``np.ndarray``)
            - ``std``: standard deviation per time step (floored by ``min_std``)
            - ``q25`` / ``q75``: 25th and 75th percentile trajectories
            - ``n_seasons``: number of historical series aggregated
        """
        if isinstance(historical_ndvi_ts, pd.DataFrame):
            matrix = historical_ndvi_ts.to_numpy(dtype=np.float64)
        else:
            matrix = np.asarray(historical_ndvi_ts, dtype=np.float64)

        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)
        if matrix.ndim != 2:
            raise ValueError(
                f"historical_ndvi_ts must be 2-D (n_seasons, n_dates), got shape {matrix.shape}."
            )
        if matrix.shape[0] == 0 or matrix.shape[1] == 0:
            raise ValueError("historical_ndvi_ts must not be empty.")
        if len(dates) != matrix.shape[1]:
            raise ValueError(
                f"Length of dates ({len(dates)}) must match time axis ({matrix.shape[1]})."
            )

        parsed_dates = [_parse_date(d).strftime("%Y-%m-%d") for d in dates]

        mean_ts = np.nanmean(matrix, axis=0)
        median_ts = np.nanmedian(matrix, axis=0)
        raw_std = np.nanstd(matrix, axis=0, ddof=1 if matrix.shape[0] > 1 else 0)
        std_ts = np.maximum(np.where(np.isnan(raw_std), self.min_std, raw_std), self.min_std)
        q25_ts = np.nanpercentile(matrix, 25, axis=0)
        q75_ts = np.nanpercentile(matrix, 75, axis=0)

        return {
            "dates": parsed_dates,
            "mean": mean_ts,
            "median": median_ts,
            "std": std_ts,
            "q25": q25_ts,
            "q75": q75_ts,
            "n_seasons": int(matrix.shape[0]),
        }

    def _unpack_expected(
        self,
        expected_ndvi_ts: Union[ArrayLike, Dict[str, Any]],
        actual_len: int,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Extract expected mean and optional std arrays from array or trajectory dict."""
        if isinstance(expected_ndvi_ts, dict):
            if "mean" not in expected_ndvi_ts:
                raise ValueError("expected_ndvi_ts dict must contain a 'mean' key.")
            exp_mean = _to_1d_float_array(expected_ndvi_ts["mean"], "expected_ndvi_ts['mean']")
            exp_std = (
                _to_1d_float_array(expected_ndvi_ts["std"], "expected_ndvi_ts['std']")
                if "std" in expected_ndvi_ts and expected_ndvi_ts["std"] is not None
                else None
            )
        else:
            exp_mean = _to_1d_float_array(expected_ndvi_ts, "expected_ndvi_ts")
            exp_std = None

        if exp_mean.size != actual_len:
            raise ValueError(
                f"Length mismatch: actual ({actual_len}) vs expected ({exp_mean.size})."
            )
        if exp_std is not None and exp_std.size != actual_len:
            raise ValueError(
                f"Length mismatch: actual ({actual_len}) vs expected std ({exp_std.size})."
            )
        return exp_mean, exp_std

    def detect_anomaly(
        self,
        actual_ndvi_ts: ArrayLike,
        expected_ndvi_ts: Union[ArrayLike, Dict[str, Any]],
        threshold: float = 2.0,
    ) -> Dict[str, Any]:
        """Detect NDVI anomalies relative to an expected seasonal trajectory.

        Negative z-scores below ``-threshold`` indicate crop stress or canopy loss.

        Parameters
        ----------
        actual_ndvi_ts : array-like
            Observed NDVI time-series for the target parcel/village.
        expected_ndvi_ts : array-like or dict
            Expected NDVI values (1-D array-like) or the trajectory dictionary
            returned by :meth:`compute_expected_trajectory`.
        threshold : float, default=2.0
            Absolute z-score threshold for flagging anomalies.

        Returns
        -------
        Dict[str, Any]
            Anomaly detection results including ``z_scores``, ``anomaly_mask``,
            ``negative_anomaly_mask``, ``anomaly_indices``, ``anomaly_detected``,
            ``min_z_score``, ``max_abs_z_score``, ``mean_deviation``,
            ``affected_fraction``, and ``onset_index``.
        """
        if threshold <= 0:
            raise ValueError("threshold must be strictly positive.")

        actual = _to_1d_float_array(actual_ndvi_ts, "actual_ndvi_ts")
        exp_mean, exp_std = self._unpack_expected(expected_ndvi_ts, actual.size)

        residuals = actual - exp_mean
        if exp_std is None:
            valid_res = residuals[~np.isnan(residuals)]
            fallback_std = float(np.std(valid_res)) if valid_res.size > 1 else self.min_std
            denom = np.full_like(actual, max(fallback_std, self.min_std), dtype=np.float64)
        else:
            denom = np.maximum(exp_std, self.min_std)

        z_scores = residuals / denom
        neg_mask = z_scores < -threshold
        any_mask = np.abs(z_scores) > threshold

        anomaly_indices = np.where(neg_mask)[0].tolist()
        all_anomaly_indices = np.where(any_mask)[0].tolist()
        valid_z = z_scores[~np.isnan(z_scores)]

        return {
            "z_scores": z_scores,
            "anomaly_mask": any_mask,
            "negative_anomaly_mask": neg_mask,
            "anomaly_indices": anomaly_indices,
            "all_anomaly_indices": all_anomaly_indices,
            "anomaly_detected": bool(np.any(neg_mask)),
            "min_z_score": float(np.min(valid_z)) if valid_z.size else 0.0,
            "max_abs_z_score": float(np.max(np.abs(valid_z))) if valid_z.size else 0.0,
            "mean_deviation": float(np.nanmean(residuals)),
            "affected_fraction": float(np.mean(neg_mask)),
            "onset_index": int(anomaly_indices[0]) if anomaly_indices else None,
        }

    def classify_loss_cause(
        self,
        ndvi_ts: ArrayLike,
        sar_ts: Union[ArrayLike, Dict[str, ArrayLike]],
        rainfall_ts: ArrayLike,
        elevation: Optional[float] = None,
    ) -> LossCause:
        """Classify the probable cause of crop loss from multi-sensor time-series.

        Uses biophysical heuristics combining optical canopy vigour (NDVI),
        Sentinel-1 SAR backscatter (sensitive to standing water and canopy
        moisture), cumulative/peak rainfall, and terrain elevation:

        - ``'normal'``: No substantial NDVI decline or stress signature.
        - ``'waterlogging'``: NDVI drop paired with heavy rainfall and depressed
          SAR backscatter (specular reflection over inundated fields), amplified
          at low elevation.
        - ``'drought'``: NDVI drop paired with rainfall deficit / prolonged dry
          conditions.
        - ``'pest_disease'``: Sharp or sustained NDVI decline occurring under
          adequate rainfall and without waterlogging SAR signatures.

        Parameters
        ----------
        ndvi_ts : array-like
            Observed NDVI time-series (expected range roughly [-0.2, 1.0]).
        sar_ts : array-like or dict
            Sentinel-1 SAR backscatter time-series (typically VV in dB, or a
            dict containing ``'VV'`` / ``'VH'``).
        rainfall_ts : array-like
            Rainfall time-series (mm per observation period).
        elevation : float, optional
            Mean parcel/village elevation in metres above sea level.

        Returns
        -------
        Literal['drought', 'waterlogging', 'pest_disease', 'normal']
            Classified loss cause.
        """
        ndvi = _to_1d_float_array(ndvi_ts, "ndvi_ts")
        rain = _to_1d_float_array(rainfall_ts, "rainfall_ts")
        if isinstance(sar_ts, dict):
            sar_key = "VV" if "VV" in sar_ts else next(iter(sar_ts))
            sar = _to_1d_float_array(sar_ts[sar_key], f"sar_ts[{sar_key!r}]")
        else:
            sar = _to_1d_float_array(sar_ts, "sar_ts")

        if not (ndvi.size == sar.size == rain.size):
            raise ValueError(
                f"Time-series lengths must match: ndvi={ndvi.size}, sar={sar.size}, "
                f"rainfall={rain.size}."
            )

        valid_ndvi = ndvi[~np.isnan(ndvi)]
        if valid_ndvi.size == 0:
            return "normal"

        peak_ndvi = float(np.max(valid_ndvi))
        mean_ndvi = float(np.mean(valid_ndvi))

        # Detect mid-season drop or generally depressed canopy
        if valid_ndvi.size >= 3:
            peak_idx = int(np.nanargmax(ndvi))
            post_peak = ndvi[peak_idx:]
            post_min = float(np.nanmin(post_peak)) if post_peak.size > 0 else peak_ndvi
            ndvi_drop = peak_ndvi - post_min
        else:
            ndvi_drop = 0.0

        has_stress = (mean_ndvi < 0.42) or (ndvi_drop > 0.18) or (peak_ndvi < 0.45)
        if not has_stress:
            return "normal"

        total_rain = float(np.nansum(rain))
        mean_rain = float(np.nanmean(rain))
        max_rain = float(np.nanmax(rain))
        dry_fraction = float(np.mean(rain < 2.0))

        mean_sar = float(np.nanmean(sar))
        min_sar = float(np.nanmin(sar))
        sar_drop = float(np.nanmax(sar) - min_sar)

        # Low-lying terrain (< 450 m in Sehore basin) increases waterlogging propensity
        low_elevation = elevation is not None and elevation < 450.0

        # Waterlogging: heavy rainfall + low/dropped SAR backscatter (specular water)
        waterlogging_rain = (max_rain >= 80.0) or (mean_rain >= 25.0) or (total_rain >= 450.0)
        waterlogging_sar = (min_sar <= -15.0) or (mean_sar <= -13.5) or (sar_drop >= 4.0)
        if waterlogging_rain and (waterlogging_sar or (low_elevation and max_rain >= 60.0)):
            return "waterlogging"

        # Drought: low cumulative/mean rainfall or extended dry spell
        if (mean_rain < 5.0) or (dry_fraction >= 0.75 and total_rain < 180.0):
            return "drought"

        # Otherwise, NDVI stress without water deficit or inundation -> pest/disease
        return "pest_disease"

    def estimate_loss_severity(
        self,
        actual_yield: float,
        expected_yield: float,
    ) -> Dict[str, Any]:
        """Estimate yield-loss magnitude and agronomic severity tier.

        Parameters
        ----------
        actual_yield : float
            Observed or predicted yield (tonnes/ha).
        expected_yield : float
            Baseline / expected yield (tonnes/ha). Must be > 0.

        Returns
        -------
        Dict[str, Any]
            Dictionary containing ``actual_yield``, ``expected_yield``,
            ``yield_deficit``, ``loss_percentage``, ``severity_category``,
            and ``is_loss``.
        """
        if expected_yield <= 0:
            raise ValueError("expected_yield must be strictly positive.")

        deficit = max(0.0, float(expected_yield) - float(actual_yield))
        loss_pct = (deficit / float(expected_yield)) * 100.0

        if loss_pct < 5.0:
            category: SeverityCategory = "none"
        elif loss_pct < 15.0:
            category = "mild"
        elif loss_pct < 33.0:
            category = "moderate"
        elif loss_pct < 50.0:
            category = "severe"
        else:
            category = "catastrophic"

        return {
            "actual_yield": float(actual_yield),
            "expected_yield": float(expected_yield),
            "yield_deficit": round(deficit, 4),
            "loss_percentage": round(loss_pct, 2),
            "severity_category": category,
            "is_loss": loss_pct >= 5.0,
        }

    def detect_early_warning(
        self,
        partial_season_ts: ArrayLike,
        expected_ts: Union[ArrayLike, Dict[str, Any]],
        threshold: float = 1.8,
    ) -> Dict[str, Any]:
        """Trigger early-warning alerts from an in-progress seasonal NDVI series.

        Compares the available ``partial_season_ts`` prefix against the
        corresponding window of ``expected_ts`` using a sensitive threshold and
        consecutive-anomaly persistence check.

        Parameters
        ----------
        partial_season_ts : array-like
            In-season NDVI observations collected so far.
        expected_ts : array-like or dict
            Full-season expected NDVI array or trajectory dictionary.
        threshold : float, default=1.8
            Negative z-score threshold for raising an early warning.

        Returns
        -------
        Dict[str, Any]
            Dictionary with ``warning_triggered``, ``warning_level``,
            ``trigger_index``, ``consecutive_anomalies``, ``min_z_score``,
            ``z_scores``, and ``trend_slope``.
        """
        if threshold <= 0:
            raise ValueError("threshold must be strictly positive.")

        partial = _to_1d_float_array(partial_season_ts, "partial_season_ts")
        n = partial.size

        if isinstance(expected_ts, dict):
            if "mean" not in expected_ts:
                raise ValueError("expected_ts dict must contain a 'mean' key.")
            full_mean = _to_1d_float_array(expected_ts["mean"], "expected_ts['mean']")
            full_std = (
                _to_1d_float_array(expected_ts["std"], "expected_ts['std']")
                if "std" in expected_ts and expected_ts["std"] is not None
                else None
            )
        else:
            full_mean = _to_1d_float_array(expected_ts, "expected_ts")
            full_std = None

        if full_mean.size < n:
            raise ValueError(
                f"partial_season_ts length ({n}) exceeds expected_ts length ({full_mean.size})."
            )

        sliced_expected: Union[np.ndarray, Dict[str, Any]]
        if full_std is not None:
            sliced_expected = {"mean": full_mean[:n], "std": full_std[:n]}
        else:
            sliced_expected = full_mean[:n]

        anomaly_res = self.detect_anomaly(partial, sliced_expected, threshold=threshold)
        neg_mask: np.ndarray = anomaly_res["negative_anomaly_mask"]
        z_scores: np.ndarray = anomaly_res["z_scores"]

        # Longest consecutive run of negative anomalies
        max_run = 0
        current_run = 0
        for flag in neg_mask:
            if flag:
                current_run += 1
                max_run = max(max_run, current_run)
            else:
                current_run = 0

        # Recent trend slope (last up to 4 observations)
        tail = partial[-min(4, n):]
        if tail.size >= 2 and not np.any(np.isnan(tail)):
            x = np.arange(tail.size, dtype=np.float64)
            trend_slope = float(np.polyfit(x, tail, 1)[0])
        else:
            trend_slope = 0.0

        min_z = anomaly_res["min_z_score"]
        if max_run >= 3 or min_z < -(threshold + 1.0):
            level: WarningLevel = "critical"
        elif max_run >= 2 or (bool(np.any(neg_mask)) and trend_slope < -0.02):
            level = "warning"
        elif bool(np.any(neg_mask)):
            level = "watch"
        else:
            level = "none"

        return {
            "warning_triggered": level != "none",
            "warning_level": level,
            "trigger_index": anomaly_res["onset_index"],
            "consecutive_anomalies": int(max_run),
            "min_z_score": float(min_z),
            "z_scores": z_scores,
            "trend_slope": round(trend_slope, 5),
        }

    def timeliness_analysis(
        self,
        detection_date: DateLike,
        official_assessment_date: DateLike,
    ) -> Dict[str, Any]:
        """Evaluate detection lead time relative to official government assessment.

        Parameters
        ----------
        detection_date : DateLike
            Date when satellite anomaly / early warning was triggered.
        official_assessment_date : DateLike
            Date of official crop-cutting experiment or loss assessment.

        Returns
        -------
        Dict[str, Any]
            Dictionary containing ``detection_date``, ``official_assessment_date``,
            ``lead_time_days``, ``lead_time_weeks``, ``detected_earlier``,
            and ``timeliness_category``.
        """
        det_ts = _parse_date(detection_date)
        off_ts = _parse_date(official_assessment_date)
        lead_days = int((off_ts - det_ts).days)

        if lead_days > 14:
            category = "early"
        elif lead_days >= 0:
            category = "timely"
        else:
            category = "delayed"

        return {
            "detection_date": det_ts.strftime("%Y-%m-%d"),
            "official_assessment_date": off_ts.strftime("%Y-%m-%d"),
            "lead_time_days": lead_days,
            "lead_time_weeks": round(lead_days / 7.0, 2),
            "detected_earlier": lead_days > 0,
            "timeliness_category": category,
        }

    def generate_loss_report(
        self,
        village_id: str,
        season: str,
        actual_ndvi_ts: Optional[ArrayLike] = None,
        expected_ndvi_ts: Optional[Union[ArrayLike, Dict[str, Any]]] = None,
        sar_ts: Optional[Union[ArrayLike, Dict[str, ArrayLike]]] = None,
        rainfall_ts: Optional[ArrayLike] = None,
        elevation: Optional[float] = None,
        actual_yield: Optional[float] = None,
        expected_yield: Optional[float] = None,
        detection_date: Optional[DateLike] = None,
        official_assessment_date: Optional[DateLike] = None,
        threshold: float = 2.0,
        output_path: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """Generate a consolidated crop-loss diagnostic report for a village.

        Parameters
        ----------
        village_id : str
            Identifier or name of the village / parcel cluster.
        season : str
            Season label (e.g., ``'Kharif 2023'``).
        actual_ndvi_ts : array-like, optional
            Observed NDVI series.
        expected_ndvi_ts : array-like or dict, optional
            Expected baseline NDVI series or trajectory dict.
        sar_ts : array-like or dict, optional
            Sentinel-1 SAR backscatter series.
        rainfall_ts : array-like, optional
            Rainfall series (mm).
        elevation : float, optional
            Elevation in metres.
        actual_yield : float, optional
            Observed/predicted yield (tonnes/ha).
        expected_yield : float, optional
            Expected baseline yield (tonnes/ha).
        detection_date : DateLike, optional
            Date of satellite anomaly detection.
        official_assessment_date : DateLike, optional
            Date of official assessment.
        threshold : float, default=2.0
            Z-score threshold for anomaly detection.
        output_path : str or Path, optional
            If provided, writes the report as JSON to this path.

        Returns
        -------
        Dict[str, Any]
            Structured loss report containing anomaly, cause, severity,
            timeliness, and actionable summary fields.
        """
        report: Dict[str, Any] = {
            "village_id": village_id,
            "season": season,
            "generated_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
            "anomaly": None,
            "loss_cause": "normal",
            "severity": None,
            "timeliness": None,
        }

        if actual_ndvi_ts is not None and expected_ndvi_ts is not None:
            anomaly_res = self.detect_anomaly(
                actual_ndvi_ts, expected_ndvi_ts, threshold=threshold
            )
            # Convert ndarray fields for clean JSON serialisation
            report["anomaly"] = {
                "anomaly_detected": anomaly_res["anomaly_detected"],
                "anomaly_indices": anomaly_res["anomaly_indices"],
                "min_z_score": round(anomaly_res["min_z_score"], 4),
                "mean_deviation": round(anomaly_res["mean_deviation"], 4),
                "affected_fraction": round(anomaly_res["affected_fraction"], 4),
                "onset_index": anomaly_res["onset_index"],
            }

        if actual_ndvi_ts is not None and sar_ts is not None and rainfall_ts is not None:
            report["loss_cause"] = self.classify_loss_cause(
                actual_ndvi_ts, sar_ts, rainfall_ts, elevation=elevation
            )

        if actual_yield is not None and expected_yield is not None:
            report["severity"] = self.estimate_loss_severity(actual_yield, expected_yield)

        if detection_date is not None and official_assessment_date is not None:
            report["timeliness"] = self.timeliness_analysis(
                detection_date, official_assessment_date
            )

        report["summary"] = self._build_summary(report)

        if output_path is not None:
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(report, indent=2), encoding="utf-8")
            logger.info("Saved loss report to %s", out)

        return report

    @staticmethod
    def _build_summary(report: Dict[str, Any]) -> str:
        """Construct a human-readable one-line summary for a loss report."""
        parts = [f"Village {report['village_id']} ({report['season']}):"]
        cause = report.get("loss_cause", "normal")
        parts.append(f"cause={cause}")
        if report.get("severity"):
            sev = report["severity"]
            parts.append(
                f"severity={sev['severity_category']} ({sev['loss_percentage']:.1f}% loss)"
            )
        if report.get("timeliness"):
            tim = report["timeliness"]
            parts.append(f"lead_time={tim['lead_time_days']}d ({tim['timeliness_category']})")
        return " | ".join(parts)
