"""
FasalDrishti WS3 — Crop Growth-Stage Classification & Stress Detection
=====================================================================

Classifies Kharif crop phenological growth stages from NDVI and days after
sowing (DAS), computes stage durations, detects stress periods against expected
seasonal curves, and visualises growth timelines.
"""

from __future__ import annotations

import logging
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

from src.config import RANDOM_SEED

logger = logging.getLogger(__name__)

DateLike = Union[str, date, datetime, pd.Timestamp]


class GrowthStageClassifier:
    """Rule-based and ML-assisted crop growth-stage classifier.

    Stages follow the standard Kharif soybean phenological progression:
    ``['pre_sowing', 'emergence', 'vegetative', 'flowering',
       'pod_formation', 'maturity', 'harvest']``.

    Parameters
    ----------
    random_state : int, default=RANDOM_SEED
        Random seed for the optional ML classifier.
    """

    STAGES: List[str] = [
        "pre_sowing",
        "emergence",
        "vegetative",
        "flowering",
        "pod_formation",
        "maturity",
        "harvest",
    ]

    STAGE_COLORS: Dict[str, str] = {
        "pre_sowing": "#8c510a",
        "emergence": "#bf812d",
        "vegetative": "#74c476",
        "flowering": "#238b45",
        "pod_formation": "#005a32",
        "maturity": "#feb24c",
        "harvest": "#f03b20",
    }

    def __init__(self, random_state: int = RANDOM_SEED) -> None:
        self.random_state = random_state
        self.ml_model: Optional[RandomForestClassifier] = None
        self.label_encoder = LabelEncoder()
        self.label_encoder.fit(self.STAGES)

    # ------------------------------------------------------------------
    # Stage classification
    # ------------------------------------------------------------------

    def classify_stage(
        self,
        ndvi_value: float,
        days_after_sowing: Union[int, float],
    ) -> str:
        """Classify a single observation into a crop growth stage.

        Uses agronomic rules combining days after sowing (DAS) and observed
        NDVI for Kharif crops (calibrated for ~100–115 day soybean cycles).

        Parameters
        ----------
        ndvi_value : float
            Observed NDVI value (typically in ``[-1, 1]``).
        days_after_sowing : int or float
            Days elapsed since sowing date (negative values indicate pre-sowing).

        Returns
        -------
        str
            One of :attr:`STAGES`.
        """
        das = float(days_after_sowing)
        ndvi = float(ndvi_value)

        if das < 0 or (das <= 3 and ndvi < 0.22):
            return "pre_sowing"
        if das <= 15 and ndvi < 0.35:
            return "emergence"
        if das <= 45:
            return "vegetative"
        if das <= 65:
            return "flowering"
        if das <= 85:
            return "pod_formation"
        if das <= 105 and ndvi >= 0.25:
            return "maturity"
        return "harvest"

    def fit_ml(
        self,
        features: Union[np.ndarray, pd.DataFrame],
        stages: Sequence[str],
        n_estimators: int = 150,
    ) -> RandomForestClassifier:
        """Fit a Random Forest classifier for ML-based growth-stage prediction.

        Parameters
        ----------
        features : np.ndarray or pd.DataFrame
            Feature matrix of shape ``(n_samples, n_features)``.
        stages : Sequence[str]
            Target growth-stage labels from :attr:`STAGES`.
        n_estimators : int, default=150
            Number of trees in the Random Forest.

        Returns
        -------
        RandomForestClassifier
            Fitted Random Forest model.
        """
        X = np.asarray(features, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        y_enc = self.label_encoder.transform(np.asarray(stages))

        self.ml_model = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=self.random_state,
            n_jobs=-1,
        )
        self.ml_model.fit(X, y_enc)
        logger.info("Fitted ML GrowthStageClassifier on %d samples.", X.shape[0])
        return self.ml_model

    def classify_stage_ml(
        self,
        features: Union[np.ndarray, pd.DataFrame, Sequence[float]],
    ) -> Union[str, List[str]]:
        """Predict growth stage(s) using the fitted ML classifier.

        Parameters
        ----------
        features : array-like or pd.DataFrame
            1D single-sample feature vector ``(n_features,)`` or 2D batch
            ``(n_samples, n_features)``.

        Returns
        -------
        str or list[str]
            Predicted stage name if a 1D vector was supplied, otherwise a list
            of predicted stage names.
        """
        if self.ml_model is None:
            raise RuntimeError(
                "ML stage classifier is not fitted. Call fit_ml(features, stages) first."
            )

        arr = np.asarray(features, dtype=np.float32)
        single_sample = arr.ndim == 1
        if single_sample:
            arr = arr.reshape(1, -1)

        pred_enc = self.ml_model.predict(arr)
        decoded = self.label_encoder.inverse_transform(pred_enc).tolist()
        return decoded[0] if single_sample else decoded

    # ------------------------------------------------------------------
    # Duration & Stress Analysis
    # ------------------------------------------------------------------

    def compute_stage_duration(
        self,
        stages_ts: Sequence[str],
        step_days: int = 1,
    ) -> Dict[str, int]:
        """Compute total duration (in days) spent in each growth stage.

        Parameters
        ----------
        stages_ts : Sequence[str]
            Ordered sequence of stage labels over the season.
        step_days : int, default=1
            Number of days represented by each observation step.

        Returns
        -------
        dict[str, int]
            Mapping from each stage in :attr:`STAGES` to its duration in days.
        """
        if step_days <= 0:
            raise ValueError("step_days must be a positive integer.")

        durations: Dict[str, int] = {stage: 0 for stage in self.STAGES}
        for stage in stages_ts:
            if stage not in durations:
                raise ValueError(f"Unknown growth stage {stage!r}. Expected one of {self.STAGES}.")
            durations[stage] += step_days
        return durations

    def detect_stress_periods(
        self,
        ndvi_ts: Union[np.ndarray, Sequence[float], pd.Series],
        expected_ndvi_ts: Union[np.ndarray, Sequence[float], pd.Series],
        threshold: float = -0.10,
        min_consecutive: int = 2,
    ) -> List[Dict[str, Any]]:
        """Detect periods where observed NDVI falls significantly below expected NDVI.

        Parameters
        ----------
        ndvi_ts : array-like
            Observed NDVI time-series.
        expected_ndvi_ts : array-like
            Expected (baseline/reference) NDVI time-series of matching length.
        threshold : float, default=-0.10
            NDVI deficit (``observed - expected``) at or below which stress is
            flagged.
        min_consecutive : int, default=2
            Minimum number of consecutive timesteps required to report a stress
            period.

        Returns
        -------
        list[dict[str, Any]]
            List of detected stress periods, each containing ``start_idx``,
            ``end_idx``, ``duration_steps``, ``min_anomaly``, ``mean_anomaly``,
            and ``severity`` (``'mild'``, ``'moderate'``, or ``'severe'``).
        """
        obs = np.asarray(ndvi_ts, dtype=np.float64)
        exp = np.asarray(expected_ndvi_ts, dtype=np.float64)
        if obs.shape != exp.shape:
            raise ValueError(
                f"ndvi_ts shape {obs.shape} must match expected_ndvi_ts shape {exp.shape}."
            )

        anomaly = obs - exp
        stressed = anomaly <= threshold

        periods: List[Dict[str, Any]] = []
        n = len(stressed)
        idx = 0
        while idx < n:
            if not stressed[idx]:
                idx += 1
                continue
            start = idx
            while idx < n and stressed[idx]:
                idx += 1
            end = idx - 1
            length = end - start + 1
            if length >= min_consecutive:
                seg = anomaly[start : end + 1]
                min_anom = float(np.min(seg))
                mean_anom = float(np.mean(seg))
                if min_anom <= -0.25:
                    severity = "severe"
                elif min_anom <= -0.15:
                    severity = "moderate"
                else:
                    severity = "mild"
                periods.append(
                    {
                        "start_idx": start,
                        "end_idx": end,
                        "duration_steps": length,
                        "min_anomaly": min_anom,
                        "mean_anomaly": mean_anom,
                        "severity": severity,
                    }
                )
        return periods

    # ------------------------------------------------------------------
    # Visualisation
    # ------------------------------------------------------------------

    def plot_growth_timeline(
        self,
        stages: Sequence[str],
        dates: Union[Sequence[DateLike], pd.DatetimeIndex, pd.Series],
        save_path: Optional[Union[str, Path]] = None,
    ) -> plt.Figure:
        """Plot a colour-coded crop growth-stage timeline.

        Parameters
        ----------
        stages : Sequence[str]
            Growth-stage labels corresponding to ``dates``.
        dates : array-like
            Observation dates.
        save_path : str, Path, or None, optional
            If provided, saves the figure to this path.

        Returns
        -------
        matplotlib.figure.Figure
            The generated matplotlib Figure.
        """
        d = pd.to_datetime(dates)
        if len(stages) != len(d):
            raise ValueError(
                f"stages length ({len(stages)}) must match dates length ({len(d)})."
            )

        stage_to_idx = {s: i for i, s in enumerate(self.STAGES)}
        y_vals = [stage_to_idx[s] for s in stages]
        colors = [self.STAGE_COLORS.get(s, "#636363") for s in stages]

        fig, ax = plt.subplots(figsize=(10.0, 4.5))
        ax.step(d, y_vals, where="post", color="#4d4d4d", linewidth=1.4, alpha=0.7, zorder=2)
        ax.scatter(d, y_vals, c=colors, s=48, edgecolors="white", linewidths=0.6, zorder=3)

        ax.set_yticks(range(len(self.STAGES)))
        ax.set_yticklabels([s.replace("_", " ").title() for s in self.STAGES])
        ax.set_ylim(-0.6, len(self.STAGES) - 0.4)
        ax.set_xlabel("Date")
        ax.set_ylabel("Growth Stage")
        ax.set_title("Crop Growth-Stage Timeline")
        ax.grid(True, axis="x", linestyle=":", alpha=0.5)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        fig.autofmt_xdate()
        fig.tight_layout()

        if save_path is not None:
            out_path = Path(save_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_path, dpi=150, bbox_inches="tight")
        return fig
