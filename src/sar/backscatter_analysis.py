"""FasalDrishti WS2 — SAR Backscatter vs. Optical NDVI Analysis.

Provides the :class:`BackscatterAnalyzer` class for evaluating statistical
relationships, phenological stage-wise correlation profiles, temporal lag
cross-correlations, scatter visualizations, and summary reports between
Sentinel-1 SAR backscatter and Sentinel-2 NDVI.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from scipy import stats as _scipy_stats

    _SCIPY_AVAILABLE = True
except ImportError:  # pragma: no cover - optional fallback when scipy is absent
    _scipy_stats = None
    _SCIPY_AVAILABLE = False

logger = logging.getLogger(__name__)

SeriesLike = Union[np.ndarray, pd.Series, Sequence[float]]

DEFAULT_KHARIF_STAGES: List[str] = [
    "sowing_emergence",
    "vegetative",
    "flowering_pod",
    "maturity_senescence",
]


# ---------------------------------------------------------------------------
# Statistical helpers
# ---------------------------------------------------------------------------


def _align_valid_pairs(sar_ts: SeriesLike, ndvi_ts: SeriesLike) -> Tuple[np.ndarray, np.ndarray]:
    """Convert inputs to aligned 1D float64 arrays with pairwise NaNs removed."""
    if isinstance(sar_ts, pd.Series) and isinstance(ndvi_ts, pd.Series):
        aligned_sar, aligned_ndvi = sar_ts.align(ndvi_ts, join="inner")
        x = aligned_sar.to_numpy(dtype=np.float64)
        y = aligned_ndvi.to_numpy(dtype=np.float64)
    else:
        x = np.asarray(sar_ts, dtype=np.float64).ravel()
        y = np.asarray(ndvi_ts, dtype=np.float64).ravel()
        if x.shape != y.shape:
            raise ValueError(
                f"sar_ts and ndvi_ts must have the same length, got {x.shape[0]} and {y.shape[0]}"
            )

    mask = np.isfinite(x) & np.isfinite(y)
    return x[mask], y[mask]


def _approx_two_sided_p_from_r(r: float, n: int) -> float:
    """Approximate two-sided p-value for Pearson/Spearman correlation."""
    if n <= 2:
        return float("nan")
    if abs(r) >= 1.0:
        return 0.0
    t_stat = abs(r) * math.sqrt((n - 2) / max(1.0 - r * r, 1e-15))
    # Normal approximation for df > 30; reasonable fallback when scipy is unavailable
    z = t_stat * math.sqrt(1.0 - 1.0 / (4.0 * max(n - 2, 1)))
    return float(math.erfc(z / math.sqrt(2.0)))


def _pearson(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Compute Pearson correlation coefficient and two-sided p-value."""
    n = x.size
    if n < 2 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan"), float("nan")
    if _SCIPY_AVAILABLE and _scipy_stats is not None:
        r, p = _scipy_stats.pearsonr(x, y)
        return float(r), float(p)
    r = float(np.corrcoef(x, y)[0, 1])
    return r, _approx_two_sided_p_from_r(r, n)


def _spearman(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Compute Spearman rank correlation coefficient and two-sided p-value."""
    n = x.size
    if n < 2 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan"), float("nan")
    if _SCIPY_AVAILABLE and _scipy_stats is not None:
        rho, p = _scipy_stats.spearmanr(x, y)
        return float(rho), float(p)
    rx = pd.Series(x).rank(method="average").to_numpy(dtype=np.float64)
    ry = pd.Series(y).rank(method="average").to_numpy(dtype=np.float64)
    rho = float(np.corrcoef(rx, ry)[0, 1])
    return rho, _approx_two_sided_p_from_r(rho, n)


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Render a DataFrame as a Markdown table without requiring tabulate."""
    try:
        return df.to_markdown(index=False)
    except ImportError:
        headers = [str(c) for c in df.columns]
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        for row in df.itertuples(index=False, name=None):
            formatted = [f"{v:.4f}" if isinstance(v, float) else str(v) for v in row]
            lines.append("| " + " | ".join(formatted) + " |")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# BackscatterAnalyzer
# ---------------------------------------------------------------------------


class BackscatterAnalyzer:
    """Analyze relationships between Sentinel-1 SAR backscatter and NDVI."""

    def __init__(self, random_state: int = 42) -> None:
        """Initialize the analyzer.

        Parameters
        ----------
        random_state : int, default=42
            Random seed for any reproducible sampling or plotting defaults.
        """
        self.random_state = random_state

    def correlate_with_ndvi(
        self,
        sar_ts: SeriesLike,
        ndvi_ts: SeriesLike,
    ) -> Dict[str, float]:
        """Compute correlation and error metrics between SAR and NDVI series.

        Parameters
        ----------
        sar_ts : np.ndarray, pd.Series, or Sequence[float]
            SAR backscatter or index time-series.
        ndvi_ts : np.ndarray, pd.Series, or Sequence[float]
            Optical NDVI time-series.

        Returns
        -------
        dict of str to float
            Dictionary with ``pearson_r``, ``p_value``, ``spearman_rho``,
            ``spearman_p_value``, ``r_squared``, ``rmse``, and ``n_samples``.
        """
        x, y = _align_valid_pairs(sar_ts, ndvi_ts)
        n = int(x.size)
        if n < 2:
            logger.warning("Insufficient valid pairs (n=%d) for correlation", n)
            return {
                "pearson_r": float("nan"),
                "p_value": float("nan"),
                "spearman_rho": float("nan"),
                "spearman_p_value": float("nan"),
                "r_squared": float("nan"),
                "rmse": float("nan"),
                "n_samples": float(n),
            }

        pearson_r, p_val = _pearson(x, y)
        spearman_rho, spearman_p = _spearman(x, y)
        r_squared = float(pearson_r ** 2) if np.isfinite(pearson_r) else float("nan")
        rmse = float(np.sqrt(np.mean((x - y) ** 2)))

        logger.debug(
            "Correlation (n=%d): pearson_r=%.4f (p=%.3e), spearman_rho=%.4f",
            n,
            pearson_r,
            p_val,
            spearman_rho,
        )
        return {
            "pearson_r": pearson_r,
            "p_value": p_val,
            "spearman_rho": spearman_rho,
            "spearman_p_value": spearman_p,
            "r_squared": r_squared,
            "rmse": rmse,
            "n_samples": float(n),
        }

    def plot_scatter(
        self,
        sar_values: SeriesLike,
        ndvi_values: SeriesLike,
        polarization: str = "VH",
        save_path: Optional[Union[str, Path]] = None,
    ) -> plt.Figure:
        """Plot a scatter diagram with linear trendline of SAR vs. NDVI.

        Parameters
        ----------
        sar_values : np.ndarray, pd.Series, or Sequence[float]
            SAR backscatter values (typically dB).
        ndvi_values : np.ndarray, pd.Series, or Sequence[float]
            Corresponding NDVI values.
        polarization : str, default="VH"
            Polarization or SAR index label for axis/title formatting.
        save_path : str, Path, or None, optional
            If provided, saves the figure to this path.

        Returns
        -------
        matplotlib.figure.Figure
            The generated matplotlib figure.
        """
        x, y = _align_valid_pairs(sar_values, ndvi_values)
        stats = self.correlate_with_ndvi(x, y)

        fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
        ax.scatter(x, y, alpha=0.65, edgecolors="white", linewidths=0.4, s=36, label="Observations")

        if x.size >= 2 and np.std(x) > 1e-12:
            slope, intercept = np.polyfit(x, y, 1)
            x_line = np.linspace(float(np.min(x)), float(np.max(x)), 100)
            ax.plot(
                x_line,
                slope * x_line + intercept,
                color="#d62728",
                linewidth=2.0,
                label=f"Linear fit (r={stats['pearson_r']:.3f}, p={stats['p_value']:.2e})",
            )

        ax.set_xlabel(f"{polarization} Backscatter (dB)")
        ax.set_ylabel("NDVI")
        ax.set_title(f"Sentinel-1 {polarization} vs. Sentinel-2 NDVI")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="best", frameon=True)
        fig.tight_layout()

        if save_path is not None:
            out_path = Path(save_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_path, bbox_inches="tight")
            logger.info("Saved SAR-NDVI scatter plot to %s", out_path)

        return fig

    def temporal_correlation_profile(
        self,
        sar_ts: SeriesLike,
        ndvi_ts: SeriesLike,
        stages: Optional[Union[Sequence[str], Dict[str, slice]]] = None,
    ) -> pd.DataFrame:
        """Compute correlation metrics segmented by crop phenological stages.

        Parameters
        ----------
        sar_ts : np.ndarray, pd.Series, or Sequence[float]
            SAR time-series.
        ndvi_ts : np.ndarray, pd.Series, or Sequence[float]
            NDVI time-series of the same length.
        stages : Sequence[str] or dict[str, slice], optional
            Either a per-timestep sequence of stage labels matching the series
            length, or a mapping ``{stage_name: slice}``. If ``None``, splits
            the series into four equal-length Kharif soybean stages.

        Returns
        -------
        pd.DataFrame
            Stage-wise correlation summary with columns ``stage``, ``n_samples``,
            ``pearson_r``, ``p_value``, ``spearman_rho``, ``r_squared``, ``rmse``.
        """
        x = np.asarray(sar_ts, dtype=np.float64).ravel()
        y = np.asarray(ndvi_ts, dtype=np.float64).ravel()
        if x.shape != y.shape:
            raise ValueError(
                f"sar_ts and ndvi_ts must have equal length, got {x.shape[0]} and {y.shape[0]}"
            )

        n = x.size
        records: List[Dict[str, Any]] = []

        if stages is None:
            bounds = np.linspace(0, n, len(DEFAULT_KHARIF_STAGES) + 1, dtype=int)
            stage_slices = {
                name: slice(int(bounds[i]), int(bounds[i + 1]))
                for i, name in enumerate(DEFAULT_KHARIF_STAGES)
            }
            for stage_name, slc in stage_slices.items():
                metrics = self.correlate_with_ndvi(x[slc], y[slc])
                records.append({"stage": stage_name, **metrics})
        elif isinstance(stages, dict):
            for stage_name, slc in stages.items():
                metrics = self.correlate_with_ndvi(x[slc], y[slc])
                records.append({"stage": stage_name, **metrics})
        else:
            stage_arr = np.asarray(list(stages))
            if stage_arr.shape[0] != n:
                raise ValueError(
                    f"Length of `stages` ({stage_arr.shape[0]}) must match series length ({n})"
                )
            seen: List[str] = []
            for s in stage_arr:
                s_str = str(s)
                if s_str not in seen:
                    seen.append(s_str)
            for stage_name in seen:
                mask = stage_arr.astype(str) == stage_name
                metrics = self.correlate_with_ndvi(x[mask], y[mask])
                records.append({"stage": stage_name, **metrics})

        df = pd.DataFrame(records)
        logger.debug("Computed temporal correlation profile across %d stages", len(df))
        return df

    def cross_correlation_lag(
        self,
        sar_ts: SeriesLike,
        ndvi_ts: SeriesLike,
        max_lag: int = 5,
    ) -> Dict[str, Any]:
        """Compute lagged cross-correlation between SAR and NDVI time-series.

        Positive lag ``k > 0`` correlates ``sar_ts[:-k]`` with ``ndvi_ts[k:]``
        (i.e. SAR leads NDVI by ``k`` steps). Negative lag ``k < 0`` means NDVI
        leads SAR by ``|k|`` steps.

        Parameters
        ----------
        sar_ts : np.ndarray, pd.Series, or Sequence[float]
            SAR time-series.
        ndvi_ts : np.ndarray, pd.Series, or Sequence[float]
            NDVI time-series.
        max_lag : int, default=5
            Maximum absolute lag (in timesteps) to evaluate.

        Returns
        -------
        dict
            Contains ``lags`` (list of ints), ``correlations`` (list of floats),
            ``optimal_lag`` (int), ``max_correlation`` (float), and
            ``abs_max_correlation`` (float).
        """
        if max_lag < 0:
            raise ValueError(f"max_lag must be >= 0, got {max_lag}")

        x, y = _align_valid_pairs(sar_ts, ndvi_ts)
        n = x.size
        effective_max_lag = min(max_lag, max(0, n - 2))

        lags: List[int] = list(range(-effective_max_lag, effective_max_lag + 1))
        correlations: List[float] = []

        for lag in lags:
            if lag > 0:
                xs, ys = x[:-lag], y[lag:]
            elif lag < 0:
                xs, ys = x[-lag:], y[:lag]
            else:
                xs, ys = x, y
            r, _ = _pearson(xs, ys)
            correlations.append(r)

        valid_pairs = [(lag, r) for lag, r in zip(lags, correlations) if np.isfinite(r)]
        if valid_pairs:
            opt_lag, opt_r = max(valid_pairs, key=lambda item: abs(item[1]))
            abs_max = abs(opt_r)
        else:
            opt_lag, opt_r, abs_max = 0, float("nan"), float("nan")

        logger.debug(
            "Cross-correlation lag analysis (max_lag=%d): optimal_lag=%d, r=%.4f",
            max_lag,
            opt_lag,
            opt_r if np.isfinite(opt_r) else 0.0,
        )
        return {
            "lags": lags,
            "correlations": correlations,
            "optimal_lag": int(opt_lag),
            "max_correlation": float(opt_r),
            "abs_max_correlation": float(abs_max),
        }

    def generate_report(
        self,
        sar_df: pd.DataFrame,
        ndvi_df: pd.DataFrame,
        output_dir: Union[str, Path] = "reports",
    ) -> Path:
        """Generate a comprehensive SAR-vs-NDVI analysis report.

        Compares all numeric polarization/index columns in *sar_df* against
        NDVI values in *ndvi_df*, saves scatter plots, a summary CSV table, and
        a Markdown report in *output_dir*.

        Parameters
        ----------
        sar_df : pd.DataFrame
            DataFrame containing SAR polarization/index columns (e.g. ``VV``,
            ``VH``, ``RVI``).
        ndvi_df : pd.DataFrame
            DataFrame containing an ``NDVI`` column (case-insensitive fallback to
            the first numeric column if ``NDVI`` is absent).
        output_dir : str or Path, default="reports"
            Directory where the report, CSV, and plots will be written.

        Returns
        -------
        pathlib.Path
            Path to the generated Markdown report file.
        """
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        # Identify NDVI column
        ndvi_col: Optional[str] = None
        for col in ndvi_df.columns:
            if str(col).upper() == "NDVI":
                ndvi_col = str(col)
                break
        if ndvi_col is None:
            numeric_ndvi = ndvi_df.select_dtypes(include=[np.number]).columns.tolist()
            if not numeric_ndvi:
                raise ValueError("ndvi_df must contain an 'NDVI' or numeric column.")
            ndvi_col = numeric_ndvi[0]

        ndvi_series = ndvi_df[ndvi_col].reset_index(drop=True)

        # Identify SAR numeric columns (exclude obvious ID/date/year columns)
        excluded = {"year", "doy", "parcel_id", "date", "timestep"}
        sar_cols = [
            col
            for col in sar_df.select_dtypes(include=[np.number]).columns
            if str(col).lower() not in excluded
        ]
        if not sar_cols:
            raise ValueError("sar_df must contain at least one numeric SAR feature column.")

        summary_rows: List[Dict[str, Any]] = []
        lag_rows: List[Dict[str, Any]] = []
        plot_paths: Dict[str, Path] = {}

        for col in sar_cols:
            sar_series = sar_df[col].reset_index(drop=True)
            min_len = min(len(sar_series), len(ndvi_series))
            s_sub = sar_series.iloc[:min_len]
            n_sub = ndvi_series.iloc[:min_len]

            corr = self.correlate_with_ndvi(s_sub, n_sub)
            lag_res = self.cross_correlation_lag(s_sub, n_sub, max_lag=5)

            summary_rows.append({"feature": col, **corr})
            lag_rows.append(
                {
                    "feature": col,
                    "optimal_lag": lag_res["optimal_lag"],
                    "max_correlation": lag_res["max_correlation"],
                }
            )

            fig_path = out_dir / f"scatter_{str(col).lower()}_vs_ndvi.png"
            fig = self.plot_scatter(s_sub, n_sub, polarization=str(col), save_path=fig_path)
            plt.close(fig)
            plot_paths[str(col)] = fig_path

        summary_df = pd.DataFrame(summary_rows)
        lag_df = pd.DataFrame(lag_rows)

        summary_csv = out_dir / "sar_ndvi_correlation_summary.csv"
        summary_df.to_csv(summary_csv, index=False)

        report_path = out_dir / "sar_backscatter_report.md"
        lines: List[str] = [
            "# FasalDrishti — SAR Backscatter vs. NDVI Analysis Report",
            "",
            f"- **NDVI column**: `{ndvi_col}`",
            f"- **SAR features analyzed**: {', '.join(f'`{c}`' for c in sar_cols)}",
            "",
            "## Overall Correlation Summary",
            "",
            _df_to_markdown(summary_df),
            "",
            "## Lag Cross-Correlation Summary",
            "",
            _df_to_markdown(lag_df),
            "",
            "## Generated Scatter Plots",
            "",
        ]
        for feat, p in plot_paths.items():
            lines.append(f"- **{feat}**: `{p.name}`")

        report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        logger.info("Generated SAR backscatter analysis report at %s", report_path)
        return report_path
