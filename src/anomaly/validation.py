"""
FasalDrishti WS5 — Ground-Truth Yield Validation Framework
==========================================================

Validates parcel- and block-level satellite yield predictions against official
district agricultural statistics (``sehore_yield_stats.csv``), producing
agreement metrics, Bland-Altman & scatter plots, per-block/per-year breakdowns,
and formatted validation reports.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Sequence, Union

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.config import PROJECT_ROOT  # noqa: E402

logger = logging.getLogger(__name__)

ArrayLike = Union[Sequence[float], np.ndarray, pd.Series]
TableFormat = Literal["markdown", "csv", "latex", "json"]

REQUIRED_GT_COLUMNS = {
    "year",
    "season",
    "block",
    "area_hectares",
    "production_tonnes",
    "yield_tonnes_per_ha",
}


def _to_1d_array(values: ArrayLike, name: str) -> np.ndarray:
    """Convert an array-like input to a 1-D float64 array."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-dimensional, got shape {arr.shape}.")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty.")
    return arr


def _detect_column(df: pd.DataFrame, candidates: Sequence[str], role: str) -> str:
    """Find the first matching column name from a list of candidates."""
    for col in candidates:
        if col in df.columns:
            return col
    raise KeyError(
        f"Could not find a {role} column in DataFrame. "
        f"Expected one of {list(candidates)}, found {list(df.columns)}."
    )


class ValidationFramework:
    """Validation framework comparing predicted yields with official statistics.

    Parameters
    ----------
    ground_truth_path : str or Path, default='data/ground_truth/sehore_yield_stats.csv'
        Path to the official ground-truth yield CSV. Relative paths are
        resolved against the current working directory first and then
        ``PROJECT_ROOT``.
    """

    def __init__(
        self,
        ground_truth_path: Union[str, Path] = "data/ground_truth/sehore_yield_stats.csv",
    ) -> None:
        candidate = Path(ground_truth_path)
        if not candidate.is_absolute() and not candidate.exists():
            candidate = PROJECT_ROOT / candidate
        self.ground_truth_path: Path = candidate
        self.ground_truth_df: Optional[pd.DataFrame] = None

    def load_ground_truth(self) -> pd.DataFrame:
        """Load and validate the official block-level yield ground-truth CSV.

        Returns
        -------
        pd.DataFrame
            Validated ground-truth DataFrame.
        """
        if not self.ground_truth_path.exists():
            raise FileNotFoundError(
                f"Ground-truth file not found: {self.ground_truth_path}"
            )

        df = pd.read_csv(self.ground_truth_path)
        missing = REQUIRED_GT_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(
                f"Ground-truth CSV missing required columns: {sorted(missing)}"
            )

        df = df.copy()
        df["year"] = df["year"].astype(int)
        df["block"] = df["block"].astype(str).str.strip()
        df["yield_tonnes_per_ha"] = df["yield_tonnes_per_ha"].astype(float)
        self.ground_truth_df = df
        return df

    def aggregate_to_block(
        self,
        parcel_predictions: ArrayLike,
        parcel_blocks: Union[Sequence[str], np.ndarray, pd.Series],
        weights: Optional[ArrayLike] = None,
    ) -> pd.DataFrame:
        """Aggregate parcel-level yield predictions to administrative blocks.

        Parameters
        ----------
        parcel_predictions : array-like
            Predicted yield per parcel (tonnes/ha).
        parcel_blocks : array-like
            Block name corresponding to each parcel.
        weights : array-like, optional
            Optional parcel weights (e.g., parcel area in hectares) for
            area-weighted aggregation. Uses arithmetic mean if omitted.

        Returns
        -------
        pd.DataFrame
            Block-level summary with ``block``, ``predicted_yield``,
            ``std_yield``, ``min_yield``, ``max_yield``, and ``n_parcels``.
        """
        preds = _to_1d_array(parcel_predictions, "parcel_predictions")
        blocks = np.asarray(parcel_blocks, dtype=str)
        if blocks.ndim != 1 or blocks.size != preds.size:
            raise ValueError(
                f"parcel_blocks length ({blocks.size}) must match "
                f"parcel_predictions length ({preds.size})."
            )

        frame = pd.DataFrame({"block": pd.Series(blocks).str.strip(), "pred": preds})
        if weights is not None:
            w = _to_1d_array(weights, "weights")
            if w.size != preds.size:
                raise ValueError("weights length must match parcel_predictions length.")
            if np.any(w < 0):
                raise ValueError("weights must be non-negative.")
            frame["weight"] = w

        rows = []
        for block_name, grp in frame.groupby("block", sort=True):
            vals = grp["pred"].to_numpy(dtype=np.float64)
            valid = ~np.isnan(vals)
            vals_v = vals[valid]
            if vals_v.size == 0:
                mean_val = float("nan")
                std_val = float("nan")
                min_val = float("nan")
                max_val = float("nan")
            else:
                if "weight" in grp.columns:
                    w_v = grp["weight"].to_numpy(dtype=np.float64)[valid]
                    w_sum = float(np.sum(w_v))
                    mean_val = (
                        float(np.average(vals_v, weights=w_v))
                        if w_sum > 0
                        else float(np.mean(vals_v))
                    )
                else:
                    mean_val = float(np.mean(vals_v))
                std_val = float(np.std(vals_v, ddof=1)) if vals_v.size > 1 else 0.0
                min_val = float(np.min(vals_v))
                max_val = float(np.max(vals_v))

            rows.append(
                {
                    "block": block_name,
                    "predicted_yield": round(mean_val, 4),
                    "std_yield": round(std_val, 4),
                    "min_yield": round(min_val, 4),
                    "max_yield": round(max_val, 4),
                    "n_parcels": int(vals_v.size),
                }
            )

        return pd.DataFrame(rows)

    def validate_yield(
        self,
        predicted: ArrayLike,
        official: ArrayLike,
    ) -> Dict[str, float]:
        """Compute regression and agreement metrics between predicted and official yields.

        Parameters
        ----------
        predicted : array-like
            Predicted yield values (tonnes/ha).
        official : array-like
            Official reference yield values (tonnes/ha).

        Returns
        -------
        Dict[str, float]
            Dictionary containing ``r2``, ``rmse``, ``mae``, ``mape`` (%),
            and ``bias`` (mean ``predicted - official``).
        """
        y_pred = _to_1d_array(predicted, "predicted")
        y_true = _to_1d_array(official, "official")
        if y_pred.size != y_true.size:
            raise ValueError(
                f"Length mismatch: predicted ({y_pred.size}) vs official ({y_true.size})."
            )

        valid = ~(np.isnan(y_pred) | np.isnan(y_true))
        if not np.any(valid):
            raise ValueError("No valid non-NaN pairs to evaluate.")
        y_pred = y_pred[valid]
        y_true = y_true[valid]

        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        mae = float(mean_absolute_error(y_true, y_pred))
        bias = float(np.mean(y_pred - y_true))

        nonzero = y_true != 0
        if np.any(nonzero):
            mape = float(
                np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero]))
                * 100.0
            )
        else:
            mape = float("nan")

        if y_true.size >= 2 and np.std(y_true) > 0:
            r2 = float(r2_score(y_true, y_pred))
        else:
            r2 = float("nan")

        return {
            "r2": round(r2, 4) if not np.isnan(r2) else r2,
            "rmse": round(rmse, 4),
            "mae": round(mae, 4),
            "mape": round(mape, 2) if not np.isnan(mape) else mape,
            "bias": round(bias, 4),
        }

    def bland_altman_plot(
        self,
        predicted: ArrayLike,
        official: ArrayLike,
        save_path: Optional[Union[str, Path]] = None,
    ) -> matplotlib.figure.Figure:
        """Create a Bland-Altman agreement plot of predicted vs official yields.

        Parameters
        ----------
        predicted : array-like
            Predicted yield values (tonnes/ha).
        official : array-like
            Official yield values (tonnes/ha).
        save_path : str or Path, optional
            If provided, saves the figure to this path.

        Returns
        -------
        matplotlib.figure.Figure
            The generated Matplotlib figure.
        """
        y_pred = _to_1d_array(predicted, "predicted")
        y_true = _to_1d_array(official, "official")
        if y_pred.size != y_true.size:
            raise ValueError("predicted and official must have the same length.")

        valid = ~(np.isnan(y_pred) | np.isnan(y_true))
        y_pred, y_true = y_pred[valid], y_true[valid]

        means = 0.5 * (y_pred + y_true)
        diffs = y_pred - y_true
        mean_diff = float(np.mean(diffs))
        sd_diff = float(np.std(diffs, ddof=1)) if diffs.size > 1 else 0.0
        upper_loa = mean_diff + 1.96 * sd_diff
        lower_loa = mean_diff - 1.96 * sd_diff

        fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
        ax.scatter(means, diffs, alpha=0.8, edgecolors="k", linewidths=0.5, s=55)
        ax.axhline(mean_diff, color="#1f77b4", linestyle="-", linewidth=1.6,
                   label=f"Mean Bias = {mean_diff:+.3f}")
        ax.axhline(upper_loa, color="#d62728", linestyle="--", linewidth=1.2,
                   label=f"+1.96 SD = {upper_loa:+.3f}")
        ax.axhline(lower_loa, color="#d62728", linestyle="--", linewidth=1.2,
                   label=f"-1.96 SD = {lower_loa:+.3f}")
        ax.axhline(0.0, color="gray", linestyle=":", linewidth=1.0)

        ax.set_xlabel("Mean of Predicted & Official Yield (t/ha)")
        ax.set_ylabel("Difference: Predicted - Official (t/ha)")
        ax.set_title("Bland-Altman Agreement Plot (Yield)")
        ax.legend(loc="best", frameon=True)
        ax.grid(True, linestyle="--", alpha=0.35)
        fig.tight_layout()

        if save_path is not None:
            out = Path(save_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, dpi=150, bbox_inches="tight")
            logger.info("Saved Bland-Altman plot to %s", out)

        return fig

    def scatter_with_agreement(
        self,
        predicted: ArrayLike,
        official: ArrayLike,
        save_path: Optional[Union[str, Path]] = None,
    ) -> matplotlib.figure.Figure:
        """Plot predicted vs official yield scatter with 1:1 line and fit.

        Parameters
        ----------
        predicted : array-like
            Predicted yield values (tonnes/ha).
        official : array-like
            Official yield values (tonnes/ha).
        save_path : str or Path, optional
            If provided, saves the figure to this path.

        Returns
        -------
        matplotlib.figure.Figure
            The generated Matplotlib figure.
        """
        y_pred = _to_1d_array(predicted, "predicted")
        y_true = _to_1d_array(official, "official")
        if y_pred.size != y_true.size:
            raise ValueError("predicted and official must have the same length.")

        valid = ~(np.isnan(y_pred) | np.isnan(y_true))
        y_pred, y_true = y_pred[valid], y_true[valid]
        metrics = self.validate_yield(y_pred, y_true)

        lo = float(min(np.min(y_true), np.min(y_pred))) * 0.9
        hi = float(max(np.max(y_true), np.max(y_pred))) * 1.08

        fig, ax = plt.subplots(figsize=(6.5, 6), dpi=150)
        ax.scatter(y_true, y_pred, alpha=0.85, edgecolors="k", linewidths=0.5, s=60)
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.3, label="1:1 Agreement")

        if y_true.size >= 2 and np.std(y_true) > 0:
            slope, intercept = np.polyfit(y_true, y_pred, 1)
            xs = np.linspace(lo, hi, 100)
            ax.plot(
                xs,
                slope * xs + intercept,
                color="#1f77b4",
                linewidth=1.5,
                label=f"Fit: y = {slope:.2f}x + {intercept:.2f}",
            )

        annotation = (
            f"R² = {metrics['r2']:.3f}\n"
            f"RMSE = {metrics['rmse']:.3f} t/ha\n"
            f"MAE = {metrics['mae']:.3f} t/ha\n"
            f"MAPE = {metrics['mape']:.1f}%\n"
            f"Bias = {metrics['bias']:+.3f} t/ha"
        )
        ax.text(
            0.05,
            0.95,
            annotation,
            transform=ax.transAxes,
            verticalalignment="top",
            bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85},
            fontsize=9,
        )

        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel("Official Yield (t/ha)")
        ax.set_ylabel("Predicted Yield (t/ha)")
        ax.set_title("Predicted vs Official Yield Agreement")
        ax.legend(loc="lower right", frameon=True)
        ax.grid(True, linestyle="--", alpha=0.35)
        fig.tight_layout()

        if save_path is not None:
            out = Path(save_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, dpi=150, bbox_inches="tight")
            logger.info("Saved scatter agreement plot to %s", out)

        return fig

    def _merge_predictions_official(
        self,
        predicted_df: pd.DataFrame,
        official_df: Optional[pd.DataFrame],
    ) -> pd.DataFrame:
        """Merge predicted and official yield DataFrames on shared keys."""
        if official_df is None:
            official_df = (
                self.ground_truth_df
                if self.ground_truth_df is not None
                else self.load_ground_truth()
            )

        pred_col = _detect_column(
            predicted_df,
            ("predicted_yield", "yield_tonnes_per_ha", "yield", "prediction"),
            "predicted yield",
        )
        off_col = _detect_column(
            official_df,
            ("yield_tonnes_per_ha", "official_yield", "yield"),
            "official yield",
        )

        join_keys = [k for k in ("year", "block") if k in predicted_df.columns and k in official_df.columns]
        if not join_keys:
            raise ValueError(
                "predicted_df and official_df must share at least 'block' or 'year' columns."
            )

        p_sub = predicted_df[join_keys + [pred_col]].rename(columns={pred_col: "_pred_yield"})
        o_sub = official_df[join_keys + [off_col]].rename(columns={off_col: "_off_yield"})
        if "block" in join_keys:
            p_sub["block"] = p_sub["block"].astype(str).str.strip()
            o_sub["block"] = o_sub["block"].astype(str).str.strip()

        merged = pd.merge(p_sub, o_sub, on=join_keys, how="inner")
        if merged.empty:
            raise ValueError(
                f"No matching rows when joining predicted_df and official_df on {join_keys}."
            )
        return merged

    def _grouped_comparison(
        self,
        predicted_df: pd.DataFrame,
        official_df: Optional[pd.DataFrame],
        group_col: str,
    ) -> pd.DataFrame:
        """Compute validation metrics grouped by ``group_col``."""
        merged = self._merge_predictions_official(predicted_df, official_df)
        if group_col not in merged.columns:
            raise KeyError(f"Column {group_col!r} not available in merged DataFrame.")

        rows = []
        for key, grp in merged.groupby(group_col, sort=True):
            metrics = self.validate_yield(grp["_pred_yield"], grp["_off_yield"])
            rows.append(
                {
                    group_col: key,
                    "n_samples": int(len(grp)),
                    "mean_predicted": round(float(grp["_pred_yield"].mean()), 4),
                    "mean_official": round(float(grp["_off_yield"].mean()), 4),
                    **metrics,
                }
            )
        return pd.DataFrame(rows)

    def per_block_comparison(
        self,
        predicted_df: pd.DataFrame,
        official_df: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """Compare predicted vs official yields grouped by administrative block.

        Parameters
        ----------
        predicted_df : pd.DataFrame
            DataFrame with ``block`` (and optionally ``year``) and predicted yield.
        official_df : pd.DataFrame, optional
            Official yield DataFrame; loads ``self.ground_truth_path`` if omitted.

        Returns
        -------
        pd.DataFrame
            Per-block validation metrics table.
        """
        return self._grouped_comparison(predicted_df, official_df, "block")

    def per_year_comparison(
        self,
        predicted_df: pd.DataFrame,
        official_df: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """Compare predicted vs official yields grouped by harvest year.

        Parameters
        ----------
        predicted_df : pd.DataFrame
            DataFrame with ``year`` (and optionally ``block``) and predicted yield.
        official_df : pd.DataFrame, optional
            Official yield DataFrame; loads ``self.ground_truth_path`` if omitted.

        Returns
        -------
        pd.DataFrame
            Per-year validation metrics table.
        """
        return self._grouped_comparison(predicted_df, official_df, "year")

    def generate_validation_report(
        self,
        predicted_df: pd.DataFrame,
        output_dir: Union[str, Path] = "reports",
    ) -> Dict[str, Any]:
        """Generate full validation metrics, diagnostic plots, and markdown report.

        Parameters
        ----------
        predicted_df : pd.DataFrame
            Predictions DataFrame containing ``block``/``year`` and yield column.
        output_dir : str or Path, default='reports'
            Directory where plots and ``validation_report.md`` will be written.

        Returns
        -------
        Dict[str, Any]
            Dictionary containing ``overall_metrics``, ``per_block``,
            ``per_year``, and file paths to generated artifacts.
        """
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        official_df = self.load_ground_truth()
        merged = self._merge_predictions_official(predicted_df, official_df)

        overall = self.validate_yield(merged["_pred_yield"], merged["_off_yield"])
        block_df = self.per_block_comparison(predicted_df, official_df)
        year_df = self.per_year_comparison(predicted_df, official_df)

        ba_path = out_dir / "bland_altman.png"
        sc_path = out_dir / "scatter_agreement.png"
        fig_ba = self.bland_altman_plot(
            merged["_pred_yield"], merged["_off_yield"], save_path=ba_path
        )
        fig_sc = self.scatter_with_agreement(
            merged["_pred_yield"], merged["_off_yield"], save_path=sc_path
        )
        plt.close(fig_ba)
        plt.close(fig_sc)

        report_md = "\n".join(
            [
                "# FasalDrishti Yield Validation Report",
                "",
                f"Ground truth source: `{self.ground_truth_path}`",
                f"Matched observations: {len(merged)}",
                "",
                "## Overall Metrics",
                "",
                self.export_metrics_table(overall, fmt="markdown"),
                "",
                "## Per-Block Comparison",
                "",
                self.export_metrics_table(block_df, fmt="markdown"),
                "",
                "## Per-Year Comparison",
                "",
                self.export_metrics_table(year_df, fmt="markdown"),
                "",
                "## Diagnostic Plots",
                "",
                f"- Bland-Altman: `{ba_path.name}`",
                f"- Scatter with 1:1 Agreement: `{sc_path.name}`",
                "",
            ]
        )

        report_path = out_dir / "validation_report.md"
        report_path.write_text(report_md, encoding="utf-8")
        logger.info("Saved validation report to %s", report_path)

        return {
            "overall_metrics": overall,
            "per_block": block_df,
            "per_year": year_df,
            "report_path": str(report_path),
            "bland_altman_path": str(ba_path),
            "scatter_path": str(sc_path),
        }

    def export_metrics_table(
        self,
        metrics: Union[Dict[str, Any], pd.DataFrame],
        fmt: TableFormat = "markdown",
    ) -> str:
        """Export a metrics dictionary or comparison DataFrame as a formatted table.

        Parameters
        ----------
        metrics : dict or pd.DataFrame
            Either a flat metrics dictionary (e.g. from :meth:`validate_yield`)
            or a comparison DataFrame (e.g. from :meth:`per_block_comparison`).
        fmt : {'markdown', 'csv', 'latex', 'json'}, default='markdown'
            Output serialization format.

        Returns
        -------
        str
            Formatted table string.
        """
        if isinstance(metrics, dict):
            df = pd.DataFrame([metrics])
        elif isinstance(metrics, pd.DataFrame):
            df = metrics
        else:
            raise TypeError(
                f"metrics must be a dict or pd.DataFrame, got {type(metrics).__name__}."
            )

        fmt_norm = fmt.lower()
        if fmt_norm == "markdown":
            headers = [str(c) for c in df.columns]
            sep = ["---"] * len(headers)
            lines = [
                "| " + " | ".join(headers) + " |",
                "| " + " | ".join(sep) + " |",
            ]
            for _, row in df.iterrows():
                cells = [
                    f"{v:.4f}" if isinstance(v, float) and not np.isnan(v) else str(v)
                    for v in row.tolist()
                ]
                lines.append("| " + " | ".join(cells) + " |")
            return "\n".join(lines)
        if fmt_norm == "csv":
            return df.to_csv(index=False)
        if fmt_norm == "latex":
            return df.to_latex(index=False, float_format="%.4f")
        if fmt_norm == "json":
            return json.dumps(df.to_dict(orient="records"), indent=2)

        raise ValueError(
            f"Unsupported format {fmt!r}. Choose from 'markdown', 'csv', 'latex', 'json'."
        )
