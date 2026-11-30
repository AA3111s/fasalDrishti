"""
FasalDrishti WS4 — Cloud-Cover Degradation & Sensor Ablation Experiment
=====================================================================

Quantifies how optical-only (Sentinel-2) yield prediction degrades under
increasing monsoon cloud cover, and demonstrates the resilience of
Sentinel-1 SAR and multi-modal S1+S2 fusion.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold

from src.config import RANDOM_SEED

logger = logging.getLogger(__name__)


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) > 1 else 0.0
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    return {"r2": r2, "rmse": rmse, "mae": mae}


class CloudDegradationExperiment:
    """Ablation study across cloud-cover strata for S1, S2, and Fused models.

    Parameters
    ----------
    bins : sequence of float, optional
        Cloud-fraction bin edges in ``[0, 1]``. Defaults to
        ``[0.0, 0.2, 0.4, 0.6, 1.0]``.
    """

    def __init__(self, bins: Sequence[float] = (0.0, 0.2, 0.4, 0.6, 1.0)) -> None:
        self.bins: List[float] = list(bins)

    def stratify_by_cloud_cover(
        self,
        cloud_fractions: Sequence[float],
        bins: Optional[Sequence[float]] = None,
    ) -> Tuple[np.ndarray, List[str]]:
        """Assign each sample to a cloud-cover stratum.

        Parameters
        ----------
        cloud_fractions : sequence of float
            Mean seasonal cloud-cover fraction per parcel in ``[0, 1]``.
        bins : sequence of float, optional
            Custom bin edges overriding ``self.bins``.

        Returns
        -------
        Tuple[np.ndarray, List[str]]
            ``(bin_indices, bin_labels)`` where ``bin_indices`` has shape
            ``(n_samples,)`` with values in ``0 .. len(bins) - 2``.
        """
        edges = list(bins) if bins is not None else self.bins
        cf = np.clip(np.asarray(cloud_fractions, dtype=np.float64), edges[0], edges[-1])
        bin_labels = [f"{edges[i]:.1f}-{edges[i + 1]:.1f}" for i in range(len(edges) - 1)]

        # np.digitize with right=True places 0.0 in bin 0; clamp to [0, len(bin_labels)-1]
        raw_idx = np.digitize(cf, edges[1:-1], right=False)
        bin_idx = np.clip(raw_idx, 0, len(bin_labels) - 1)
        return bin_idx, bin_labels

    def run_ablation(
        self,
        X_s1: np.ndarray,
        X_s2: np.ndarray,
        X_fused: np.ndarray,
        y: np.ndarray,
        cloud_fractions: Sequence[float],
        model_factory: Optional[Callable[[], Any]] = None,
        n_splits: int = 5,
        bins: Optional[Sequence[float]] = None,
    ) -> Dict[str, Any]:
        """Run cross-validated ablation for S1-only, S2-only, and Fused features.

        Out-of-fold predictions are collected for each modality and then
        stratified by cloud-cover bin.
        """
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        cf_arr = np.asarray(cloud_fractions, dtype=np.float64).ravel()
        factory = model_factory or (
            lambda: RandomForestRegressor(n_estimators=200, random_state=RANDOM_SEED, n_jobs=-1)
        )

        modalities: Dict[str, np.ndarray] = {
            "s1_only": np.asarray(X_s1, dtype=np.float64),
            "s2_only": np.asarray(X_s2, dtype=np.float64),
            "fused": np.asarray(X_fused, dtype=np.float64),
        }

        kf = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
        oof_preds: Dict[str, np.ndarray] = {
            k: np.zeros_like(y_arr) for k in modalities
        }

        for mod_name, X_mod in modalities.items():
            for train_idx, test_idx in kf.split(X_mod):
                est = factory()
                if hasattr(est, "train"):
                    est.train(X_mod[train_idx], y_arr[train_idx])
                else:
                    est.fit(X_mod[train_idx], y_arr[train_idx])
                oof_preds[mod_name][test_idx] = np.asarray(
                    est.predict(X_mod[test_idx]), dtype=np.float64
                ).ravel()

        bin_idx, bin_labels = self.stratify_by_cloud_cover(cf_arr, bins=bins)
        edges = list(bins) if bins is not None else self.bins

        records: List[Dict[str, Any]] = []
        for b_i, label in enumerate(bin_labels):
            mask = bin_idx == b_i
            n_bin = int(np.sum(mask))
            if n_bin == 0:
                continue
            midpoint = 0.5 * (edges[b_i] + edges[b_i + 1])
            for mod_name in modalities:
                m = _regression_metrics(y_arr[mask], oof_preds[mod_name][mask])
                records.append(
                    {
                        "cloud_bin": label,
                        "cloud_midpoint": midpoint,
                        "n_samples": n_bin,
                        "modality": mod_name,
                        **m,
                    }
                )

        results_df = pd.DataFrame(records)
        overall = {
            mod: _regression_metrics(y_arr, oof_preds[mod]) for mod in modalities
        }
        logger.info("Completed cloud-degradation ablation across %d strata", len(bin_labels))
        return {
            "stratified": results_df,
            "overall": overall,
            "bin_labels": bin_labels,
        }

    def compute_degradation_curve(
        self,
        results: Union[Dict[str, Any], pd.DataFrame],
    ) -> Dict[str, pd.DataFrame]:
        """Extract per-modality degradation curves sorted by cloud-cover midpoint."""
        df = results["stratified"] if isinstance(results, dict) else results
        curves: Dict[str, pd.DataFrame] = {}
        for mod_name, group in df.groupby("modality"):
            curves[str(mod_name)] = group.sort_values("cloud_midpoint").reset_index(drop=True)
        return curves

    def find_crossover_point(
        self,
        s2_curve: pd.DataFrame,
        fused_curve: pd.DataFrame,
        metric: str = "rmse",
    ) -> Optional[Dict[str, Any]]:
        """Find the cloud-cover level where Fused (or S1) overtakes S2-only.

        For ``rmse`` / ``mae``, lower is better (crossover where ``fused < s2``).
        For ``r2``, higher is better (crossover where ``fused > s2``).
        """
        merged = pd.merge(
            s2_curve[["cloud_bin", "cloud_midpoint", metric]],
            fused_curve[["cloud_bin", "cloud_midpoint", metric]],
            on=["cloud_bin", "cloud_midpoint"],
            suffixes=("_s2", "_fused"),
        ).sort_values("cloud_midpoint")

        for _, row in merged.iterrows():
            s2_val = float(row[f"{metric}_s2"])
            fused_val = float(row[f"{metric}_fused"])
            better = fused_val < s2_val if metric in ("rmse", "mae") else fused_val > s2_val
            if better:
                return {
                    "cloud_bin": str(row["cloud_bin"]),
                    "cloud_midpoint": float(row["cloud_midpoint"]),
                    f"s2_{metric}": s2_val,
                    f"fused_{metric}": fused_val,
                }
        return None

    def plot_degradation(
        self,
        results: Union[Dict[str, Any], pd.DataFrame],
        save_path: Optional[Union[str, Path]] = None,
    ) -> Any:
        """Plot R² and RMSE degradation curves across cloud-cover strata."""
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        curves = self.compute_degradation_curve(results)
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        styles = {
            "s1_only": ("#1565c0", "o-", "Sentinel-1 (SAR only)"),
            "s2_only": ("#ef6c00", "s--", "Sentinel-2 (Optical only)"),
            "fused": ("#2e7d32", "^-", "S1 + S2 Fused"),
        }

        for mod_name, curve in curves.items():
            color, fmt, label = styles.get(mod_name, ("#424242", "o-", mod_name))
            axes[0].plot(curve["cloud_midpoint"], curve["r2"], fmt, color=color, label=label, lw=2)
            axes[1].plot(curve["cloud_midpoint"], curve["rmse"], fmt, color=color, label=label, lw=2)

        axes[0].set_title("Yield R² vs. Cloud Cover")
        axes[0].set_xlabel("Mean Seasonal Cloud Fraction")
        axes[0].set_ylabel("R²")
        axes[0].grid(True, linestyle="--", alpha=0.4)
        axes[0].legend()

        axes[1].set_title("Yield RMSE vs. Cloud Cover")
        axes[1].set_xlabel("Mean Seasonal Cloud Fraction")
        axes[1].set_ylabel("RMSE (t/ha)")
        axes[1].grid(True, linestyle="--", alpha=0.4)
        axes[1].legend()

        if "s2_only" in curves and "fused" in curves:
            crossover = self.find_crossover_point(curves["s2_only"], curves["fused"], metric="rmse")
            if crossover is not None:
                axes[1].axvline(
                    crossover["cloud_midpoint"],
                    color="#6a1b9a",
                    linestyle=":",
                    linewidth=1.5,
                    label=f"Crossover ({crossover['cloud_bin']})",
                )
                axes[1].legend()

        fig.tight_layout()
        if save_path is not None:
            out_path = Path(save_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_path, dpi=150)
            logger.info("Saved cloud degradation plot to %s", out_path)

        plt.close(fig)
        return fig

    def generate_ablation_table(
        self,
        results: Union[Dict[str, Any], pd.DataFrame],
    ) -> pd.DataFrame:
        """Build a wide pivot table comparing S1, S2, and Fused metrics per cloud stratum."""
        df = results["stratified"] if isinstance(results, dict) else results
        table = df.pivot_table(
            index=["cloud_bin", "n_samples"],
            columns="modality",
            values=["r2", "rmse", "mae"],
        )
        table.columns = [f"{metric}_{mod}" for metric, mod in table.columns]
        return table.reset_index()

    def run_full_experiment(
        self,
        data_dir: Union[str, Path] = "data/interim",
        output_dir: Union[str, Path] = "reports",
    ) -> Dict[str, Any]:
        """Run the complete cloud-degradation ablation and save report artifacts."""
        data_path = Path(data_dir)
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        npz_file = data_path / "cloud_ablation_dataset.npz"
        if npz_file.exists():
            logger.info("Loading cloud ablation dataset from %s", npz_file)
            loaded = np.load(npz_file)
            X_s1 = loaded["X_s1"]
            X_s2 = loaded["X_s2"]
            X_fused = loaded["X_fused"]
            y = loaded["y"]
            cloud_fractions = loaded["cloud_fractions"]
        else:
            logger.warning(
                "Dataset %s not found; generating synthetic Sehore cloud-ablation benchmark.",
                npz_file,
            )
            rng = np.random.default_rng(RANDOM_SEED)
            n = 400
            cloud_fractions = rng.uniform(0.0, 0.95, size=n)
            latent_biomass = rng.normal(0.0, 1.0, size=(n, 4))
            y = 1.8 + 0.45 * latent_biomass[:, 0] + 0.25 * latent_biomass[:, 1] + rng.normal(0, 0.12, n)

            X_s1 = latent_biomass + rng.normal(0, 0.35, size=(n, 4))
            s2_noise = (0.10 + 1.4 * cloud_fractions)[:, None] * rng.normal(0, 1.0, size=(n, 4))
            X_s2 = latent_biomass + s2_noise
            X_fused = np.hstack([X_s1, X_s2])

        results = self.run_ablation(X_s1, X_s2, X_fused, y, cloud_fractions)
        table = self.generate_ablation_table(results)
        curves = self.compute_degradation_curve(results)
        crossover = (
            self.find_crossover_point(curves["s2_only"], curves["fused"])
            if "s2_only" in curves and "fused" in curves
            else None
        )

        table_path = out_path / "cloud_ablation_table.csv"
        plot_path = out_path / "cloud_degradation_curve.png"
        table.to_csv(table_path, index=False)
        self.plot_degradation(results, save_path=plot_path)

        return {
            "results": results,
            "table": table,
            "crossover": crossover,
            "table_path": str(table_path),
            "plot_path": str(plot_path),
        }
