"""
FasalDrishti WS4 — Spatial & Temporal Cross-Validation
=====================================================

Implements Leave-One-Block-Out (LOBO) spatial cross-validation across the
five administrative blocks of Sehore district, temporal hold-out splits, and
joint spatio-temporal splits to prevent spatial autocorrelation leakage.
"""

from __future__ import annotations

import copy
import logging
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold

from src.config import RANDOM_SEED, SEHORE_BLOCKS

logger = logging.getLogger(__name__)


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) > 1 else 0.0
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    nonzero = np.abs(y_true) > 1e-8
    mape = (
        float(np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100.0)
        if np.any(nonzero)
        else 0.0
    )
    return {"r2": r2, "rmse": rmse, "mae": mae, "mape": mape}


def _fit_and_predict(
    model_or_factory: Union[Any, Callable[[], Any]],
    X_train: Any,
    y_train: np.ndarray,
    X_test: Any,
) -> np.ndarray:
    """Fit a fresh model instance on a fold and return predictions on ``X_test``."""
    estimator = model_or_factory() if callable(model_or_factory) else copy.deepcopy(model_or_factory)

    if hasattr(estimator, "train"):
        estimator.train(X_train, y_train)
    elif hasattr(estimator, "fit"):
        estimator.fit(X_train, y_train)
    else:
        raise TypeError("Model must implement either .train(X, y) or .fit(X, y).")

    return np.asarray(estimator.predict(X_test), dtype=np.float64).ravel()


def _index_data(X: Any, idx: np.ndarray) -> Any:
    if isinstance(X, (pd.DataFrame, pd.Series)):
        return X.iloc[idx]
    return np.asarray(X)[idx]


class SpatialBlockCV:
    """Leave-One-Block-Out & Spatio-Temporal CV for Sehore district.

    Parameters
    ----------
    blocks : list of str, optional
        Ordered list of block names. Defaults to
        ``['Sehore', 'Ashta', 'Ichhawar', 'Budhni', 'Nasrullaganj']``.
    """

    def __init__(self, blocks: Optional[List[str]] = None) -> None:
        self.blocks: List[str] = list(blocks) if blocks is not None else list(SEHORE_BLOCKS)

    def split(
        self,
        X: Any,
        block_labels: Sequence[str],
    ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """Yield ``(train_idx, test_idx)`` for each administrative block."""
        labels = np.asarray(block_labels)
        if len(labels) != len(X):
            raise ValueError(
                f"Length mismatch: X has {len(X)} samples, block_labels has {len(labels)}."
            )

        unique_present = set(labels.tolist())
        ordered_blocks = [b for b in self.blocks if b in unique_present]
        for extra in sorted(unique_present - set(ordered_blocks)):
            ordered_blocks.append(extra)

        for block in ordered_blocks:
            test_idx = np.where(labels == block)[0]
            train_idx = np.where(labels != block)[0]
            if len(test_idx) == 0 or len(train_idx) == 0:
                continue
            logger.debug(
                "SpatialBlockCV fold '%s': train=%d, test=%d",
                block,
                len(train_idx),
                len(test_idx),
            )
            yield train_idx, test_idx

    def temporal_split(
        self,
        X: Any,
        years: Sequence[int],
        test_year: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Leave-future-out temporal split: train on ``years < test_year``, test on ``test_year``."""
        yr_arr = np.asarray(years)
        if len(yr_arr) != len(X):
            raise ValueError(f"Length mismatch: X has {len(X)} samples, years has {len(yr_arr)}.")

        train_idx = np.where(yr_arr < test_year)[0]
        test_idx = np.where(yr_arr == test_year)[0]

        if len(train_idx) == 0:
            raise ValueError(f"No training samples found with year < {test_year}.")
        if len(test_idx) == 0:
            raise ValueError(f"No test samples found for year == {test_year}.")

        logger.info(
            "Temporal split (test_year=%d): train=%d, test=%d",
            test_year,
            len(train_idx),
            len(test_idx),
        )
        return train_idx, test_idx

    def spatial_temporal_split(
        self,
        X: Any,
        blocks: Sequence[str],
        years: Sequence[int],
        test_block: Optional[str] = None,
        test_year: Optional[int] = None,
    ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """Yield ``(train_idx, test_idx)`` excluding both test block and test year from train."""
        b_arr = np.asarray(blocks)
        y_arr = np.asarray(years)
        if len(b_arr) != len(X) or len(y_arr) != len(X):
            raise ValueError("X, blocks, and years must have equal length.")

        target_blocks = [test_block] if test_block is not None else [
            b for b in self.blocks if b in set(b_arr.tolist())
        ]
        target_years = [test_year] if test_year is not None else sorted(set(y_arr.tolist()))

        for b in target_blocks:
            for yr in target_years:
                test_idx = np.where((b_arr == b) & (y_arr == yr))[0]
                train_idx = np.where((b_arr != b) & (y_arr != yr))[0]
                if len(test_idx) == 0 or len(train_idx) == 0:
                    continue
                logger.debug(
                    "Spatio-temporal fold (%s, %s): train=%d, test=%d",
                    b,
                    yr,
                    len(train_idx),
                    len(test_idx),
                )
                yield train_idx, test_idx

    def evaluate_cv(
        self,
        model: Union[Any, Callable[[], Any]],
        X: Any,
        y: Sequence[float],
        blocks: Sequence[str],
    ) -> Dict[str, Any]:
        """Run Leave-One-Block-Out CV and aggregate per-block and overall metrics."""
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        b_arr = np.asarray(blocks)

        fold_rows: List[Dict[str, Any]] = []
        oof_true: List[np.ndarray] = []
        oof_pred: List[np.ndarray] = []

        for train_idx, test_idx in self.split(X, b_arr):
            block_name = str(b_arr[test_idx[0]])
            preds = _fit_and_predict(
                model,
                _index_data(X, train_idx),
                y_arr[train_idx],
                _index_data(X, test_idx),
            )
            metrics = _regression_metrics(y_arr[test_idx], preds)
            fold_rows.append({"block": block_name, "n_test": len(test_idx), **metrics})
            oof_true.append(y_arr[test_idx])
            oof_pred.append(preds)

        folds_df = pd.DataFrame(fold_rows)
        overall = _regression_metrics(
            np.concatenate(oof_true, axis=0),
            np.concatenate(oof_pred, axis=0),
        )
        summary = {
            "overall": overall,
            "mean_r2": float(folds_df["r2"].mean()),
            "std_r2": float(folds_df["r2"].std(ddof=0)),
            "mean_rmse": float(folds_df["rmse"].mean()),
            "std_rmse": float(folds_df["rmse"].std(ddof=0)),
            "mean_mae": float(folds_df["mae"].mean()),
            "per_block": folds_df,
        }
        logger.info(
            "SpatialBlockCV — Mean R2: %.4f ± %.4f | Mean RMSE: %.4f ± %.4f",
            summary["mean_r2"],
            summary["std_r2"],
            summary["mean_rmse"],
            summary["std_rmse"],
        )
        return summary

    def compare_with_random_cv(
        self,
        model: Union[Any, Callable[[], Any]],
        X: Any,
        y: Sequence[float],
        blocks: Sequence[str],
        n_splits: int = 5,
        seed: int = RANDOM_SEED,
    ) -> Dict[str, Any]:
        """Compare SpatialBlockCV against random K-Fold CV to measure spatial leakage."""
        spatial_res = self.evaluate_cv(model, X, y, blocks)

        y_arr = np.asarray(y, dtype=np.float64).ravel()
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)

        rand_rows: List[Dict[str, float]] = []
        for fold_id, (train_idx, test_idx) in enumerate(kf.split(X)):
            preds = _fit_and_predict(
                model,
                _index_data(X, train_idx),
                y_arr[train_idx],
                _index_data(X, test_idx),
            )
            m = _regression_metrics(y_arr[test_idx], preds)
            rand_rows.append({"fold": fold_id, **m})

        rand_df = pd.DataFrame(rand_rows)
        random_summary = {
            "mean_r2": float(rand_df["r2"].mean()),
            "std_r2": float(rand_df["r2"].std(ddof=0)),
            "mean_rmse": float(rand_df["rmse"].mean()),
            "std_rmse": float(rand_df["rmse"].std(ddof=0)),
            "mean_mae": float(rand_df["mae"].mean()),
            "per_fold": rand_df,
        }

        leakage_gap_r2 = random_summary["mean_r2"] - spatial_res["mean_r2"]
        leakage_gap_rmse = spatial_res["mean_rmse"] - random_summary["mean_rmse"]

        logger.info(
            "Spatial vs Random CV — R2 gap: %.4f | RMSE gap: %.4f",
            leakage_gap_r2,
            leakage_gap_rmse,
        )
        return {
            "spatial_cv": spatial_res,
            "random_cv": random_summary,
            "r2_gap": float(leakage_gap_r2),
            "rmse_gap": float(leakage_gap_rmse),
        }
