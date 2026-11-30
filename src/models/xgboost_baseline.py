"""
FasalDrishti WS4 — XGBoost Baseline for Soybean Yield Prediction
===============================================================

Tabular gradient-boosted regression baseline using seasonal, spectral,
SAR, and weather features extracted by ``feature_engineering.py``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV
from xgboost import XGBRegressor

from src.config import PATHS, RANDOM_SEED

logger = logging.getLogger(__name__)

ArrayLike = Union[np.ndarray, pd.DataFrame, pd.Series]

DEFAULT_XGB_PARAMS: Dict[str, Any] = {
    "n_estimators": 300,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 3,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "objective": "reg:squarederror",
    "eval_metric": "rmse",
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
}


def _compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """Compute R², RMSE, MAE, and MAPE for regression predictions."""
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()

    r2 = float(r2_score(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))

    nonzero = np.abs(y_true) > 1e-8
    if np.any(nonzero):
        mape = float(
            np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100.0
        )
    else:
        mape = 0.0

    return {"r2": r2, "rmse": rmse, "mae": mae, "mape": mape}


class SoybeanYieldXGBoost:
    """XGBoost regression baseline for parcel-level soybean yield (t/ha).

    Parameters
    ----------
    params : dict, optional
        XGBoost hyperparameters overriding ``DEFAULT_XGB_PARAMS``.
    """

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        self.params: Dict[str, Any] = {**DEFAULT_XGB_PARAMS, **(params or {})}
        self.model: XGBRegressor = XGBRegressor(**self.params)
        self.feature_names_: Optional[List[str]] = None
        self.evals_result_: Dict[str, Any] = {}
        self._is_fitted: bool = False
        logger.debug("Initialized SoybeanYieldXGBoost with params=%s", self.params)

    def train(
        self,
        X_train: ArrayLike,
        y_train: ArrayLike,
        X_val: Optional[ArrayLike] = None,
        y_val: Optional[ArrayLike] = None,
        early_stopping_rounds: Optional[int] = 25,
        verbose: bool = False,
    ) -> "SoybeanYieldXGBoost":
        """Fit the XGBoost regressor on training data.

        Parameters
        ----------
        X_train : array-like of shape (n_samples, n_features)
        y_train : array-like of shape (n_samples,)
        X_val : array-like, optional
            Validation feature matrix for early stopping / monitoring.
        y_val : array-like, optional
            Validation targets.
        early_stopping_rounds : int, optional
            Stop training if validation metric does not improve for this many rounds.
        verbose : bool
            Whether to print XGBoost training progress.

        Returns
        -------
        SoybeanYieldXGBoost
            Fitted estimator.
        """
        if isinstance(X_train, pd.DataFrame):
            self.feature_names_ = list(X_train.columns)
            X_tr = X_train.to_numpy(dtype=np.float32)
        else:
            X_tr = np.asarray(X_train, dtype=np.float32)

        y_tr = np.asarray(y_train, dtype=np.float32).ravel()

        fit_params: Dict[str, Any] = {"verbose": verbose}
        if X_val is not None and y_val is not None:
            X_v = (
                X_val.to_numpy(dtype=np.float32)
                if isinstance(X_val, pd.DataFrame)
                else np.asarray(X_val, dtype=np.float32)
            )
            y_v = np.asarray(y_val, dtype=np.float32).ravel()
            fit_params["eval_set"] = [(X_tr, y_tr), (X_v, y_v)]
            if early_stopping_rounds is not None:
                self.model.set_params(early_stopping_rounds=early_stopping_rounds)
        else:
            self.model.set_params(early_stopping_rounds=None)

        logger.info("Training XGBoost on %d samples x %d features", X_tr.shape[0], X_tr.shape[1])
        self.model.fit(X_tr, y_tr, **fit_params)
        self._is_fitted = True

        try:
            self.evals_result_ = self.model.evals_result()
        except Exception:
            self.evals_result_ = {}

        return self

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Predict soybean yield (t/ha) for input samples."""
        if not self._is_fitted:
            raise RuntimeError("Model must be trained or loaded before calling predict().")

        X_arr = (
            X.to_numpy(dtype=np.float32)
            if isinstance(X, pd.DataFrame)
            else np.asarray(X, dtype=np.float32)
        )
        return self.model.predict(X_arr)

    def evaluate(self, X_test: ArrayLike, y_test: ArrayLike) -> Dict[str, float]:
        """Evaluate predictions on test data.

        Returns
        -------
        dict
            Dictionary with keys ``r2``, ``rmse``, ``mae``, and ``mape``.
        """
        y_pred = self.predict(X_test)
        metrics = _compute_regression_metrics(np.asarray(y_test), y_pred)
        logger.info(
            "XGBoost evaluation — R2: %.4f | RMSE: %.4f | MAE: %.4f | MAPE: %.2f%%",
            metrics["r2"],
            metrics["rmse"],
            metrics["mae"],
            metrics["mape"],
        )
        return metrics

    def feature_importance(
        self,
        feature_names: Optional[Sequence[str]] = None,
        top_k: int = 15,
        save_path: Optional[Union[str, Path]] = None,
    ) -> pd.DataFrame:
        """Compute and optionally plot top-k feature importances.

        Parameters
        ----------
        feature_names : sequence of str, optional
            Names corresponding to feature columns.
        top_k : int
            Number of top features to return and plot.
        save_path : str or Path, optional
            If provided, saves a horizontal bar chart to this path.

        Returns
        -------
        pd.DataFrame
            Columns ``['feature', 'importance']`` sorted descending.
        """
        if not self._is_fitted:
            raise RuntimeError("Model must be trained before computing feature importance.")

        importances = self.model.feature_importances_
        names = (
            list(feature_names)
            if feature_names is not None
            else (
                self.feature_names_
                if self.feature_names_ is not None
                else [f"f{i}" for i in range(len(importances))]
            )
        )

        df = (
            pd.DataFrame({"feature": names, "importance": importances})
            .sort_values("importance", ascending=False)
            .head(top_k)
            .reset_index(drop=True)
        )

        if save_path is not None:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            out_path = Path(save_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)

            fig, ax = plt.subplots(figsize=(8, max(4, 0.35 * len(df))))
            plot_df = df.iloc[::-1]
            ax.barh(plot_df["feature"], plot_df["importance"], color="#2e7d32")
            ax.set_xlabel("Importance (Gain)")
            ax.set_title(f"Top-{len(df)} XGBoost Feature Importances")
            ax.grid(axis="x", linestyle="--", alpha=0.4)
            fig.tight_layout()
            fig.savefig(out_path, dpi=150)
            plt.close(fig)
            logger.info("Saved feature importance plot to %s", out_path)

        return df

    def hyperparameter_search(
        self,
        X: ArrayLike,
        y: ArrayLike,
        cv: int = 5,
        param_distributions: Optional[Dict[str, Sequence[Any]]] = None,
        n_iter: int = 20,
    ) -> Dict[str, Any]:
        """Run randomized cross-validated hyperparameter search.

        Updates ``self.model`` and ``self.params`` with the best configuration.
        """
        X_arr = (
            X.to_numpy(dtype=np.float32)
            if isinstance(X, pd.DataFrame)
            else np.asarray(X, dtype=np.float32)
        )
        if isinstance(X, pd.DataFrame):
            self.feature_names_ = list(X.columns)
        y_arr = np.asarray(y, dtype=np.float32).ravel()

        search_space = param_distributions or {
            "n_estimators": [150, 300, 500],
            "max_depth": [3, 5, 6, 8],
            "learning_rate": [0.01, 0.03, 0.05, 0.1],
            "subsample": [0.7, 0.8, 0.9, 1.0],
            "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
            "min_child_weight": [1, 3, 5],
            "reg_alpha": [0.0, 0.1, 0.5],
            "reg_lambda": [0.5, 1.0, 2.0],
        }

        base = XGBRegressor(
            objective=self.params.get("objective", "reg:squarederror"),
            eval_metric=self.params.get("eval_metric", "rmse"),
            random_state=self.params.get("random_state", RANDOM_SEED),
            n_jobs=self.params.get("n_jobs", -1),
        )
        search = RandomizedSearchCV(
            estimator=base,
            param_distributions=search_space,
            n_iter=n_iter,
            scoring="neg_root_mean_squared_error",
            cv=cv,
            random_state=RANDOM_SEED,
            n_jobs=-1,
            refit=True,
        )
        logger.info("Starting %d-fold XGBoost hyperparameter search (%d iterations)", cv, n_iter)
        search.fit(X_arr, y_arr)

        self.model = search.best_estimator_
        self.params.update(search.best_params_)
        self._is_fitted = True

        best_rmse = float(-search.best_score_)
        logger.info("Best CV RMSE: %.4f | Params: %s", best_rmse, search.best_params_)
        return {
            "best_params": dict(search.best_params_),
            "best_cv_rmse": best_rmse,
        }

    def save_model(self, path: Union[str, Path]) -> Path:
        """Save the trained XGBoost model to disk."""
        if not self._is_fitted:
            raise RuntimeError("Cannot save an unfitted model.")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(out_path))
        logger.info("Saved XGBoost model to %s", out_path)
        return out_path

    def load_model(self, path: Union[str, Path]) -> "SoybeanYieldXGBoost":
        """Load a saved XGBoost model from disk."""
        in_path = Path(path)
        if not in_path.exists():
            raise FileNotFoundError(f"Model file not found: {in_path}")
        self.model = XGBRegressor(**self.params)
        self.model.load_model(str(in_path))
        self._is_fitted = True
        logger.info("Loaded XGBoost model from %s", in_path)
        return self

    def log_to_mlflow(
        self,
        metrics: Dict[str, float],
        params: Optional[Dict[str, Any]] = None,
        run_name: Optional[str] = None,
        experiment_name: str = "fasaldrishti-yield-xgboost",
    ) -> Optional[str]:
        """Log parameters, evaluation metrics, and model artifact to MLflow."""
        try:
            import mlflow
            import mlflow.xgboost
        except ImportError:
            logger.warning("mlflow is not installed; skipping MLflow logging.")
            return None

        tracking_uri = PATHS.mlflow_tracking.as_uri()
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)

        log_params = params if params is not None else self.params
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params({k: str(v) for k, v in log_params.items()})
            mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
            if self._is_fitted:
                mlflow.xgboost.log_model(self.model, artifact_path="model")
            run_id = run.info.run_id
            logger.info("Logged XGBoost run %s to MLflow (%s)", run_id, tracking_uri)
            return run_id
