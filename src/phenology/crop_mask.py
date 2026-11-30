"""
FasalDrishti WS3 — Crop Classification & Crop Mask Generation
============================================================

Provides Random Forest, 1D-CNN, and Transformer models for parcel-level
crop-type classification from multi-temporal Sentinel-1/2 vegetation index
and SAR time-series.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src.config import RANDOM_SEED

logger = logging.getLogger(__name__)

ModelType = Literal["rf", "cnn", "transformer"]


# ---------------------------------------------------------------------------
# PyTorch Architectures
# ---------------------------------------------------------------------------


class CropCNN1D(nn.Module):
    """1D Convolutional Neural Network for multi-temporal crop classification.

    Parameters
    ----------
    in_channels : int
        Number of input spectral/SAR channels per timestep.
    num_classes : int
        Number of target crop classes.
    hidden_channels : Sequence[int], default=(64, 128)
        Channel widths for sequential 1D convolutional blocks.
    kernel_size : int, default=3
        Temporal convolution kernel size.
    dropout : float, default=0.2
        Dropout probability applied after convolutional blocks and before
        the final linear head.
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        hidden_channels: Sequence[int] = (64, 128),
        kernel_size: int = 3,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        current_channels = in_channels
        padding = kernel_size // 2

        for out_channels in hidden_channels:
            layers.extend(
                [
                    nn.Conv1d(
                        current_channels,
                        out_channels,
                        kernel_size=kernel_size,
                        padding=padding,
                    ),
                    nn.BatchNorm1d(out_channels),
                    nn.ReLU(inplace=True),
                    nn.Dropout(dropout),
                ]
            )
            current_channels = out_channels

        self.encoder = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(current_channels, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape ``(batch, in_channels, seq_len)`` or
            ``(batch, seq_len)`` (auto-expanded to 1 channel).

        Returns
        -------
        torch.Tensor
            Logits of shape ``(batch, num_classes)``.
        """
        if x.ndim == 2:
            x = x.unsqueeze(1)
        features = self.encoder(x)
        pooled = self.pool(features)
        return self.classifier(pooled)


class CropTransformer(nn.Module):
    """Transformer encoder for multi-temporal crop-type classification.

    Parameters
    ----------
    in_channels : int
        Number of input features per timestep.
    num_classes : int
        Number of target crop classes.
    d_model : int, default=64
        Embedding dimension inside the Transformer encoder.
    nhead : int, default=4
        Number of multi-head attention heads (must divide ``d_model``).
    num_layers : int, default=2
        Number of stacked ``TransformerEncoderLayer`` blocks.
    dim_feedforward : int, default=128
        Hidden dimension of the position-wise feedforward network.
    dropout : float, default=0.1
        Dropout probability.
    max_seq_len : int, default=256
        Maximum supported sequence length for learnable positional embeddings.
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
        max_seq_len: int = 256,
    ) -> None:
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead}).")

        self.input_proj = nn.Linear(in_channels, d_model)
        self.pos_embedding = nn.Parameter(torch.zeros(1, max_seq_len, d_model))
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape ``(batch, seq_len, in_channels)`` or
            ``(batch, seq_len)`` (auto-expanded to 1 channel).

        Returns
        -------
        torch.Tensor
            Logits of shape ``(batch, num_classes)``.
        """
        if x.ndim == 2:
            x = x.unsqueeze(-1)
        seq_len = x.size(1)
        if seq_len > self.pos_embedding.size(1):
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_seq_len "
                f"{self.pos_embedding.size(1)}."
            )

        h = self.input_proj(x) + self.pos_embedding[:, :seq_len, :]
        h = self.encoder(h)
        h = self.norm(h.mean(dim=1))
        h = self.dropout(h)
        return self.classifier(h)


# ---------------------------------------------------------------------------
# Unified CropClassifier Wrapper
# ---------------------------------------------------------------------------


class CropClassifier:
    """Unified interface for RF, 1D-CNN, and Transformer crop classifiers.

    Parameters
    ----------
    random_state : int, default=RANDOM_SEED
        Random seed for reproducibility.
    device : str or None, default=None
        PyTorch device (e.g. ``'cpu'``, ``'cuda'``, ``'mps'``). Auto-selected
        when ``None``.
    """

    def __init__(
        self,
        random_state: int = RANDOM_SEED,
        device: Optional[str] = None,
    ) -> None:
        self.random_state = random_state
        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.classes_: Optional[np.ndarray] = None

        self.rf_model: Optional[RandomForestClassifier] = None
        self.cnn_model: Optional[CropCNN1D] = None
        self.transformer_model: Optional[CropTransformer] = None
        self._torch_scalers: Dict[str, StandardScaler] = {}

    # ------------------------------------------------------------------
    # Feature preparation
    # ------------------------------------------------------------------

    def prepare_features(
        self,
        time_series_df: pd.DataFrame,
        id_col: Optional[str] = None,
        date_col: Optional[str] = None,
        feature_cols: Optional[Sequence[str]] = None,
        drop_cols: Optional[Sequence[str]] = None,
        return_3d: bool = False,
    ) -> np.ndarray:
        """Convert a time-series DataFrame into a model-ready feature array.

        Supports both:
        1. **Long format**: rows indexed by parcel/sample ID and date, with one
           or more spectral/SAR columns. Sorted chronologically per parcel and
           interpolated for missing values.
        2. **Wide format**: one row per parcel with numeric temporal columns.

        Parameters
        ----------
        time_series_df : pd.DataFrame
            Input time-series DataFrame.
        id_col : str or None, optional
            Column identifying parcels/samples in long format. Auto-detected
            among ``('parcel_id', 'field_id', 'sample_id', 'id')`` if present.
        date_col : str or None, optional
            Timestamp column in long format. Auto-detected among
            ``('date', 'timestamp', 'time', 'doy')`` if present.
        feature_cols : Sequence[str] or None, optional
            Explicit list of numeric feature columns to extract.
        drop_cols : Sequence[str] or None, optional
            Non-feature columns (e.g. target labels) to exclude.
        return_3d : bool, default=False
            If ``True`` and data is in long format, returns shape
            ``(n_samples, n_timesteps, n_channels)`` instead of flattened 2D
            ``(n_samples, n_timesteps * n_channels)``.

        Returns
        -------
        np.ndarray
            Numeric feature array with NaNs imputed.
        """
        if time_series_df.empty:
            raise ValueError("time_series_df must not be empty.")

        df = time_series_df.copy()

        # Auto-detect ID and date columns if not explicitly provided
        if id_col is None:
            for candidate in ("parcel_id", "field_id", "sample_id", "id"):
                if candidate in df.columns:
                    id_col = candidate
                    break

        if date_col is None:
            for candidate in ("date", "timestamp", "time", "doy"):
                if candidate in df.columns:
                    date_col = candidate
                    break

        excluded = set(drop_cols or []) | {
            "label",
            "crop_type",
            "crop",
            "target",
            "y",
        }
        if id_col:
            excluded.add(id_col)
        if date_col:
            excluded.add(date_col)

        if feature_cols is None:
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            selected_cols = [c for c in numeric_cols if c not in excluded]
        else:
            selected_cols = list(feature_cols)

        if not selected_cols:
            raise ValueError("No numeric feature columns found in time_series_df.")

        # Long-format pivoting when both id_col and date_col are present
        if id_col and date_col and id_col in df.columns and date_col in df.columns:
            df = df.sort_values([id_col, date_col])
            groups: List[np.ndarray] = []
            max_len = 0
            for _, grp in df.groupby(id_col, sort=False):
                arr = grp[selected_cols].interpolate(method="linear", limit_direction="both").to_numpy(
                    dtype=np.float32
                )
                arr = np.nan_to_num(arr, nan=0.0)
                groups.append(arr)
                max_len = max(max_len, arr.shape[0])

            n_samples = len(groups)
            n_channels = len(selected_cols)
            tensor_3d = np.zeros((n_samples, max_len, n_channels), dtype=np.float32)
            for idx, arr in enumerate(groups):
                tensor_3d[idx, : arr.shape[0], :] = arr

            if return_3d:
                return tensor_3d
            return tensor_3d.reshape(n_samples, max_len * n_channels)

        # Wide-format extraction
        features = df[selected_cols].to_numpy(dtype=np.float32)
        features = np.nan_to_num(features, nan=0.0)
        if return_3d:
            return features[:, :, np.newaxis]
        return features

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _encode_targets(self, y: Union[np.ndarray, Sequence[Any]], fit: bool = True) -> np.ndarray:
        y_arr = np.asarray(y)
        if fit:
            encoded = self.label_encoder.fit_transform(y_arr)
            self.classes_ = self.label_encoder.classes_
            return encoded.astype(np.int64)
        return self.label_encoder.transform(y_arr).astype(np.int64)

    @staticmethod
    def _to_sequence_tensor(
        X: np.ndarray,
        channels_first: bool,
        scaler: Optional[StandardScaler] = None,
        fit_scaler: bool = False,
    ) -> torch.Tensor:
        """Convert 2D ``(N, T)`` or 3D ``(N, T, C)`` numpy array to PyTorch tensor."""
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim == 2:
            # Treat as (N, T, 1)
            arr = arr[:, :, np.newaxis]
        elif arr.ndim != 3:
            raise ValueError(f"Expected 2D or 3D input array, got shape {arr.shape}.")

        n_samples, seq_len, n_channels = arr.shape
        flat = arr.reshape(-1, n_channels)
        if scaler is not None:
            flat = scaler.fit_transform(flat) if fit_scaler else scaler.transform(flat)
        arr = flat.reshape(n_samples, seq_len, n_channels)

        if channels_first:
            # (N, C, T) for Conv1d
            arr = np.transpose(arr, (0, 2, 1))
        return torch.from_numpy(arr.copy())

    def _train_torch_model(
        self,
        model: nn.Module,
        model_key: str,
        X: np.ndarray,
        y: Union[np.ndarray, Sequence[Any]],
        epochs: int = 20,
        batch_size: int = 32,
        learning_rate: float = 1e-3,
        channels_first: bool = False,
    ) -> Dict[str, List[float]]:
        """Shared training loop for PyTorch crop classifiers."""
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        y_enc = self._encode_targets(y, fit=True)
        scaler = StandardScaler()
        X_tensor = self._to_sequence_tensor(
            X, channels_first=channels_first, scaler=scaler, fit_scaler=True
        )
        self._torch_scalers[model_key] = scaler
        y_tensor = torch.from_numpy(y_enc)

        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=min(batch_size, len(dataset)), shuffle=True)

        model = model.to(self.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()

        history: Dict[str, List[float]] = {"loss": [], "accuracy": []}
        model.train()
        for epoch in range(epochs):
            total_loss = 0.0
            correct = 0
            total = 0
            for xb, yb in loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)

                optimizer.zero_grad()
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()

                total_loss += float(loss.item()) * xb.size(0)
                preds = logits.argmax(dim=1)
                correct += int((preds == yb).sum().item())
                total += int(xb.size(0))

            epoch_loss = total_loss / max(total, 1)
            epoch_acc = correct / max(total, 1)
            history["loss"].append(epoch_loss)
            history["accuracy"].append(epoch_acc)
            logger.debug(
                "[%s] Epoch %d/%d — loss=%.4f acc=%.4f",
                model_key.upper(),
                epoch + 1,
                epochs,
                epoch_loss,
                epoch_acc,
            )

        return history

    # ------------------------------------------------------------------
    # Training methods
    # ------------------------------------------------------------------

    def train_rf_classifier(
        self,
        X: np.ndarray,
        y: Union[np.ndarray, Sequence[Any]],
        n_estimators: int = 200,
        max_depth: Optional[int] = None,
    ) -> RandomForestClassifier:
        """Train a Random Forest crop classifier.

        Parameters
        ----------
        X : np.ndarray
            Feature array of shape ``(n_samples, n_features)`` or
            ``(n_samples, seq_len, n_channels)`` (flattened automatically).
        y : array-like
            Target class labels.
        n_estimators : int, default=200
            Number of trees in the forest.
        max_depth : int or None, default=None
            Maximum tree depth.

        Returns
        -------
        RandomForestClassifier
            Fitted Random Forest model.
        """
        X_arr = np.asarray(X, dtype=np.float32)
        if X_arr.ndim == 3:
            X_arr = X_arr.reshape(X_arr.shape[0], -1)

        y_enc = self._encode_targets(y, fit=True)
        X_scaled = self.scaler.fit_transform(X_arr)

        self.rf_model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=self.random_state,
            n_jobs=-1,
        )
        self.rf_model.fit(X_scaled, y_enc)
        logger.info("Trained RandomForestClassifier on %d samples.", X_scaled.shape[0])
        return self.rf_model

    def train_cnn_classifier(
        self,
        X: np.ndarray,
        y: Union[np.ndarray, Sequence[Any]],
        epochs: int = 20,
        batch_size: int = 32,
        learning_rate: float = 1e-3,
    ) -> Tuple[CropCNN1D, Dict[str, List[float]]]:
        """Train a 1D-CNN crop classifier.

        Parameters
        ----------
        X : np.ndarray
            Input array of shape ``(n_samples, seq_len)`` or
            ``(n_samples, seq_len, n_channels)``.
        y : array-like
            Target class labels.
        epochs : int, default=20
            Number of training epochs.
        batch_size : int, default=32
            Mini-batch size.
        learning_rate : float, default=1e-3
            AdamW learning rate.

        Returns
        -------
        tuple[CropCNN1D, dict[str, list[float]]]
            Trained ``CropCNN1D`` model and training history.
        """
        X_arr = np.asarray(X)
        in_channels = 1 if X_arr.ndim == 2 else X_arr.shape[2]
        num_classes = len(np.unique(y))

        self.cnn_model = CropCNN1D(in_channels=in_channels, num_classes=num_classes)
        history = self._train_torch_model(
            model=self.cnn_model,
            model_key="cnn",
            X=X_arr,
            y=y,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            channels_first=True,
        )
        return self.cnn_model, history

    def train_transformer_classifier(
        self,
        X: np.ndarray,
        y: Union[np.ndarray, Sequence[Any]],
        epochs: int = 20,
        batch_size: int = 32,
        learning_rate: float = 1e-3,
    ) -> Tuple[CropTransformer, Dict[str, List[float]]]:
        """Train a Transformer crop classifier.

        Parameters
        ----------
        X : np.ndarray
            Input array of shape ``(n_samples, seq_len)`` or
            ``(n_samples, seq_len, n_channels)``.
        y : array-like
            Target class labels.
        epochs : int, default=20
            Number of training epochs.
        batch_size : int, default=32
            Mini-batch size.
        learning_rate : float, default=1e-3
            AdamW learning rate.

        Returns
        -------
        tuple[CropTransformer, dict[str, list[float]]]
            Trained ``CropTransformer`` model and training history.
        """
        X_arr = np.asarray(X)
        in_channels = 1 if X_arr.ndim == 2 else X_arr.shape[2]
        seq_len = X_arr.shape[1]
        num_classes = len(np.unique(y))

        self.transformer_model = CropTransformer(
            in_channels=in_channels,
            num_classes=num_classes,
            max_seq_len=max(256, seq_len),
        )
        history = self._train_torch_model(
            model=self.transformer_model,
            model_key="transformer",
            X=X_arr,
            y=y,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            channels_first=False,
        )
        return self.transformer_model, history

    # ------------------------------------------------------------------
    # Inference & Evaluation
    # ------------------------------------------------------------------

    def predict(
        self,
        X: np.ndarray,
        model_type: ModelType = "rf",
    ) -> np.ndarray:
        """Predict crop class labels using the specified trained model.

        Parameters
        ----------
        X : np.ndarray
            Input features.
        model_type : {'rf', 'cnn', 'transformer'}, default='rf'
            Which trained model to use for inference.

        Returns
        -------
        np.ndarray
            Predicted class labels (decoded to original label space).
        """
        if model_type == "rf":
            if self.rf_model is None:
                raise RuntimeError("Random Forest model is not trained yet.")
            X_arr = np.asarray(X, dtype=np.float32)
            if X_arr.ndim == 3:
                X_arr = X_arr.reshape(X_arr.shape[0], -1)
            X_scaled = self.scaler.transform(X_arr)
            pred_enc = self.rf_model.predict(X_scaled)
            return self.label_encoder.inverse_transform(pred_enc)

        if model_type == "cnn":
            if self.cnn_model is None:
                raise RuntimeError("CNN model is not trained yet.")
            model = self.cnn_model
            channels_first = True
        elif model_type == "transformer":
            if self.transformer_model is None:
                raise RuntimeError("Transformer model is not trained yet.")
            model = self.transformer_model
            channels_first = False
        else:
            raise ValueError(f"Unsupported model_type: {model_type!r}")

        scaler = self._torch_scalers.get(model_type)
        X_tensor = self._to_sequence_tensor(
            X, channels_first=channels_first, scaler=scaler, fit_scaler=False
        ).to(self.device)

        model.eval()
        with torch.no_grad():
            logits = model(X_tensor)
            pred_enc = logits.argmax(dim=1).cpu().numpy()

        return self.label_encoder.inverse_transform(pred_enc)

    def evaluate(
        self,
        y_true: Union[np.ndarray, Sequence[Any]],
        y_pred: Union[np.ndarray, Sequence[Any]],
    ) -> Dict[str, Any]:
        """Compute classification evaluation metrics.

        Parameters
        ----------
        y_true : array-like
            Ground-truth labels.
        y_pred : array-like
            Predicted labels.

        Returns
        -------
        dict[str, Any]
            Dictionary containing ``accuracy``, ``precision_macro``,
            ``recall_macro``, ``f1_macro``, ``f1_weighted``, ``kappa``,
            ``confusion_matrix``, and ``classification_report``.
        """
        y_t = np.asarray(y_true)
        y_p = np.asarray(y_pred)

        return {
            "accuracy": float(accuracy_score(y_t, y_p)),
            "precision_macro": float(precision_score(y_t, y_p, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y_t, y_p, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(y_t, y_p, average="macro", zero_division=0)),
            "f1_weighted": float(f1_score(y_t, y_p, average="weighted", zero_division=0)),
            "kappa": float(cohen_kappa_score(y_t, y_p)),
            "confusion_matrix": confusion_matrix(y_t, y_p),
            "classification_report": classification_report(
                y_t, y_p, output_dict=True, zero_division=0
            ),
        }

    def cross_validate(
        self,
        X: np.ndarray,
        y: Union[np.ndarray, Sequence[Any]],
        model_type: ModelType = "rf",
        n_splits: int = 5,
        epochs: int = 20,
    ) -> Dict[str, Any]:
        """Run stratified k-fold cross-validation for the chosen model type.

        Parameters
        ----------
        X : np.ndarray
            Feature array.
        y : array-like
            Target labels.
        model_type : {'rf', 'cnn', 'transformer'}, default='rf'
            Model family to evaluate.
        n_splits : int, default=5
            Number of stratified folds.
        epochs : int, default=20
            Epochs per fold for PyTorch models.

        Returns
        -------
        dict[str, Any]
            Cross-validation summary with mean/std accuracy and macro-F1,
            plus per-fold scores.
        """
        X_arr = np.asarray(X)
        y_arr = np.asarray(y)
        skf = StratifiedKFold(
            n_splits=n_splits, shuffle=True, random_state=self.random_state
        )

        fold_accuracies: List[float] = []
        fold_f1_macros: List[float] = []

        for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_arr, y_arr)):
            fold_clf = CropClassifier(
                random_state=self.random_state + fold_idx,
                device=str(self.device),
            )
            X_train, X_val = X_arr[train_idx], X_arr[val_idx]
            y_train, y_val = y_arr[train_idx], y_arr[val_idx]

            if model_type == "rf":
                fold_clf.train_rf_classifier(X_train, y_train)
            elif model_type == "cnn":
                fold_clf.train_cnn_classifier(X_train, y_train, epochs=epochs)
            elif model_type == "transformer":
                fold_clf.train_transformer_classifier(X_train, y_train, epochs=epochs)
            else:
                raise ValueError(f"Unsupported model_type: {model_type!r}")

            y_pred = fold_clf.predict(X_val, model_type=model_type)
            metrics = fold_clf.evaluate(y_val, y_pred)
            fold_accuracies.append(metrics["accuracy"])
            fold_f1_macros.append(metrics["f1_macro"])

        return {
            "model_type": model_type,
            "n_splits": n_splits,
            "accuracy_mean": float(np.mean(fold_accuracies)),
            "accuracy_std": float(np.std(fold_accuracies)),
            "f1_macro_mean": float(np.mean(fold_f1_macros)),
            "f1_macro_std": float(np.std(fold_f1_macros)),
            "fold_accuracies": fold_accuracies,
            "fold_f1_macros": fold_f1_macros,
        }

    def plot_confusion_matrix(
        self,
        y_true: Union[np.ndarray, Sequence[Any]],
        y_pred: Union[np.ndarray, Sequence[Any]],
        labels: Optional[Sequence[str]] = None,
        save_path: Optional[Union[str, Path]] = None,
    ) -> plt.Figure:
        """Plot and optionally save a confusion matrix heatmap.

        Parameters
        ----------
        y_true : array-like
            Ground-truth labels.
        y_pred : array-like
            Predicted labels.
        labels : Sequence[str] or None, optional
            Class label names in display order.
        save_path : str, Path, or None, optional
            If provided, saves the figure to this path.

        Returns
        -------
        matplotlib.figure.Figure
            The generated matplotlib Figure.
        """
        cm = confusion_matrix(y_true, y_pred, labels=list(labels) if labels is not None else None)
        display_labels = (
            list(labels)
            if labels is not None
            else [str(lbl) for lbl in np.unique(np.concatenate([np.asarray(y_true), np.asarray(y_pred)]))]
        )

        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        ticks = np.arange(len(display_labels))
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(display_labels, rotation=45, ha="right")
        ax.set_yticklabels(display_labels)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_title("Crop Classification Confusion Matrix")

        thresh = cm.max() / 2.0 if cm.size > 0 else 0.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]:d}",
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "black",
                )

        fig.tight_layout()
        if save_path is not None:
            out_path = Path(save_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_path, dpi=150, bbox_inches="tight")
        return fig
