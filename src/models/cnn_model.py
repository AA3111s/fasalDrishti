"""
FasalDrishti WS4 — 1D Convolutional Neural Network for Yield Prediction
=======================================================================

Temporal 1D-CNN operating directly on multi-channel parcel time-series of
shape ``(batch, channels, timesteps)`` to predict soybean yield (t/ha).
"""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)


def _resolve_device(device: Optional[Union[str, torch.device]] = None) -> torch.device:
    """Select the compute device (CUDA, MPS, or CPU)."""
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute R², RMSE, MAE, and MAPE."""
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    r2 = float(r2_score(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    nonzero = np.abs(y_true) > 1e-8
    mape = (
        float(np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100.0)
        if np.any(nonzero)
        else 0.0
    )
    return {"r2": r2, "rmse": rmse, "mae": mae, "mape": mape}


class _ConvBlock1D(nn.Module):
    """Residual-friendly 1D convolution block with BatchNorm, GELU, and Dropout."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, padding=padding),
            nn.BatchNorm1d(out_channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(out_channels, out_channels, kernel_size=kernel_size, padding=padding),
            nn.BatchNorm1d(out_channels),
        )
        self.shortcut = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.net(x) + self.shortcut(x))


class YieldCNN1D(nn.Module):
    """1D Convolutional Network for multi-channel crop time-series regression.

    Parameters
    ----------
    in_channels : int
        Number of input temporal channels (e.g., NDVI, EVI, VH, VV, rain, temp).
    hidden_channels : sequence of int
        Channel widths for successive convolutional blocks.
    kernel_size : int
        Convolution kernel size along the temporal axis.
    dropout : float
        Dropout probability applied in conv blocks and regression head.
    """

    def __init__(
        self,
        in_channels: int = 6,
        hidden_channels: Sequence[int] = (64, 128, 128),
        kernel_size: int = 3,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        blocks: List[nn.Module] = []
        prev_c = in_channels
        for c in hidden_channels:
            blocks.append(_ConvBlock1D(prev_c, c, kernel_size=kernel_size, dropout=dropout))
            prev_c = c
        self.backbone = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(prev_c, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape ``(batch, channels, timesteps)``.

        Returns
        -------
        torch.Tensor
            Predicted yield of shape ``(batch, 1)``.
        """
        feats = self.backbone(x)
        pooled = self.pool(feats)
        return self.head(pooled)


class YieldCNNTrainer:
    """Training, evaluation, and visualization wrapper for ``YieldCNN1D``.

    Parameters
    ----------
    model : YieldCNN1D, optional
        Pre-constructed model. If ``None``, creates ``YieldCNN1D(in_channels=in_channels)``.
    in_channels : int
        Input channels used when ``model`` is ``None``.
    lr : float
        AdamW learning rate.
    weight_decay : float
        L2 weight decay for AdamW.
    device : str or torch.device, optional
        Target compute device.
    """

    def __init__(
        self,
        model: Optional[YieldCNN1D] = None,
        in_channels: int = 6,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        self.device = _resolve_device(device)
        self.model = (model or YieldCNN1D(in_channels=in_channels)).to(self.device)
        self.lr = lr
        self.weight_decay = weight_decay
        self.criterion = nn.MSELoss()
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.history: Dict[str, List[float]] = {"train_losses": [], "val_losses": []}

    def _run_epoch(self, loader: DataLoader, train: bool) -> float:
        self.model.train(mode=train)
        total_loss = 0.0
        n_samples = 0

        ctx = torch.enable_grad() if train else torch.no_grad()
        with ctx:
            for X_batch, y_batch in loader:
                X_batch = X_batch.to(self.device, dtype=torch.float32)
                y_batch = y_batch.to(self.device, dtype=torch.float32).view(-1, 1)

                if train:
                    self.optimizer.zero_grad()

                preds = self.model(X_batch)
                loss = self.criterion(preds, y_batch)

                if train:
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    self.optimizer.step()

                batch_size = X_batch.size(0)
                total_loss += float(loss.item()) * batch_size
                n_samples += batch_size

        return total_loss / max(n_samples, 1)

    def train(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: int = 30,
        patience: int = 7,
    ) -> Dict[str, List[float]]:
        """Train ``YieldCNN1D`` with optional validation early stopping."""
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=0.5, patience=max(1, patience // 2)
        )

        best_val_loss = float("inf")
        best_state: Optional[Dict[str, Any]] = None
        epochs_no_improve = 0

        train_losses: List[float] = []
        val_losses: List[float] = []

        logger.info("Training YieldCNN1D on %s for up to %d epochs", self.device, epochs)
        for epoch in range(1, epochs + 1):
            tr_loss = self._run_epoch(train_loader, train=True)
            train_losses.append(tr_loss)

            if val_loader is not None:
                va_loss = self._run_epoch(val_loader, train=False)
                val_losses.append(va_loss)
                scheduler.step(va_loss)

                if va_loss < best_val_loss - 1e-6:
                    best_val_loss = va_loss
                    best_state = copy.deepcopy(self.model.state_dict())
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1

                if epoch % 5 == 0 or epoch == 1:
                    logger.info(
                        "Epoch %03d/%03d — train_loss=%.4f | val_loss=%.4f",
                        epoch,
                        epochs,
                        tr_loss,
                        va_loss,
                    )

                if epochs_no_improve >= patience:
                    logger.info("Early stopping triggered at epoch %d", epoch)
                    break
            else:
                if epoch % 5 == 0 or epoch == 1:
                    logger.info("Epoch %03d/%03d — train_loss=%.4f", epoch, epochs, tr_loss)

        if best_state is not None:
            self.model.load_state_dict(best_state)
            logger.info("Restored best model weights (val_loss=%.4f)", best_val_loss)

        self.history = {"train_losses": train_losses, "val_losses": val_losses}
        return self.history

    @torch.no_grad()
    def predict(
        self,
        X: Union[np.ndarray, torch.Tensor, DataLoader],
        batch_size: int = 64,
    ) -> np.ndarray:
        """Generate yield predictions for array, tensor, or DataLoader inputs."""
        self.model.eval()
        preds_list: List[np.ndarray] = []

        if isinstance(X, DataLoader):
            for batch in X:
                inputs = batch[0] if isinstance(batch, (list, tuple)) else batch
                inputs = inputs.to(self.device, dtype=torch.float32)
                out = self.model(inputs).view(-1).cpu().numpy()
                preds_list.append(out)
        else:
            tensor_x = (
                X if isinstance(X, torch.Tensor) else torch.as_tensor(X, dtype=torch.float32)
            )
            loader = DataLoader(TensorDataset(tensor_x), batch_size=batch_size, shuffle=False)
            for (inputs,) in loader:
                inputs = inputs.to(self.device, dtype=torch.float32)
                out = self.model(inputs).view(-1).cpu().numpy()
                preds_list.append(out)

        return np.concatenate(preds_list, axis=0)

    @torch.no_grad()
    def evaluate(self, test_loader: DataLoader) -> Dict[str, float]:
        """Evaluate model on a test DataLoader."""
        self.model.eval()
        y_true_list: List[np.ndarray] = []
        y_pred_list: List[np.ndarray] = []

        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(self.device, dtype=torch.float32)
            preds = self.model(X_batch).view(-1).cpu().numpy()
            y_pred_list.append(preds)
            y_true_list.append(y_batch.view(-1).cpu().numpy())

        y_true = np.concatenate(y_true_list, axis=0)
        y_pred = np.concatenate(y_pred_list, axis=0)
        metrics = _regression_metrics(y_true, y_pred)
        logger.info(
            "YieldCNN1D evaluation — R2: %.4f | RMSE: %.4f | MAE: %.4f | MAPE: %.2f%%",
            metrics["r2"],
            metrics["rmse"],
            metrics["mae"],
            metrics["mape"],
        )
        return metrics

    def plot_learning_curves(
        self,
        train_losses: Sequence[float],
        val_losses: Optional[Sequence[float]] = None,
        save_path: Optional[Union[str, Path]] = None,
    ) -> Any:
        """Plot training and validation loss curves."""
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 5))
        epochs = np.arange(1, len(train_losses) + 1)
        ax.plot(epochs, train_losses, label="Train Loss (MSE)", linewidth=2)
        if val_losses:
            ax.plot(
                np.arange(1, len(val_losses) + 1),
                val_losses,
                label="Validation Loss (MSE)",
                linewidth=2,
            )
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE Loss")
        ax.set_title("YieldCNN1D Learning Curves")
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.4)
        fig.tight_layout()

        if save_path is not None:
            out_path = Path(save_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_path, dpi=150)
            logger.info("Saved learning curves to %s", out_path)

        plt.close(fig)
        return fig
