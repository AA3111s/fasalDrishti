"""
FasalDrishti WS4 — Sequence Models (BiLSTM + Attention & Transformer)
====================================================================

Recurrent and self-attention architectures for multi-temporal parcel
time-series of shape ``(batch, timesteps, features)``.
"""

from __future__ import annotations

import copy
import logging
import math
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)


def _resolve_device(device: Optional[Union[str, torch.device]] = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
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


class TemporalAttention(nn.Module):
    """Additive Bahdanau-style attention over sequence timesteps."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute attention-weighted context vector.

        Parameters
        ----------
        h : torch.Tensor
            Sequence hidden states of shape ``(batch, timesteps, hidden_dim)``.

        Returns
        -------
        Tuple[torch.Tensor, torch.Tensor]
            ``(context, weights)`` with shapes ``(batch, hidden_dim)`` and
            ``(batch, timesteps)``.
        """
        scores = self.proj(h).squeeze(-1)  # (batch, timesteps)
        weights = torch.softmax(scores, dim=-1)
        context = torch.bmm(weights.unsqueeze(1), h).squeeze(1)
        return context, weights


class YieldLSTM(nn.Module):
    """Bidirectional LSTM with temporal attention for yield regression.

    Parameters
    ----------
    input_dim : int
        Number of features per timestep.
    hidden_dim : int
        LSTM hidden state size per direction.
    num_layers : int
        Number of stacked LSTM layers.
    dropout : float
        Dropout probability.
    """

    def __init__(
        self,
        input_dim: int = 6,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_dim * 2)
        self.attention = TemporalAttention(hidden_dim * 2)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )
        self.last_attention_weights_: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for ``x`` of shape ``(batch, timesteps, features)``."""
        out, _ = self.lstm(x)
        out = self.norm(out)
        context, weights = self.attention(out)
        self.last_attention_weights_ = weights.detach()
        return self.head(context)


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for ``(batch, timesteps, d_model)`` tensors."""

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)


class YieldTransformer(nn.Module):
    """Transformer encoder with positional encoding and regression head.

    Parameters
    ----------
    input_dim : int
        Number of input features per timestep.
    d_model : int
        Transformer embedding dimension.
    nhead : int
        Number of self-attention heads.
    num_layers : int
        Number of TransformerEncoder layers.
    dim_feedforward : int
        Feedforward network width inside encoder layers.
    dropout : float
        Dropout probability.
    max_len : int
        Maximum supported sequence length.
    """

    def __init__(
        self,
        input_dim: int = 6,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 256,
        dropout: float = 0.2,
        max_len: int = 256,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model=d_model, max_len=max_len, dropout=dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for ``x`` of shape ``(batch, timesteps, features)``."""
        z = self.input_proj(x)
        z = self.pos_encoder(z)
        z = self.encoder(z)
        z = self.norm(z)
        pooled = z.mean(dim=1)
        return self.head(pooled)


class SequenceModelTrainer:
    """Unified trainer for ``YieldLSTM`` and ``YieldTransformer``.

    Parameters
    ----------
    model : nn.Module
        PyTorch sequence model taking ``(batch, timesteps, features)``.
    lr : float
        AdamW learning rate.
    weight_decay : float
        L2 regularization strength.
    device : str or torch.device, optional
        Target compute device.
    """

    def __init__(
        self,
        model: nn.Module,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        self.device = _resolve_device(device)
        self.model = model.to(self.device)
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

                bs = X_batch.size(0)
                total_loss += float(loss.item()) * bs
                n_samples += bs

        return total_loss / max(n_samples, 1)

    def train(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: int = 30,
        patience: int = 7,
    ) -> Dict[str, List[float]]:
        """Train the sequence model with optional early stopping."""
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=0.5, patience=max(1, patience // 2)
        )
        best_val_loss = float("inf")
        best_state: Optional[Dict[str, Any]] = None
        epochs_no_improve = 0

        train_losses: List[float] = []
        val_losses: List[float] = []

        model_name = type(self.model).__name__
        logger.info("Training %s on %s for up to %d epochs", model_name, self.device, epochs)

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
                        "%s Epoch %03d/%03d — train_loss=%.4f | val_loss=%.4f",
                        model_name,
                        epoch,
                        epochs,
                        tr_loss,
                        va_loss,
                    )

                if epochs_no_improve >= patience:
                    logger.info("%s early stopping at epoch %d", model_name, epoch)
                    break
            elif epoch % 5 == 0 or epoch == 1:
                logger.info(
                    "%s Epoch %03d/%03d — train_loss=%.4f",
                    model_name,
                    epoch,
                    epochs,
                    tr_loss,
                )

        if best_state is not None:
            self.model.load_state_dict(best_state)
            logger.info("Restored best %s weights (val_loss=%.4f)", model_name, best_val_loss)

        self.history = {"train_losses": train_losses, "val_losses": val_losses}
        return self.history

    @torch.no_grad()
    def predict(
        self,
        X: Union[np.ndarray, torch.Tensor, DataLoader],
        batch_size: int = 64,
    ) -> np.ndarray:
        """Predict yield for array, tensor, or DataLoader inputs."""
        self.model.eval()
        preds_list: List[np.ndarray] = []

        if isinstance(X, DataLoader):
            for batch in X:
                inputs = batch[0] if isinstance(batch, (list, tuple)) else batch
                inputs = inputs.to(self.device, dtype=torch.float32)
                preds_list.append(self.model(inputs).view(-1).cpu().numpy())
        else:
            tensor_x = (
                X if isinstance(X, torch.Tensor) else torch.as_tensor(X, dtype=torch.float32)
            )
            loader = DataLoader(TensorDataset(tensor_x), batch_size=batch_size, shuffle=False)
            for (inputs,) in loader:
                inputs = inputs.to(self.device, dtype=torch.float32)
                preds_list.append(self.model(inputs).view(-1).cpu().numpy())

        return np.concatenate(preds_list, axis=0)

    @torch.no_grad()
    def evaluate(self, test_loader: DataLoader) -> Dict[str, float]:
        """Evaluate the sequence model on a test DataLoader."""
        self.model.eval()
        y_true_list: List[np.ndarray] = []
        y_pred_list: List[np.ndarray] = []

        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(self.device, dtype=torch.float32)
            preds = self.model(X_batch).view(-1).cpu().numpy()
            y_pred_list.append(preds)
            y_true_list.append(y_batch.view(-1).cpu().numpy())

        metrics = _regression_metrics(
            np.concatenate(y_true_list, axis=0),
            np.concatenate(y_pred_list, axis=0),
        )
        logger.info(
            "%s evaluation — R2: %.4f | RMSE: %.4f | MAE: %.4f | MAPE: %.2f%%",
            type(self.model).__name__,
            metrics["r2"],
            metrics["rmse"],
            metrics["mae"],
            metrics["mape"],
        )
        return metrics
