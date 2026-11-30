"""
FasalDrishti WS4 — Multi-Modal Sentinel-1 + Sentinel-2 + Weather Fusion
======================================================================

Implements three multi-modal fusion architectures for soybean yield prediction:
1. ``EarlyFusion`` — feature-level concatenation before a shared sequence encoder.
2. ``LateFusion`` — modality-specific encoders fused at the decision/embedding level.
3. ``CrossAttentionFusion`` — separate S1 & S2 encoders with bidirectional
   multi-head cross-attention and a joint regression head.
"""

from __future__ import annotations

import copy
import logging
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)

FusionType = Literal["early", "late", "cross_attention"]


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


class _ModalityEncoder(nn.Module):
    """Lightweight GRU-based temporal encoder for a single sensor stream."""

    def __init__(
        self,
        in_dim: int,
        embed_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.proj = nn.Linear(in_dim, embed_dim)
        self.gru = nn.GRU(
            input_size=embed_dim,
            hidden_size=embed_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode ``(batch, timesteps, in_dim)`` -> ``(batch, timesteps, embed_dim)``."""
        h = torch.relu(self.proj(x))
        out, _ = self.gru(h)
        return self.norm(out)


class EarlyFusion(nn.Module):
    """Early (input-level) fusion of S1, S2, and optional weather time-series.

    Concatenates all modalities along the feature axis at every timestep
    before feeding into a shared temporal encoder and regression head.
    """

    def __init__(
        self,
        s1_dim: int = 2,
        s2_dim: int = 6,
        weather_dim: int = 3,
        embed_dim: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        total_dim = s1_dim + s2_dim + max(weather_dim, 0)
        self.encoder = _ModalityEncoder(total_dim, embed_dim=embed_dim, dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(embed_dim, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(
        self,
        s1: torch.Tensor,
        s2: torch.Tensor,
        weather: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        parts = [s1, s2] if weather is None else [s1, s2, weather]
        fused = torch.cat(parts, dim=-1)
        encoded = self.encoder(fused)
        pooled = encoded.mean(dim=1)
        return self.head(pooled)


class LateFusion(nn.Module):
    """Late (decision-level) fusion with separate modality encoders and learned gating."""

    def __init__(
        self,
        s1_dim: int = 2,
        s2_dim: int = 6,
        weather_dim: int = 3,
        embed_dim: int = 64,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.has_weather = weather_dim > 0
        self.s1_encoder = _ModalityEncoder(s1_dim, embed_dim=embed_dim, dropout=dropout)
        self.s2_encoder = _ModalityEncoder(s2_dim, embed_dim=embed_dim, dropout=dropout)

        self.s1_head = nn.Linear(embed_dim, 1)
        self.s2_head = nn.Linear(embed_dim, 1)

        n_streams = 2
        if self.has_weather:
            self.weather_encoder = _ModalityEncoder(weather_dim, embed_dim=embed_dim, dropout=dropout)
            self.weather_head = nn.Linear(embed_dim, 1)
            n_streams = 3

        self.gate = nn.Sequential(
            nn.Linear(embed_dim * n_streams, n_streams),
            nn.Softmax(dim=-1),
        )
        self.residual_head = nn.Sequential(
            nn.Linear(embed_dim * n_streams, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(
        self,
        s1: torch.Tensor,
        s2: torch.Tensor,
        weather: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        z_s1 = self.s1_encoder(s1).mean(dim=1)
        z_s2 = self.s2_encoder(s2).mean(dim=1)

        preds = [self.s1_head(z_s1), self.s2_head(z_s2)]
        embeds = [z_s1, z_s2]

        if self.has_weather and weather is not None:
            z_w = self.weather_encoder(weather).mean(dim=1)
            preds.append(self.weather_head(z_w))
            embeds.append(z_w)

        concat_embeds = torch.cat(embeds, dim=-1)
        weights = self.gate(concat_embeds)  # (batch, n_streams)
        stacked_preds = torch.cat(preds, dim=-1)  # (batch, n_streams)
        weighted_pred = (weights * stacked_preds).sum(dim=-1, keepdim=True)
        return weighted_pred + 0.1 * self.residual_head(concat_embeds)


class CrossAttentionFusion(nn.Module):
    """Cross-attention fusion between Sentinel-1 (SAR) and Sentinel-2 (optical).

    Separate S1 and S2 temporal encoders exchange information via bidirectional
    multi-head cross-attention, optionally conditioned on weather embeddings,
    followed by a joint regression head.
    """

    def __init__(
        self,
        s1_dim: int = 2,
        s2_dim: int = 6,
        weather_dim: int = 3,
        embed_dim: int = 64,
        num_heads: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.has_weather = weather_dim > 0
        self.s1_encoder = _ModalityEncoder(s1_dim, embed_dim=embed_dim, dropout=dropout)
        self.s2_encoder = _ModalityEncoder(s2_dim, embed_dim=embed_dim, dropout=dropout)

        self.s1_to_s2_attn = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.s2_to_s1_attn = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.norm_s1 = nn.LayerNorm(embed_dim)
        self.norm_s2 = nn.LayerNorm(embed_dim)

        joint_dim = embed_dim * 2
        if self.has_weather:
            self.weather_encoder = _ModalityEncoder(weather_dim, embed_dim=embed_dim, dropout=dropout)
            joint_dim += embed_dim

        self.joint_head = nn.Sequential(
            nn.Linear(joint_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(
        self,
        s1: torch.Tensor,
        s2: torch.Tensor,
        weather: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h_s1 = self.s1_encoder(s1)
        h_s2 = self.s2_encoder(s2)

        # Cross-attention: S1 queries S2, and S2 queries S1
        s1_attended, _ = self.s1_to_s2_attn(query=h_s1, key=h_s2, value=h_s2)
        s2_attended, _ = self.s2_to_s1_attn(query=h_s2, key=h_s1, value=h_s1)

        h_s1_fused = self.norm_s1(h_s1 + s1_attended).mean(dim=1)
        h_s2_fused = self.norm_s2(h_s2 + s2_attended).mean(dim=1)

        joint_parts = [h_s1_fused, h_s2_fused]
        if self.has_weather and weather is not None:
            h_w = self.weather_encoder(weather).mean(dim=1)
            joint_parts.append(h_w)

        joint = torch.cat(joint_parts, dim=-1)
        return self.joint_head(joint)


class FusionTrainer:
    """Trainer and benchmarking utility for multi-modal yield fusion models."""

    def __init__(
        self,
        device: Optional[Union[str, torch.device]] = None,
        embed_dim: int = 64,
        dropout: float = 0.2,
    ) -> None:
        self.device = _resolve_device(device)
        self.embed_dim = embed_dim
        self.dropout = dropout
        self.model: Optional[nn.Module] = None
        self.fusion_type: Optional[FusionType] = None
        self.history: Dict[str, List[float]] = {"train_losses": [], "val_losses": []}

    def _build_model(
        self,
        fusion_type: FusionType,
        s1_dim: int,
        s2_dim: int,
        weather_dim: int,
    ) -> nn.Module:
        if fusion_type == "early":
            return EarlyFusion(
                s1_dim=s1_dim,
                s2_dim=s2_dim,
                weather_dim=weather_dim,
                embed_dim=self.embed_dim * 2,
                dropout=self.dropout,
            )
        if fusion_type == "late":
            return LateFusion(
                s1_dim=s1_dim,
                s2_dim=s2_dim,
                weather_dim=weather_dim,
                embed_dim=self.embed_dim,
                dropout=self.dropout,
            )
        if fusion_type == "cross_attention":
            return CrossAttentionFusion(
                s1_dim=s1_dim,
                s2_dim=s2_dim,
                weather_dim=weather_dim,
                embed_dim=self.embed_dim,
                dropout=self.dropout,
            )
        raise ValueError(f"Unknown fusion_type: {fusion_type}")

    @staticmethod
    def _to_tensor(arr: Optional[Union[np.ndarray, torch.Tensor]]) -> Optional[torch.Tensor]:
        if arr is None:
            return None
        if isinstance(arr, torch.Tensor):
            return arr.to(dtype=torch.float32)
        return torch.as_tensor(arr, dtype=torch.float32)

    def train(
        self,
        s1_data: Union[np.ndarray, torch.Tensor],
        s2_data: Union[np.ndarray, torch.Tensor],
        weather_data: Optional[Union[np.ndarray, torch.Tensor]],
        yields: Union[np.ndarray, torch.Tensor],
        fusion_type: FusionType = "cross_attention",
        epochs: int = 30,
        batch_size: int = 32,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        val_split: float = 0.2,
        patience: int = 7,
    ) -> Dict[str, List[float]]:
        """Train a selected fusion architecture on multi-modal parcel arrays."""
        s1_t = self._to_tensor(s1_data)
        s2_t = self._to_tensor(s2_data)
        w_t = self._to_tensor(weather_data)
        y_t = self._to_tensor(yields).view(-1, 1)

        assert s1_t is not None and s2_t is not None
        s1_dim = s1_t.shape[-1]
        s2_dim = s2_t.shape[-1]
        weather_dim = w_t.shape[-1] if w_t is not None else 0

        self.fusion_type = fusion_type
        self.model = self._build_model(fusion_type, s1_dim, s2_dim, weather_dim).to(self.device)

        n_samples = s1_t.shape[0]
        n_val = max(1, int(n_samples * val_split)) if val_split > 0 and n_samples > 4 else 0
        perm = torch.randperm(n_samples)
        val_idx = perm[:n_val]
        tr_idx = perm[n_val:]

        def _make_loader(idx: torch.Tensor, shuffle: bool) -> DataLoader:
            tensors = [s1_t[idx], s2_t[idx]]
            if w_t is not None:
                tensors.append(w_t[idx])
            tensors.append(y_t[idx])
            return DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=shuffle)

        train_loader = _make_loader(tr_idx, shuffle=True)
        val_loader = _make_loader(val_idx, shuffle=False) if n_val > 0 else None

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        criterion = nn.MSELoss()

        best_val_loss = float("inf")
        best_state: Optional[Dict[str, Any]] = None
        no_improve = 0
        train_losses: List[float] = []
        val_losses: List[float] = []

        logger.info("Training %s fusion for up to %d epochs", fusion_type, epochs)
        for epoch in range(1, epochs + 1):
            self.model.train()
            tr_loss_sum, tr_count = 0.0, 0
            for batch in train_loader:
                s1_b = batch[0].to(self.device)
                s2_b = batch[1].to(self.device)
                w_b = batch[2].to(self.device) if w_t is not None else None
                y_b = batch[-1].to(self.device)

                optimizer.zero_grad()
                preds = self.model(s1_b, s2_b, w_b)
                loss = criterion(preds, y_b)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()

                bs = s1_b.size(0)
                tr_loss_sum += float(loss.item()) * bs
                tr_count += bs

            tr_loss = tr_loss_sum / max(tr_count, 1)
            train_losses.append(tr_loss)

            if val_loader is not None:
                self.model.eval()
                va_loss_sum, va_count = 0.0, 0
                with torch.no_grad():
                    for batch in val_loader:
                        s1_b = batch[0].to(self.device)
                        s2_b = batch[1].to(self.device)
                        w_b = batch[2].to(self.device) if w_t is not None else None
                        y_b = batch[-1].to(self.device)
                        preds = self.model(s1_b, s2_b, w_b)
                        loss = criterion(preds, y_b)
                        bs = s1_b.size(0)
                        va_loss_sum += float(loss.item()) * bs
                        va_count += bs
                va_loss = va_loss_sum / max(va_count, 1)
                val_losses.append(va_loss)

                if va_loss < best_val_loss - 1e-6:
                    best_val_loss = va_loss
                    best_state = copy.deepcopy(self.model.state_dict())
                    no_improve = 0
                else:
                    no_improve += 1

                if no_improve >= patience:
                    logger.info("%s fusion early stopping at epoch %d", fusion_type, epoch)
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)

        self.history = {"train_losses": train_losses, "val_losses": val_losses}
        return self.history

    @torch.no_grad()
    def predict(
        self,
        s1_data: Union[np.ndarray, torch.Tensor],
        s2_data: Union[np.ndarray, torch.Tensor],
        weather_data: Optional[Union[np.ndarray, torch.Tensor]] = None,
        batch_size: int = 64,
    ) -> np.ndarray:
        """Predict yield from multi-modal inputs."""
        if self.model is None:
            raise RuntimeError("No trained fusion model available. Call train() first.")
        self.model.eval()

        s1_t = self._to_tensor(s1_data)
        s2_t = self._to_tensor(s2_data)
        w_t = self._to_tensor(weather_data)
        assert s1_t is not None and s2_t is not None

        tensors = [s1_t, s2_t] + ([w_t] if w_t is not None else [])
        loader = DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=False)
        preds_list: List[np.ndarray] = []

        for batch in loader:
            s1_b = batch[0].to(self.device)
            s2_b = batch[1].to(self.device)
            w_b = batch[2].to(self.device) if w_t is not None else None
            preds_list.append(self.model(s1_b, s2_b, w_b).view(-1).cpu().numpy())

        return np.concatenate(preds_list, axis=0)

    def evaluate(
        self,
        s1_data: Union[np.ndarray, torch.Tensor],
        s2_data: Union[np.ndarray, torch.Tensor],
        weather_data: Optional[Union[np.ndarray, torch.Tensor]],
        yields: Union[np.ndarray, torch.Tensor],
    ) -> Dict[str, float]:
        """Evaluate the trained fusion model on held-out multi-modal data."""
        y_pred = self.predict(s1_data, s2_data, weather_data)
        y_true = np.asarray(yields, dtype=np.float64).ravel()
        return _regression_metrics(y_true, y_pred)

    def compare_fusion_methods(
        self,
        s1_data: Union[np.ndarray, torch.Tensor],
        s2_data: Union[np.ndarray, torch.Tensor],
        weather_data: Optional[Union[np.ndarray, torch.Tensor]],
        yields: Union[np.ndarray, torch.Tensor],
        epochs: int = 30,
        test_fraction: float = 0.2,
        methods: Sequence[FusionType] = ("early", "late", "cross_attention"),
        seed: int = 42,
    ) -> pd.DataFrame:
        """Train and benchmark all fusion architectures on a shared train/test split."""
        rng = np.random.default_rng(seed)
        n = len(yields)
        idx = rng.permutation(n)
        n_test = max(1, int(n * test_fraction))
        test_idx, train_idx = idx[:n_test], idx[n_test:]

        s1_arr = np.asarray(s1_data)
        s2_arr = np.asarray(s2_data)
        w_arr = np.asarray(weather_data) if weather_data is not None else None
        y_arr = np.asarray(yields)

        rows: List[Dict[str, Any]] = []
        for method in methods:
            self.train(
                s1_data=s1_arr[train_idx],
                s2_data=s2_arr[train_idx],
                weather_data=w_arr[train_idx] if w_arr is not None else None,
                yields=y_arr[train_idx],
                fusion_type=method,
                epochs=epochs,
            )
            metrics = self.evaluate(
                s1_data=s1_arr[test_idx],
                s2_data=s2_arr[test_idx],
                weather_data=w_arr[test_idx] if w_arr is not None else None,
                yields=y_arr[test_idx],
            )
            rows.append({"fusion_type": method, **metrics})
            logger.info("Fusion benchmark [%s] -> %s", method, metrics)

        return pd.DataFrame(rows).sort_values("rmse", ascending=True).reset_index(drop=True)
