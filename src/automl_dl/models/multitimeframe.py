from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class PatchEncoder(nn.Module):
    def __init__(
        self,
        *,
        context_length: int,
        patch_length: int,
        input_features: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if context_length % patch_length:
            raise ValueError("context_length must be divisible by patch_length")
        self.context_length = context_length
        self.patch_length = patch_length
        self.input_features = input_features
        self.n_patches = context_length // patch_length

        self.projection = nn.Linear(input_features * patch_length, d_model)
        self.position = nn.Parameter(torch.zeros(1, self.n_patches, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=n_layers,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(d_model)
        nn.init.normal_(self.position, std=0.02)

    def forward(self, values: Tensor) -> Tensor:
        expected = (self.context_length, self.input_features)
        if values.ndim != 3 or tuple(values.shape[1:]) != expected:
            raise ValueError(
                f"Expected [batch, {expected[0]}, {expected[1]}], got {tuple(values.shape)}"
            )
        patches = values.unfold(dimension=1, size=self.patch_length, step=self.patch_length)
        patches = patches.reshape(values.shape[0], self.n_patches, -1)
        encoded = self.projection(patches) + self.position
        encoded = self.encoder(encoded)
        return cast(Tensor, self.norm(encoded.mean(dim=1)))


class MultiTimeframePatchTransformer(nn.Module):
    """Patch encoders with learned timeframe fusion and multi-task output heads."""

    def __init__(
        self,
        *,
        context_lengths: Mapping[str, int],
        patch_lengths: Mapping[str, int],
        input_features: int,
        horizons: Sequence[int],
        quantiles: Sequence[float] = (0.1, 0.5, 0.9),
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if set(context_lengths) != set(patch_lengths):
            raise ValueError("context_lengths and patch_lengths must have identical timeframes")
        if not horizons:
            raise ValueError("At least one horizon is required")
        if tuple(sorted(quantiles)) != tuple(quantiles):
            raise ValueError("quantiles must be sorted")

        self.timeframes = tuple(context_lengths)
        self.horizons = tuple(horizons)
        self.quantiles = tuple(quantiles)
        self.encoders = nn.ModuleDict(
            {
                timeframe: PatchEncoder(
                    context_length=context_lengths[timeframe],
                    patch_length=patch_lengths[timeframe],
                    input_features=input_features,
                    d_model=d_model,
                    n_heads=n_heads,
                    n_layers=n_layers,
                    dropout=dropout,
                )
                for timeframe in self.timeframes
            }
        )
        self.gate = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        self.shared = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        horizon_count = len(self.horizons)
        self.direction_head = nn.Linear(d_model, 3)
        self.quantile_head = nn.Linear(d_model, horizon_count * len(self.quantiles))
        self.volatility_head = nn.Linear(d_model, horizon_count)
        self.excursion_head = nn.Linear(d_model, horizon_count * 2)

    def forward(self, inputs: Mapping[str, Tensor]) -> dict[str, Tensor]:
        missing = set(self.timeframes).difference(inputs)
        if missing:
            raise ValueError(f"Missing timeframe inputs: {sorted(missing)}")

        embeddings = torch.stack(
            [self.encoders[timeframe](inputs[timeframe]) for timeframe in self.timeframes],
            dim=1,
        )
        timeframe_weights = torch.softmax(self.gate(embeddings), dim=1)
        fused = (embeddings * timeframe_weights).sum(dim=1)
        shared = self.shared(fused)
        batch_size = shared.shape[0]

        return {
            "direction_logits": self.direction_head(shared),
            "return_quantiles": self.quantile_head(shared).view(
                batch_size, len(self.horizons), len(self.quantiles)
            ),
            "volatility": F.softplus(self.volatility_head(shared)),
            "excursions": self.excursion_head(shared).view(
                batch_size, len(self.horizons), 2
            ),
            "timeframe_weights": timeframe_weights.squeeze(-1),
        }


def quantile_loss(prediction: Tensor, target: Tensor, quantiles: Sequence[float]) -> Tensor:
    if prediction.shape[:-1] != target.shape:
        raise ValueError("target shape must equal prediction shape without quantile axis")
    levels = prediction.new_tensor(quantiles)
    error = target.unsqueeze(-1) - prediction
    return torch.maximum(levels * error, (levels - 1.0) * error).mean()


def multi_task_loss(
    outputs: Mapping[str, Tensor],
    *,
    direction: Tensor,
    returns: Tensor,
    volatility: Tensor,
    excursions: Tensor,
    quantiles: Sequence[float],
) -> Tensor:
    direction_loss = F.cross_entropy(outputs["direction_logits"], direction)
    returns_loss = quantile_loss(outputs["return_quantiles"], returns, quantiles)
    volatility_loss = F.smooth_l1_loss(outputs["volatility"], volatility)
    excursion_loss = F.smooth_l1_loss(outputs["excursions"], excursions)
    return direction_loss + returns_loss + 0.25 * volatility_loss + 0.25 * excursion_loss
