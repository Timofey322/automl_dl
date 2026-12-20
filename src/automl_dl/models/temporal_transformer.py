"""Vanilla temporal Transformer encoder for decision-time sequences."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from automl_dl.models.multitimeframe import quantile_loss


class TemporalTransformerModel(nn.Module):
    """Per-step projection + TransformerEncoder + direction/quantile heads.

    Complements PatchTST-style patching: attends over raw timesteps instead of patches.
    """

    def __init__(
        self,
        *,
        context_length: int,
        input_features: int,
        quantiles: Sequence[float] = (0.1, 0.5, 0.9),
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.context_length = context_length
        self.input_features = input_features
        self.quantiles = tuple(quantiles)

        self.input_proj = nn.Linear(input_features, d_model)
        self.position = nn.Parameter(torch.zeros(1, context_length, d_model))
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
            layer, num_layers=n_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(d_model)
        self.direction_head = nn.Linear(d_model, 3)
        self.quantile_head = nn.Linear(d_model, len(self.quantiles))
        nn.init.normal_(self.position, std=0.02)

    def forward(self, values: Tensor) -> dict[str, Tensor]:
        expected = (self.context_length, self.input_features)
        if values.ndim != 3 or tuple(values.shape[1:]) != expected:
            raise ValueError(
                f"Expected [batch, {expected[0]}, {expected[1]}], got {tuple(values.shape)}"
            )
        x = self.input_proj(values) + self.position
        x = self.norm(self.encoder(x))
        # Use last timestep (causal decision) rather than mean pool.
        emb = x[:, -1, :]
        return {
            "direction_logits": self.direction_head(emb),
            "return_quantiles": self.quantile_head(emb),
        }


def temporal_transformer_loss(
    outputs: dict[str, Tensor],
    *,
    direction: Tensor,
    future_return: Tensor,
    quantiles: Sequence[float],
) -> Tensor:
    direction_loss = F.cross_entropy(outputs["direction_logits"], direction)
    q_loss = quantile_loss(
        outputs["return_quantiles"].unsqueeze(1),
        future_return.view(-1, 1),
        quantiles,
    )
    return direction_loss + q_loss
