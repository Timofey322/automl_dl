"""Compact single-timeframe PatchTST head for ablation experiments."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from automl_dl.models.multitimeframe import PatchEncoder, quantile_loss


class DecisionPatchModel(nn.Module):
    """Patch encoder on one decision timeframe + direction/quantile heads."""

    def __init__(
        self,
        *,
        context_length: int,
        patch_length: int,
        input_features: int,
        quantiles: Sequence[float] = (0.1, 0.5, 0.9),
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.quantiles = tuple(quantiles)
        self.encoder = PatchEncoder(
            context_length=context_length,
            patch_length=patch_length,
            input_features=input_features,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            dropout=dropout,
        )
        self.direction_head = nn.Linear(d_model, 3)
        self.quantile_head = nn.Linear(d_model, len(self.quantiles))

    def forward(self, values: Tensor) -> dict[str, Tensor]:
        emb = self.encoder(values)
        return {
            "direction_logits": self.direction_head(emb),
            "return_quantiles": self.quantile_head(emb),
        }


def decision_patch_loss(
    outputs: dict[str, Tensor],
    *,
    direction: Tensor,
    future_return: Tensor,
    quantiles: Sequence[float],
) -> Tensor:
    direction_loss = F.cross_entropy(outputs["direction_logits"], direction)
    # quantile_loss expects target shape matching prediction without last axis
    q_loss = quantile_loss(
        outputs["return_quantiles"].unsqueeze(1),
        future_return.view(-1, 1),
        quantiles,
    )
    return direction_loss + q_loss
