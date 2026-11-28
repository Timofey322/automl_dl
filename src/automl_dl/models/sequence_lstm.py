"""LSTM sequence model for decision-time ablation baselines."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from automl_dl.models.multitimeframe import quantile_loss


class SequenceLSTMModel(nn.Module):
    def __init__(
        self,
        *,
        input_features: int,
        quantiles: Sequence[float] = (0.1, 0.5, 0.9),
        hidden_size: int = 64,
        n_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.quantiles = tuple(quantiles)
        self.lstm = nn.LSTM(
            input_size=input_features,
            hidden_size=hidden_size,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.direction_head = nn.Linear(hidden_size, 3)
        self.quantile_head = nn.Linear(hidden_size, len(self.quantiles))

    def forward(self, values: Tensor) -> dict[str, Tensor]:
        encoded, _ = self.lstm(values)
        emb = encoded[:, -1, :]
        return {
            "direction_logits": self.direction_head(emb),
            "return_quantiles": self.quantile_head(emb),
        }


def sequence_lstm_loss(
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
