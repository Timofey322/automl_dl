"""MASTER-style encoder: own window, then attention across the four indices."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class MasterResidual(nn.Module):
    def __init__(self, window: int, d_model: int = 64, n_heads: int = 4) -> None:
        super().__init__()
        self.window = window
        self.step = nn.Linear(3, d_model)
        self.position = nn.Parameter(torch.zeros(1, window, d_model))
        time_layer = nn.TransformerEncoderLayer(
            d_model, n_heads, d_model * 4, 0.1, "gelu", batch_first=True, norm_first=True
        )
        cross_layer = nn.TransformerEncoderLayer(
            d_model, n_heads, d_model * 4, 0.1, "gelu", batch_first=True, norm_first=True
        )
        self.time = nn.TransformerEncoder(time_layer, 1, enable_nested_tensor=False)
        self.cross = nn.TransformerEncoder(cross_layer, 1, enable_nested_tensor=False)
        self.gate = nn.Linear(4, 3)
        self.head = nn.Linear(d_model, 1)
        nn.init.normal_(self.position, std=0.02)

    def forward(self, values: Tensor, market: Tensor) -> Tensor:
        # values: [batch, 12, window] -> per asset [batch, 4, window, 3]
        batch = values.shape[0]
        ret, spread, volume = values[:, 0:4], values[:, 4:8], values[:, 8:12]
        steps = torch.stack((ret, spread, volume), dim=-1)
        gate = torch.sigmoid(self.gate(market))[:, None, None, :]
        steps = steps * gate
        hidden = self.step(steps.reshape(batch * 4, self.window, 3)) + self.position
        hidden = self.time(hidden)[:, -1].reshape(batch, 4, -1)
        hidden = self.cross(hidden)
        return self.head(hidden).squeeze(-1)
