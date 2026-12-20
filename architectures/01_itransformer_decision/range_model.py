"""iTransformer encoder that corrects yesterday's up and down excursions."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from model import ITransformerDecision


class ITransformerRange(ITransformerDecision):
    """Forecast a correction to yesterday's up and down excursions, in basis points.

    The correction starts at zero, so the first forecast equals yesterday.
    Direction is the larger reconstructed excursion. Strength is that excursion.
    """

    def __init__(self, window: int, **kwargs) -> None:
        super().__init__(window, **kwargs)
        self.range_head = nn.Linear(self.head.in_features, 2)
        nn.init.zeros_(self.range_head.weight)
        nn.init.zeros_(self.range_head.bias)

    def forward(self, values: Tensor) -> Tensor:
        if values.ndim != 3 or values.shape[1] != self.n_tokens or values.shape[2] != self.window:
            raise ValueError(
                f"Expected [batch, {self.n_tokens}, {self.window}], got {tuple(values.shape)}"
            )
        hidden = self.norm(self.embed(values))
        if self.cross_attention:
            hidden = self.encoder(hidden)
        hidden = self.head_norm(hidden)
        return self.range_head(hidden[:, : self.n_assets, :])
