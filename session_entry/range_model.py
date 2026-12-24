"""iTransformer encoder that corrects yesterday's up and down excursions."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from model import ITransformerDecision


class ITransformerRange(ITransformerDecision):
    """Forecast session width and a signed side, in basis points.

    The width head predicts the up and down excursions. The side head predicts
    up minus down, so its sign can change from session to session. The side
    head starts at zero: a zero forecast means the side is not yet chosen.
    """

    def __init__(self, window: int, **kwargs) -> None:
        super().__init__(window, **kwargs)
        self.range_head = nn.Linear(self.head.in_features, 2)
        nn.init.zeros_(self.range_head.weight)
        nn.init.zeros_(self.range_head.bias)
        self.side_head = nn.Linear(self.head.in_features, 1)
        nn.init.zeros_(self.side_head.weight)
        nn.init.zeros_(self.side_head.bias)

    def encode_assets(self, values: Tensor) -> Tensor:
        if values.ndim != 3 or values.shape[1] != self.n_tokens or values.shape[2] != self.window:
            raise ValueError(
                f"Expected [batch, {self.n_tokens}, {self.window}], got {tuple(values.shape)}"
            )
        hidden = self.norm(self.embed(values))
        if self.cross_attention:
            hidden = self.encoder(hidden)
        hidden = self.head_norm(hidden)
        return hidden[:, : self.n_assets, :]

    def forward(self, values: Tensor) -> Tensor:
        return self.range_head(self.encode_assets(values))

    def forward_parts(self, values: Tensor) -> tuple[Tensor, Tensor]:
        hidden = self.encode_assets(values)
        width = self.range_head(hidden)
        side = self.side_head(hidden).squeeze(-1)
        return width, side
