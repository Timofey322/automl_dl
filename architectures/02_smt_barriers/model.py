"""iTransformer that returns one take probability per event window."""

from __future__ import annotations

from torch import Tensor, nn


class TakePass(nn.Module):
    def __init__(
        self, window: int, n_tokens: int = 12, d_model: int = 64, n_heads: int = 4
    ) -> None:
        super().__init__()
        self.window = window
        self.n_tokens = n_tokens
        self.embed = nn.Linear(window, d_model)
        self.norm = nn.LayerNorm(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, 1)

    def forward(self, values: Tensor) -> Tensor:
        hidden = self.encoder(self.norm(self.embed(values)))
        return self.head(hidden.mean(dim=1)).squeeze(-1)
