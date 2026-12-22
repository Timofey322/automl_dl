"""iTransformer over variate tokens, with a position on each index."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class ITransformerDecision(nn.Module):
    """Each channel of the window is one token. Attention mixes the tokens.

    The first `n_assets` tokens are the scaled log returns. The position head
    reads only those tokens. Spread and volume tokens affect a position only
    through attention. With `cross_attention=False` the head sees its own
    return window and nothing else. That is the ablation in PLAN.txt.
    """

    def __init__(
        self,
        window: int,
        *,
        n_tokens: int = 12,
        n_assets: int = 4,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1,
        cross_attention: bool = True,
    ) -> None:
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if n_tokens < n_assets:
            raise ValueError("need at least one token per asset")
        self.window = window
        self.n_tokens = n_tokens
        self.n_assets = n_assets
        self.cross_attention = cross_attention
        self.embed = nn.Linear(window, d_model)
        self.norm = nn.LayerNorm(d_model)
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
        self.head_norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.head = nn.Linear(d_model, 1)
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)

    def forward(self, values: Tensor) -> Tensor:
        """values: [batch, n_tokens, window] -> positions [batch, n_assets] in (-1, 1)."""
        if values.ndim != 3 or values.shape[1] != self.n_tokens or values.shape[2] != self.window:
            raise ValueError(
                f"Expected [batch, {self.n_tokens}, {self.window}], got {tuple(values.shape)}"
            )
        hidden = self.norm(self.embed(values))
        if self.cross_attention:
            hidden = self.encoder(hidden)
        hidden = self.head_norm(hidden)
        scores = self.head(hidden[:, : self.n_assets, :]).squeeze(-1)
        return torch.tanh(scores)
