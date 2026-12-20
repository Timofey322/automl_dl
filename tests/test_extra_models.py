from __future__ import annotations

import torch

from automl_dl.models import (
    SequenceLSTMModel,
    TemporalTransformerModel,
    sequence_lstm_loss,
    temporal_transformer_loss,
)


def test_temporal_transformer_forward() -> None:
    model = TemporalTransformerModel(
        context_length=16,
        input_features=5,
        d_model=32,
        n_heads=4,
        n_layers=2,
    )
    x = torch.randn(3, 16, 5)
    out = model(x)
    assert out["direction_logits"].shape == (3, 3)
    assert out["return_quantiles"].shape == (3, 3)
    loss = temporal_transformer_loss(
        out,
        direction=torch.tensor([0, 1, 2]),
        future_return=torch.randn(3),
        quantiles=(0.1, 0.5, 0.9),
    )
    assert torch.isfinite(loss)


def test_sequence_lstm_forward() -> None:
    model = SequenceLSTMModel(input_features=5, hidden_size=32, n_layers=2)
    x = torch.randn(3, 16, 5)
    out = model(x)
    assert out["direction_logits"].shape == (3, 3)
    loss = sequence_lstm_loss(
        out,
        direction=torch.tensor([0, 1, 2]),
        future_return=torch.randn(3),
        quantiles=(0.1, 0.5, 0.9),
    )
    assert torch.isfinite(loss)
