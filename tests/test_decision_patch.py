from __future__ import annotations

import torch

from automl_dl.models import DecisionPatchModel, decision_patch_loss


def test_decision_patch_shapes_and_loss() -> None:
    model = DecisionPatchModel(
        context_length=16,
        patch_length=4,
        input_features=5,
        d_model=32,
        n_heads=4,
        n_layers=1,
    )
    x = torch.randn(4, 16, 5)
    out = model(x)
    assert out["direction_logits"].shape == (4, 3)
    assert out["return_quantiles"].shape == (4, 3)
    loss = decision_patch_loss(
        out,
        direction=torch.tensor([0, 1, 2, 1]),
        future_return=torch.randn(4),
        quantiles=(0.1, 0.5, 0.9),
    )
    assert torch.isfinite(loss)
