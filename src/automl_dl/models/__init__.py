"""Forecasting models and shared loss functions."""

from automl_dl.models.baseline import GradientBoostingBaseline
from automl_dl.models.decision_patch import DecisionPatchModel, decision_patch_loss
from automl_dl.models.multitimeframe import (
    MultiTimeframePatchTransformer,
    multi_task_loss,
)
from automl_dl.models.sequence_lstm import SequenceLSTMModel, sequence_lstm_loss
from automl_dl.models.temporal_transformer import (
    TemporalTransformerModel,
    temporal_transformer_loss,
)

__all__ = [
    "DecisionPatchModel",
    "GradientBoostingBaseline",
    "MultiTimeframePatchTransformer",
    "SequenceLSTMModel",
    "TemporalTransformerModel",
    "decision_patch_loss",
    "multi_task_loss",
    "sequence_lstm_loss",
    "temporal_transformer_loss",
]
