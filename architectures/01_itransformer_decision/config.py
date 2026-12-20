"""Fixed choices for the first architecture. See PLAN.txt before changing them."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "raw" / "dukascopy"
RUN_DIR = Path(__file__).resolve().parent / "runs"

ASSETS: tuple[str, ...] = ("usa500", "usatech", "usa30", "ussc2000")
ASSET_NAMES: tuple[str, ...] = ("SPX", "NDX", "DJI", "RUT")


@dataclass(frozen=True)
class Config:
    window: int = 1335
    stride: int = 15
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    dropout: float = 0.1
    batch: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    vol_span: int = 1335
    gap_break_minutes: int = 5 * 24 * 60
    # Fractions of the calendar span of the open-minute panel, from the first bar.
    train_fraction: float = 0.60
    val_fraction: float = 0.20
    test_fraction: float = 0.20
    # Fine-tune again after each slice of this length. The slice is a share of the test.
    finetune_fraction: float = 0.05
    eval_stride: int = 15
    cost_spreads: float = 1.0
    clip: float = 10.0
    epochs: int = 6
    patience: int = 2
    search_trials: int = 50
    finetune_epochs: int = 1
    finetune_lr_scale: float = 0.1
    seed: int = 0
    cross_attention: bool = True
    start: str = "2020-01-01"
