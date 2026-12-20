"""Fixed SMT and barrier rules. See PLAN.txt."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "raw" / "dukascopy"
RUN_DIR = Path(__file__).resolve().parent / "runs"

ASSETS: tuple[str, ...] = ("usa500", "usatech", "usa30", "ussc2000")

SWING = 3
PAIR_TOLERANCE = 1
TAKE_R = 1.5
BE_R = 1.0
MAX_BARS = 120
MIN_R_SPREADS = 3.0
WINDOW = 128
TRAIN_FRACTION = 0.60
VAL_FRACTION = 0.20
START = "2020-01-01"
SEED = 0
EPOCHS = 8
PATIENCE = 2
BATCH = 256
LR = 1e-3
