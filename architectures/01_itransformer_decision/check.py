"""Checks that do not read the Dukascopy files."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import ASSETS, Config  # noqa: E402
from loss import book_return, trade_loss  # noqa: E402
from model import ITransformerDecision  # noqa: E402

from data import is_open, iter_samples  # noqa: E402


def check_calendar() -> None:
    stamps = pd.date_range(
        "2025-06-11 16:10", "2025-06-11 18:02", freq="min", tz="America/New_York"
    )
    open_ = is_open(stamps)
    by_minute = {stamp.strftime("%H:%M"): flag for stamp, flag in zip(stamps, open_, strict=True)}
    assert by_minute["16:14"]
    assert not by_minute["16:15"]
    assert not by_minute["17:59"]
    assert by_minute["18:00"]
    saturday = pd.date_range("2025-06-14 12:00", periods=3, freq="min", tz="America/New_York")
    assert not is_open(saturday).any()
    sunday = pd.Timestamp("2025-06-15 17:59", tz="America/New_York")
    sunday_open = pd.Timestamp("2025-06-15 18:00", tz="America/New_York")
    assert not is_open(pd.DatetimeIndex([sunday]))[0]
    assert is_open(pd.DatetimeIndex([sunday_open]))[0]


def check_loss() -> None:
    position = torch.tensor([[1.0, 1.0, 1.0, 1.0]])
    nxt = torch.tensor([[0.01, 0.01, 0.01, 0.01]])
    spread = torch.zeros(1, 4)
    four = book_return(position, nxt, spread, 1.0)
    one = book_return(torch.tensor([[1.0, 0.0, 0.0, 0.0]]), nxt, spread, 1.0)
    if not torch.allclose(four, one):
        raise AssertionError(f"four longs {four.item()} != one long {one.item()}")
    small = book_return(torch.tensor([[0.2, 0.0, 0.0, 0.0]]), nxt, spread, 1.0)
    if not torch.allclose(small, torch.tensor(0.002)):
        raise AssertionError(f"small position was rescaled to {small.item()}")
    entry = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    costly = book_return(entry, nxt, torch.tensor([[0.001, 0.0, 0.0, 0.0]]), 1.0)
    if not torch.allclose(costly, torch.tensor(0.009)):
        raise AssertionError(f"spread was not charged: {costly.item()}")
    flat = torch.zeros(1, 4)
    moved = torch.tensor([[0.01, 0.0, 0.0, 0.0]])
    toll = torch.tensor([[0.001, 0.0, 0.0, 0.0]])
    sat_out = trade_loss(flat, moved, toll, 1.0)
    if not torch.allclose(sat_out, torch.tensor(0.009)):
        raise AssertionError(f"missed move penalty was {sat_out.item()}")
    inside = trade_loss(flat, torch.tensor([[0.0005, 0.0, 0.0, 0.0]]), toll, 1.0)
    if not torch.allclose(inside, torch.tensor(0.0)):
        raise AssertionError(f"a move inside the spread was fined {inside.item()}")
    held = trade_loss(torch.tensor([[1.0, 0.0, 0.0, 0.0]]), moved, toll, 1.0)
    # Full stance still pays exp(-1/0.5) of the cleared move, about 13.5%.
    if not torch.allclose(held, torch.tensor(-0.007782), atol=1e-4):
        raise AssertionError(f"a full correct position scored {held.item()}")


def check_windows() -> None:
    index = pd.date_range("2024-06-11 18:00", periods=40, freq="min", tz="UTC")
    frame = pd.DataFrame(index=index)
    for asset in ASSETS:
        frame[f"ret_{asset}"] = 1.0
        frame[f"next_{asset}"] = 2.0
        frame[f"spread_{asset}"] = 1.0
        frame[f"volrel_{asset}"] = 1.0
    frame["segment"] = 0
    frame.loc[frame.index[20] :, "segment"] = 1
    samples = iter_samples(frame, Config(window=8), stride=8)
    if samples.x.shape[1:] != (12, 8):
        raise AssertionError(f"window shape {samples.x.shape}")
    if float(samples.x[0, 0, 0]) != 1.0 or float(samples.next_ret[0, 0]) != 2.0:
        raise AssertionError("window does not hold the feature and the next return")
    # Rows 7, 15 and 31 survive. The window ending at 23 crosses the break at row 20.
    if len(samples.index) != 3:
        raise AssertionError(f"expected 3 windows, got {len(samples.index)}")


def check_step() -> None:
    torch.manual_seed(0)
    window = 32
    model = ITransformerDecision(
        window, d_model=32, n_heads=4, n_layers=2, cross_attention=True
    )
    ablation = ITransformerDecision(
        window, d_model=32, n_heads=4, n_layers=2, cross_attention=False
    )
    x = torch.randn(8, 12, window)
    nxt = torch.zeros(8, 4)
    nxt[:, 0] = 0.01
    spread = torch.full((8, 4), 0.0001)
    loss = trade_loss(model(x), nxt, spread)
    loss.backward()
    grad = model.embed.weight.grad
    if grad is None or not torch.isfinite(grad).all():
        raise AssertionError("embed gradient is missing or not finite")
    with torch.no_grad():
        left = ablation(x)
        x2 = x.clone()
        x2[:, 1:, :] = torch.randn_like(x2[:, 1:, :])
        right = ablation(x2)
    if not torch.allclose(left[:, 0], right[:, 0]):
        raise AssertionError("ablation position changed when other series changed")
    full = ITransformerDecision(1335, d_model=128, n_heads=4, n_layers=2)
    params = sum(p.numel() for p in full.parameters())
    print(f"parameters at window 1335, d 128, 2 layers: {params}")


if __name__ == "__main__":
    check_calendar()
    check_loss()
    check_windows()
    check_step()
    print("checks passed")
