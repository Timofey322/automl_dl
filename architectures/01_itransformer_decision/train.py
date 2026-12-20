"""Train and score the position head. Hyperparameters are chosen in search.py."""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from config import RUN_DIR, Config
from loss import book_return, custom_return, trade_loss
from model import ITransformerDecision
from torch.utils.data import DataLoader, TensorDataset

from data import Samples, iter_samples, load_panel, split_bounds


def make_model(cfg: Config) -> ITransformerDecision:
    return ITransformerDecision(
        cfg.window,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_layers=cfg.n_layers,
        dropout=cfg.dropout,
        cross_attention=cfg.cross_attention,
    )


def _limit_head(model: ITransformerDecision) -> None:
    """Keep the position head in the range where tanh still has a gradient."""
    with torch.no_grad():
        model.head.weight.clamp_(-0.05, 0.05)
        model.head.bias.clamp_(-1.0, 1.0)


def _apply_batch(
    model: ITransformerDecision,
    x: torch.Tensor,
    nxt: torch.Tensor,
    spr: torch.Tensor,
    cfg: Config,
    optimizer: torch.optim.Optimizer,
) -> None:
    optimizer.zero_grad(set_to_none=True)
    loss = trade_loss(model(x), nxt, spr, cfg.cost_spreads)
    loss.backward()
    optimizer.step()
    _limit_head(model)


def run_epochs(
    model: ITransformerDecision,
    samples: Samples,
    train_at: np.ndarray,
    cfg: Config,
    device: torch.device,
    epochs: int,
    optimizer: torch.optim.Optimizer,
) -> None:
    loader = _loader(samples, train_at, cfg.batch, shuffle=True)
    model.train()
    for _ in range(epochs):
        for batch in loader:
            x, nxt, spr = (item.to(device) for item in batch)
            _apply_batch(model, x, nxt, spr, cfg, optimizer)


def fit_stopped(
    model: ITransformerDecision,
    samples: Samples,
    train_at: np.ndarray,
    val_at: np.ndarray,
    cfg: Config,
    device: torch.device,
) -> tuple[dict[str, float], int]:
    """Train on `train_at`. Keep the epoch with the highest validation net bp."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loader = _loader(samples, train_at, cfg.batch, shuffle=True)
    best = -1e9
    best_epoch = 0
    wait = 0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []
    for epoch in range(cfg.epochs):
        model.train()
        for batch in loader:
            x, nxt, spr = (item.to(device) for item in batch)
            _apply_batch(model, x, nxt, spr, cfg, optimizer)
        score = net_bp(model, samples, val_at, cfg, device)
        history.append(
            {
                "epoch": epoch,
                "val_net_bp": score["mean_bp"],
                "val_se_bp": score["se_bp"],
                "raw_bp": score["raw_bp"],
                "activity": score["activity"],
            }
        )
        print(
            f"epoch {epoch} custom {score['mean_bp']:.3f} bp  se {score['se_bp']:.3f}"
            f"  raw {score['raw_bp']:.3f} bp  activity {score['activity']:.3f}",
            flush=True,
        )
        if score["mean_bp"] > best:
            best = score["mean_bp"]
            best_epoch = epoch
            wait = 0
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
        else:
            wait += 1
            if wait >= cfg.patience:
                break
    if best_state is None:
        raise RuntimeError("training produced no epoch")
    model.load_state_dict(best_state)
    return {"val_best_bp": best, "history": history, "best_epoch": best_epoch}, best_epoch


@torch.no_grad()
def score_rows(
    model: ITransformerDecision,
    samples: Samples,
    rows: np.ndarray,
    cfg: Config,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Custom return, raw book return, and mean absolute position. Empty if `rows` is empty."""
    if len(rows) == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty
    model.eval()
    custom_parts: list[np.ndarray] = []
    raw_parts: list[np.ndarray] = []
    activity_parts: list[np.ndarray] = []
    for batch in _loader(samples, rows, cfg.batch, shuffle=False):
        x, nxt, spr = (item.to(device) for item in batch)
        position = model(x)
        custom_parts.append(custom_return(position, nxt, spr, cfg.cost_spreads).cpu().numpy())
        raw_parts.append(book_return(position, nxt, spr, cfg.cost_spreads).cpu().numpy())
        activity_parts.append(position.abs().mean(dim=-1).cpu().numpy())
    return (
        np.concatenate(custom_parts),
        np.concatenate(raw_parts),
        np.concatenate(activity_parts),
    )


def net_bp(
    model: ITransformerDecision,
    samples: Samples,
    rows: np.ndarray,
    cfg: Config,
    device: torch.device,
) -> dict[str, float]:
    custom, raw, activity = score_rows(model, samples, rows, cfg, device)
    custom_bp = custom * 1e4
    raw_bp = raw * 1e4
    if len(custom_bp) < 2:
        return {
            "mean_bp": float("nan"),
            "se_bp": float("nan"),
            "raw_bp": float("nan"),
            "activity": float("nan"),
            "n": int(len(custom_bp)),
        }
    se = float(custom_bp.std(ddof=1) / np.sqrt(len(custom_bp)))
    return {
        "mean_bp": float(custom_bp.mean()),
        "se_bp": se,
        "raw_bp": float(raw_bp.mean()),
        "activity": float(activity.mean()),
        "n": int(len(custom_bp)),
    }


def _loader(samples: Samples, rows: np.ndarray, batch: int, shuffle: bool) -> DataLoader:
    dataset = TensorDataset(
        torch.from_numpy(np.ascontiguousarray(samples.x[rows])),
        torch.from_numpy(np.ascontiguousarray(samples.next_ret[rows])),
        torch.from_numpy(np.ascontiguousarray(samples.spread[rows])),
    )
    return DataLoader(dataset, batch_size=batch, shuffle=shuffle)


def fit(cfg: Config) -> None:
    """One training run on the train span, scored on the validation span. Test is not read."""
    torch.manual_seed(cfg.seed)
    frame = load_panel(cfg)
    samples = iter_samples(frame, cfg, cfg.eval_stride)
    val_start, test_start = split_bounds(samples.index, cfg)
    train_at = np.flatnonzero(samples.index < val_start)
    val_at = np.flatnonzero((samples.index >= val_start) & (samples.index < test_start))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = make_model(cfg).to(device)
    report, _epoch = fit_stopped(model, samples, train_at, val_at, cfg, device)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "cfg": cfg.__dict__}, RUN_DIR / "best.pt")
    report["cross_attention"] = cfg.cross_attention
    tag = "attention" if cfg.cross_attention else "no_attention"
    (RUN_DIR / f"{tag}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("fit",))
    parser.add_argument("--no-attention", action="store_true")
    args = parser.parse_args()
    fit(Config(cross_attention=not args.no_attention))


if __name__ == "__main__":
    main()
