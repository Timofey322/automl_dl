"""Remaining architecture-1 runs: two spreads, then the covariance decision loss."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import RUN_DIR, Config  # noqa: E402
from loss import book_return  # noqa: E402
from model import ITransformerDecision  # noqa: E402
from search import _every, walk  # noqa: E402

from data import iter_samples, load_panel, split_bounds  # noqa: E402

COV_WINDOW = 256
SHRINK = 0.5
RIDGE = 1e-6


class ScoreHead(ITransformerDecision):
    """Same encoder, but the head emits an unbounded score per index."""

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        hidden = self.norm(self.embed(values))
        if self.cross_attention:
            hidden = self.encoder(hidden)
        hidden = self.head_norm(hidden)
        return self.head(hidden[:, : self.n_assets, :]).squeeze(-1)


def main() -> None:
    base = Config()
    chosen = json.loads((RUN_DIR / "chosen_inaction_v2.json").read_text(encoding="utf-8"))
    print("loading bid and ask", flush=True)
    frame = load_panel(base)
    print(f"open minutes {len(frame)}", flush=True)

    print("walk with two spreads", flush=True)
    walk(frame, replace(base, cost_spreads=2.0), chosen, tag="two_spreads")

    print("walk with covariance decision loss", flush=True)
    dfl = run_dfl(frame, base, chosen)
    summary = {
        "two_spreads": _read_walk("two_spreads"),
        "dfl": dfl,
    }
    (RUN_DIR / "arch1_remaining.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def run_dfl(frame, cfg: Config, chosen: dict) -> dict:
    trial = replace(
        cfg,
        window=int(chosen["window"]),
        stride=int(chosen["stride"]),
        batch=int(chosen["batch"]),
        d_model=int(chosen["d_model"]),
        n_heads=int(chosen["n_heads"]),
        n_layers=int(chosen["n_layers"]),
        dropout=float(chosen["dropout"]),
        lr=float(chosen["lr"]),
        weight_decay=float(chosen["weight_decay"]),
    )
    samples = iter_samples(frame, trial, cfg.eval_stride)
    cov = trailing_cov(samples.next_ret)
    _val_start, test_start = split_bounds(samples.index, trial)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    model = ScoreHead(
        trial.window,
        d_model=trial.d_model,
        n_heads=trial.n_heads,
        n_layers=trial.n_layers,
        dropout=trial.dropout,
    ).to(device)
    past = _every(np.flatnonzero(samples.label_time < test_start), trial.stride // cfg.eval_stride)
    optimizer = torch.optim.AdamW(model.parameters(), lr=trial.lr, weight_decay=trial.weight_decay)
    epochs = int(chosen["best_epoch"]) + 1
    print(f"dfl refit {epochs} epochs on {len(past)} bars", flush=True)
    _train(model, samples, cov, past, trial, device, epochs, optimizer)

    test_end = samples.index[-1]
    span = test_end - test_start
    steps = int(round(1.0 / cfg.finetune_fraction))
    pooled: list[np.ndarray] = []
    slices = []
    for step in range(steps):
        left = test_start + span * (step / steps)
        right = test_start + span * ((step + 1) / steps)
        rows = np.flatnonzero((samples.index >= left) & (samples.index < right))
        raw = _score(model, samples, cov, rows, trial, device)
        pooled.append(raw)
        bp = raw * 1e4
        slices.append(
            {
                "start": str(left),
                "end": str(right),
                "n": int(len(bp)),
                "raw_bp": float(bp.mean()) if len(bp) else float("nan"),
            }
        )
        print(f"dfl slice {step + 1}/{steps} raw {slices[-1]['raw_bp']:.3f} bp", flush=True)
        if step + 1 == steps:
            break
        learned = _every(
            np.flatnonzero(samples.label_time < right), trial.stride // cfg.eval_stride
        )
        tuner = torch.optim.AdamW(
            model.parameters(),
            lr=trial.lr * cfg.finetune_lr_scale,
            weight_decay=trial.weight_decay,
        )
        _train(model, samples, cov, learned, trial, device, cfg.finetune_epochs, tuner)

    raw_bp = np.concatenate(pooled) * 1e4
    report = {
        "test_raw_bp": float(raw_bp.mean()),
        "test_raw_se_bp": float(raw_bp.std(ddof=1) / np.sqrt(len(raw_bp))),
        "test_n": int(len(raw_bp)),
        "slices": slices,
        "positive_slices": int(sum(item["raw_bp"] > 0 for item in slices)),
    }
    (RUN_DIR / "walk_dfl.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def trailing_cov(next_ret: np.ndarray) -> np.ndarray:
    """Covariance at row i uses only labels that ended before row i."""
    n = len(next_ret)
    out = np.zeros((n, 4, 4), dtype=np.float32)
    eye = np.eye(4, dtype=np.float64)
    for i in range(n):
        block = next_ret[max(0, i - COV_WINDOW) : i]
        if len(block) < 16:
            out[i] = eye
            continue
        cov = np.cov(block, rowvar=False)
        diag = np.diag(np.diag(cov))
        out[i] = ((1.0 - SHRINK) * cov + SHRINK * diag + RIDGE * eye).astype(np.float32)
    return out


def _train(model, samples, cov, rows, cfg, device, epochs, optimizer) -> None:
    model.train()
    order = np.array(rows, copy=True)
    for _ in range(epochs):
        np.random.default_rng(cfg.seed).shuffle(order)
        for start in range(0, len(order), cfg.batch):
            batch = order[start : start + cfg.batch]
            x = torch.from_numpy(np.ascontiguousarray(samples.x[batch])).to(device)
            nxt = torch.from_numpy(np.ascontiguousarray(samples.next_ret[batch])).to(device)
            spr = torch.from_numpy(np.ascontiguousarray(samples.spread[batch])).to(device)
            cov_b = torch.from_numpy(np.ascontiguousarray(cov[batch])).to(device)
            optimizer.zero_grad(set_to_none=True)
            weights = _weights(model(x), cov_b)
            loss = -book_return(weights, nxt, spr, cfg.cost_spreads).mean()
            loss.backward()
            optimizer.step()


@torch.no_grad()
def _score(model, samples, cov, rows, cfg, device) -> np.ndarray:
    model.eval()
    parts = []
    for start in range(0, len(rows), cfg.batch):
        batch = rows[start : start + cfg.batch]
        x = torch.from_numpy(np.ascontiguousarray(samples.x[batch])).to(device)
        nxt = torch.from_numpy(np.ascontiguousarray(samples.next_ret[batch])).to(device)
        spr = torch.from_numpy(np.ascontiguousarray(samples.spread[batch])).to(device)
        cov_b = torch.from_numpy(np.ascontiguousarray(cov[batch])).to(device)
        weights = _weights(model(x), cov_b)
        parts.append(book_return(weights, nxt, spr, cfg.cost_spreads).cpu().numpy())
    return np.concatenate(parts) if parts else np.empty(0)


def _weights(scores: torch.Tensor, cov: torch.Tensor) -> torch.Tensor:
    raw = torch.linalg.solve(cov, scores.unsqueeze(-1)).squeeze(-1)
    gross = raw.abs().sum(dim=-1, keepdim=True).clamp(min=1.0)
    return raw / gross


def _read_walk(tag: str) -> dict:
    report = json.loads((RUN_DIR / f"walk_{tag}.json").read_text(encoding="utf-8"))
    return {
        "test_raw_bp": report["test_raw_bp"],
        "test_raw_se_bp": report["test_raw_se_bp"],
        "test_custom_bp": report["test_custom_bp"],
        "test_activity": report["test_activity"],
        "test_n": report["test_n"],
    }


if __name__ == "__main__":
    main()
