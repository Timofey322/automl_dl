"""Realistic survival check of the chosen session-entry model.

The model, costs, and decision rule stay the same. The check asks whether the
held-out test profit survives other random starts, the four test quarters,
a bootstrap of the issued trades, and the Dukascopy round-trip commission.
The test span is not used to choose a seed, an epoch, or a threshold.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2] / "session_entry"
sys.path.insert(0, str(ROOT))

from range_regression import ASSETS, load_panel, minute_channels  # noqa: E402
from run_itransformer import PARAMS  # noqa: E402
from search_take import (  # noqa: E402
    MAX_EPOCHS,
    PATIENCE,
    SIDE_GAP,
    build_samples,
    context_channels,
    batch_loss,
    fit_trial,
    forecast_parts,
    issued_mask,
    make_model,
    scale_known,
    selective_count,
    session_table,
    side_error,
    split_masks,
    trade_outcomes,
)

COMMISSION_BP = 1.05
SEEDS = (0, 1, 2, 3, 4)
OUT = Path(__file__).resolve().parent / "result.json"


def fit_seed(panel, data, split, params, seed: int):
    if seed == 0:
        return fit_trial(panel, data, split, params)
    x = scale_known(data["x"], split["train"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = make_model(params, data["y"][split["train"]]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    loss_fn = nn.MSELoss()
    best = None
    best_epoch = 0
    best_state = None
    fallback_mae = None
    fallback_epoch = 0
    fallback_state = None
    wait = 0
    train_idx = np.flatnonzero(split["train"])
    for epoch in range(MAX_EPOCHS):
        model.train()
        order = train_idx.copy()
        np.random.default_rng(seed * 1000 + epoch).shuffle(order)
        for start in range(0, len(order), params["batch"]):
            rows = order[start : start + params["batch"]]
            xb = torch.from_numpy(x[rows]).to(device)
            yb = torch.from_numpy(data["y"][rows]).to(device)
            base = torch.from_numpy(data["today"][rows]).to(device)
            opt.zero_grad(set_to_none=True)
            loss = batch_loss(model, xb, yb, base, False, loss_fn)
            loss.backward()
            opt.step()
        val_legs, val_side = forecast_parts(model, x[split["val"]], data["today"][split["val"]], False)
        score, issued = selective_count(panel, data, split["val"], val_legs, val_side)
        side_mae = side_error(val_side, data["y"][split["val"]])
        print(
            f"  seed {seed} epoch {epoch} val score {score:.4f} issued {issued} side mae {side_mae:.2f}",
            flush=True,
        )
        if fallback_mae is None or side_mae < fallback_mae:
            fallback_mae = side_mae
            fallback_epoch = epoch
            fallback_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if issued == 0:
            continue
        if best is None or score > best:
            best = score
            best_epoch = epoch
            wait = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    if best_state is None:
        model.load_state_dict(fallback_state)
        return model, fallback_epoch, 0.0, SIDE_GAP
    model.load_state_dict(best_state)
    return model, best_epoch, best, SIDE_GAP


def issued_book(panel, data, split, model, threshold: float) -> dict:
    x = model.scaled_x
    legs, side = forecast_parts(model, x[split["test"]], data["today"][split["test"]], False)
    book = trade_outcomes(panel, data, split["test"], legs, side, threshold)
    taken = issued_mask(book, threshold)
    stamps = []
    names = []
    for row in np.flatnonzero(split["test"]):
        start = int(data["entry_start"][row])
        stamp = str(panel["index"][start].tz_convert("America/New_York").date())
        for name in ASSETS:
            stamps.append(stamp)
            names.append(name)
    return {
        "nets": book["nets"][taken],
        "takes": book["takes"][taken],
        "dates": np.asarray(stamps)[taken],
        "assets": np.asarray(names)[taken],
        "issued": int(taken.sum()),
        "opportunities": int(len(taken)),
    }


def summarize_nets(nets: np.ndarray) -> dict:
    n = int(len(nets))
    if n == 0:
        return {"issued": 0}
    mean = float(nets.mean())
    se = float(nets.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    after = nets - COMMISSION_BP
    return {
        "issued": n,
        "mean_net_bp": mean,
        "se_bp": se,
        "sum_net_bp": float(nets.sum()),
        "mean_after_commission_bp": float(after.mean()),
        "sum_after_commission_bp": float(after.sum()),
        "t_stat": mean / se if se and np.isfinite(se) and se > 0 else float("nan"),
    }


def quarters(dates: np.ndarray, nets: np.ndarray) -> list[dict]:
    order = np.argsort(dates)
    dates = dates[order]
    nets = nets[order]
    edges = np.linspace(0, len(nets), 5, dtype=int)
    rows = []
    for i in range(4):
        part = nets[edges[i] : edges[i + 1]]
        row = summarize_nets(part)
        row["start"] = str(dates[edges[i]])
        row["end"] = str(dates[edges[i + 1] - 1])
        rows.append(row)
    return rows


def bootstrap(nets: np.ndarray, draws: int = 5000) -> dict:
    rng = np.random.default_rng(0)
    means = np.empty(draws, dtype=np.float64)
    for i in range(draws):
        means[i] = rng.choice(nets, size=len(nets), replace=True).mean()
    return {
        "draws": draws,
        "p05": float(np.quantile(means, 0.05)),
        "p50": float(np.quantile(means, 0.50)),
        "p95": float(np.quantile(means, 0.95)),
        "share_nonpositive": float(np.mean(means <= 0.0)),
    }


def by_asset(assets: np.ndarray, nets: np.ndarray) -> list[dict]:
    rows = []
    for name in ASSETS:
        row = summarize_nets(nets[assets == name])
        row["asset"] = name
        rows.append(row)
    return rows


def main() -> None:
    print("loading bid and ask", flush=True)
    panel = load_panel()
    channels = minute_channels(panel)
    context = context_channels(panel)
    sessions = session_table(panel, min_len=672)
    data = build_samples(panel, channels, context, sessions, panel["index"], PARAMS["window"], PARAMS["horizon"])
    split = split_masks(data["stamps"])
    seed_rows = []
    seed0_book = None
    for seed in SEEDS:
        print(f"seed {seed}", flush=True)
        model, epoch, val_score, threshold = fit_seed(panel, data, split, PARAMS, seed)
        model.scaled_x = scale_known(data["x"], split["train"])
        book = issued_book(panel, data, split, model, threshold)
        row = summarize_nets(book["nets"])
        row.update(
            {
                "seed": seed,
                "best_epoch": int(epoch),
                "val_score": float(val_score),
                "threshold": float(threshold),
                "take_rate": float(book["takes"].mean()) if book["issued"] else float("nan"),
            }
        )
        seed_rows.append(row)
        print(json.dumps(row), flush=True)
        if seed == 0:
            seed0_book = book
        del model
        torch.cuda.empty_cache()
    assert seed0_book is not None
    means = np.asarray([row["mean_net_bp"] for row in seed_rows], dtype=np.float64)
    report = {
        "rule": (
            "same frozen hyperparameters, spread costs, and train threshold; "
            "test is scored once per seed and is not used to choose the seed"
        ),
        "commission_bp": COMMISSION_BP,
        "seeds": seed_rows,
        "seed_mean_net_bp": {
            "mean": float(means.mean()),
            "std": float(means.std(ddof=1)),
            "min": float(means.min()),
            "max": float(means.max()),
            "positive_seeds": int(np.sum(means > 0.0)),
        },
        "seed0_quarters": quarters(seed0_book["dates"], seed0_book["nets"]),
        "seed0_assets": by_asset(seed0_book["assets"], seed0_book["nets"]),
        "seed0_bootstrap": bootstrap(seed0_book["nets"]),
    }
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
