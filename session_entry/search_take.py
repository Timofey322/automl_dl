"""Choose hyperparameters by a cost-aware selective score on validation.

The forecast is made at the previous session close. The horizon is the next
session. Width comes from the predicted up and down excursions. Side comes
from a separate signed forecast of up minus down, so a trade can be long or
short. A trade is issued only when the predicted strength covers the round
trip spread and the absolute side forecast is more than 10 percent of that
strength. An issued trade scores its net basis points after entry and exit
spread. A skipped forecast scores 0. The same 10 percent gate scores
validation and chooses a trial. The seed for the test is chosen on the train
fold. The test span is not used to choose a trial.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import RUN_DIR  # noqa: E402
from range_model import ITransformerRange  # noqa: E402
from range_regression import (  # noqa: E402
    ASSETS,
    NY,
    load_panel,
    minute_channels,
    reconstruct,
    split_stamps,
)
from trade_1rr import simulate_one  # noqa: E402

WINDOWS = (256, 336, 480)
BATCHES = (32, 64, 128)
WIDTHS = (64, 128, 256)
LAYERS = (1, 2, 3)
HEADS = (2, 4)
TRIALS = 100
MAX_EPOCHS = 16
PATIENCE = 4
MA_PERIODS = (15, 60, 336, 1320, 6600)
VOL_SPANS = (336, 1320)
N_MINUTE = 12
N_CONTEXT = len(ASSETS) * (len(MA_PERIODS) + len(VOL_SPANS))
N_KNOWN = len(ASSETS) * 2
N_TOKENS = N_MINUTE + N_CONTEXT + N_KNOWN
MIN_TRAIN_DAYS = 365
SIDE_GAP = 0.10
SEEDS = (0, 1, 2, 3, 4)


def main() -> None:
    print("loading bid and ask", flush=True)
    panel = load_panel()
    channels = minute_channels(panel)
    context = context_channels(panel)
    sessions = session_table(panel, min_len=672)
    lengths = (sessions["end"] - sessions["start"] + 1).to_numpy()
    print(
        f"sessions {len(sessions)} length min {int(lengths.min())} "
        f"median {int(np.median(lengths))} max {int(lengths.max())}",
        flush=True,
    )
    cache: dict[int, dict] = {}

    def packed(window: int) -> dict:
        if window not in cache:
            cache[window] = build_samples(channels, context, sessions, panel["index"], window)
            split = split_masks(cache[window]["stamps"])
            train_stamps = cache[window]["stamps"][split["train"]]
            train_days = int((train_stamps[-1] - train_stamps[0]).days)
            print(
                f"window {window} samples {len(cache[window]['stamps'])} "
                f"train {train_stamps[0].date()} to {train_stamps[-1].date()} "
                f"({train_days} days)",
                flush=True,
            )
            if train_days < MIN_TRAIN_DAYS:
                raise RuntimeError(f"train fold is {train_days} days, shorter than {MIN_TRAIN_DAYS}")
        return cache[window]

    def objective(trial: optuna.Trial) -> float:
        params = suggest(trial)
        data = packed(params["window"])
        split = split_masks(data["stamps"])
        model, best_epoch, best_score, threshold = fit_trial(panel, data, split, params)
        trial.set_user_attr("best_epoch", best_epoch)
        trial.set_user_attr("threshold", threshold)
        trial.set_user_attr("val_score", best_score)
        print(
            f"trial {trial.number} val score {best_score:.4f} "
            f"threshold {threshold:.4f} epoch {best_epoch} {params}",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()
        return best_score

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    storage = "sqlite:///" + (RUN_DIR / "search_side_session_100.db").as_posix()
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=0),
        storage=storage,
        study_name="search_side_session_100",
        load_if_exists=True,
    )
    if len(study.trials) == 0:
        study.enqueue_trial(
            {
                "window": 336,
                "batch": 64,
                "d_model": 128,
                "n_layers": 2,
                "n_heads": 2,
                "dropout": 0.04931196927736406,
                "lr": 0.0007429017441668473,
                "weight_decay": 2.8027964308265977e-05,
                "residual": False,
            }
        )
    done = len([trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE])
    remaining = max(TRIALS - done, 0)
    print(f"study complete {done}, remaining {remaining}", flush=True)
    if remaining:
        study.optimize(objective, n_trials=remaining, catch=(RuntimeError,))
    best = study.best_trial
    params = dict(best.params)
    data = packed(int(params["window"]))
    split = split_masks(data["stamps"])
    model, chosen = choose_seed_on_train(panel, data, split, params)
    best_epoch = chosen["best_epoch"]
    best_score = chosen["val_score"]
    threshold = chosen["threshold"]
    print(
        f"final fit seed {chosen['seed']} epoch {best_epoch} "
        f"train score {chosen['train_score']:.4f} val score {best_score:.4f} threshold {threshold:.4f}",
        flush=True,
    )
    train_stamps = data["stamps"][split["train"]]
    report = {
        "target": (
            "next session up and down excursions from the open, bp; "
            "width is the larger excursion; side is the sign of the signed forecast; "
            "entry uses the absolute side forecast divided by width"
        ),
        "horizon": (
            "forecast at the previous session close; "
            "horizon is the next session from open to close"
        ),
        "metric": (
            "validation mean net bp per opportunity after spread; "
            "skip scores 0; skip if strength does not cover the round-trip spread "
            "or the absolute side forecast is not more than 10 percent of width"
        ),
        "decision_rules": {
            "small_move": "skip when predicted strength bp <= entry spread bp + exit spread bp",
            "adaptive_conformal": (
                "ACI update alpha <- alpha + 0.02 * (miss - 0.45); "
                "miss is 1 when an issued trade has net <= 0; "
                "threshold is the train confidence quantile at alpha"
            ),
        },
        "features": {
            "moving_average_periods": list(MA_PERIODS),
            "moving_average_value": "distance of mid close from the causal average, bp",
            "volatility_spans": list(VOL_SPANS),
            "volatility_value": "rolling std of minute log returns, bp",
            "tokens": N_TOKENS,
        },
        "train_fold": {
            "start": str(train_stamps[0]),
            "end": str(train_stamps[-1]),
            "days": int((train_stamps[-1] - train_stamps[0]).days),
        },
        "trials": TRIALS,
        "grid": {
            "windows": list(WINDOWS),
            "batches": list(BATCHES),
            "widths": list(WIDTHS),
            "layers": list(LAYERS),
            "heads": list(HEADS),
            "dropout": [0.0, 0.15],
            "lr": [3e-4, 2e-3],
            "weight_decay": [1e-5, 2e-4],
        },
        "best_params": params,
        "best_seed": int(chosen["seed"]),
        "best_epoch": int(best_epoch),
        "best_val_score": float(best_score),
        "train_score": float(chosen["train_score"]),
        "seed_choice": chosen["seeds"],
        "threshold": threshold,
        "baseline_trial": trial_brief(study.trials[0]),
        "val": score_split(panel, model, data, split["val"], params["residual"], threshold),
        "test": score_split(panel, model, data, split["test"], params["residual"], threshold),
        "val_adaptive": adaptive_walk(panel, model, data, split, "val", params["residual"], threshold),
        "test_adaptive": adaptive_walk(panel, model, data, split, "test", params["residual"], threshold),
        "top_trials": [
            trial_brief(trial)
            for trial in sorted(
                [t for t in study.trials if t.value is not None],
                key=lambda t: t.value,
                reverse=True,
            )[:8]
        ],
    }
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    path = RUN_DIR / "search_side_session_100.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def suggest(trial: optuna.Trial) -> dict:
    d_model = trial.suggest_categorical("d_model", list(WIDTHS))
    heads = [head for head in HEADS if d_model % head == 0]
    return {
        "window": trial.suggest_categorical("window", list(WINDOWS)),
        "batch": trial.suggest_categorical("batch", list(BATCHES)),
        "d_model": d_model,
        "n_layers": trial.suggest_categorical("n_layers", list(LAYERS)),
        "n_heads": trial.suggest_categorical("n_heads", heads),
        "dropout": trial.suggest_float("dropout", 0.0, 0.15),
        "lr": trial.suggest_float("lr", 3e-4, 2e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-5, 2e-4, log=True),
        "residual": trial.suggest_categorical("residual", [True, False]),
    }


def context_channels(panel: dict) -> np.ndarray:
    close = pd.DataFrame(panel["close"], index=panel["index"])
    parts = []
    for period in MA_PERIODS:
        average = close.rolling(period, min_periods=period).mean()
        parts.append((10000.0 * (close / average - 1.0)).to_numpy())
    log_ret = np.log(close / close.shift(1))
    for span in VOL_SPANS:
        parts.append((log_ret.rolling(span, min_periods=span).std() * 10000.0).to_numpy())
    return np.concatenate(parts, axis=1).astype(np.float32)


def session_table(panel: dict, min_len: int) -> pd.DataFrame:
    local = panel["index"].tz_convert(NY)
    day = local.normalize()
    evening = np.asarray(local.hour) >= 18
    session = day + pd.to_timedelta(evening.astype(int), unit="D")
    frame = pd.DataFrame({"session": session, "row": np.arange(len(panel["index"]))})
    rows = []
    for session_id, part in frame.groupby("session", sort=True):
        start = int(part["row"].iloc[0])
        end = int(part["row"].iloc[-1])
        if end - start + 1 < min_len:
            continue
        item = {"session": session_id, "start": start, "end": end}
        for j, name in enumerate(ASSETS):
            open_px = float(panel["close"][start, j])
            high = float(np.nanmax(panel["high"][start : end + 1, j]))
            low = float(np.nanmin(panel["low"][start : end + 1, j]))
            item[f"up_{name}"] = 10000.0 * (high - open_px) / open_px
            item[f"down_{name}"] = 10000.0 * (open_px - low) / open_px
        rows.append(item)
    return pd.DataFrame(rows)


def build_samples(channels, context, sessions, index, window: int) -> dict:
    xs, ys, todays, stamps, next_start, next_end = [], [], [], [], [], []
    ups = sessions[[f"up_{name}" for name in ASSETS]].to_numpy(np.float32)
    downs = sessions[[f"down_{name}" for name in ASSETS]].to_numpy(np.float32)
    legs = np.stack([ups, downs], axis=-1)
    for i in range(len(sessions) - 1):
        end = int(sessions["end"].iloc[i])
        start = end - window + 1
        if start < int(sessions["start"].iloc[i]):
            continue
        piece = channels[start : end + 1]
        extra_series = context[start : end + 1]
        label = legs[i + 1]
        known = legs[i]
        if (
            not np.isfinite(piece).all()
            or not np.isfinite(extra_series).all()
            or not np.isfinite(label).all()
            or not np.isfinite(known).all()
        ):
            continue
        known_tokens = np.concatenate([known[:, 0], known[:, 1]]).astype(np.float32)
        tokens = np.concatenate(
            [
                piece.T,
                extra_series.T,
                np.repeat(known_tokens[:, None], window, axis=1),
            ],
            axis=0,
        )
        xs.append(tokens)
        ys.append(label)
        todays.append(known)
        stamps.append(index[end])
        next_start.append(int(sessions["start"].iloc[i + 1]))
        next_end.append(int(sessions["end"].iloc[i + 1]))
    return {
        "x": np.stack(xs).astype(np.float32),
        "y": np.stack(ys).astype(np.float32),
        "today": np.stack(todays).astype(np.float32),
        "stamps": pd.DatetimeIndex(stamps),
        "next_start": np.asarray(next_start, dtype=np.int32),
        "next_end": np.asarray(next_end, dtype=np.int32),
    }


def split_masks(stamps: pd.DatetimeIndex) -> dict:
    val_start, test_start = split_stamps(stamps)
    return {
        "train": stamps < val_start,
        "val": (stamps >= val_start) & (stamps < test_start),
        "test": stamps >= test_start,
        "pretest": stamps < test_start,
    }


def scale_known(x, train) -> np.ndarray:
    scaled = np.array(x, dtype=np.float32, copy=True)
    context = scaled[:, N_MINUTE : N_MINUTE + N_CONTEXT, :]
    train_context = context[train]
    mean = train_context.mean(axis=(0, 2))
    std = train_context.std(axis=(0, 2))
    std = np.where(std < 1e-6, 1.0, std)
    scaled[:, N_MINUTE : N_MINUTE + N_CONTEXT, :] = (context - mean[None, :, None]) / std[None, :, None]
    known = scaled[:, N_MINUTE + N_CONTEXT :, 0]
    known_mean = known[train].mean(axis=0)
    known_std = known[train].std(axis=0)
    known_std = np.where(known_std < 1e-6, 1.0, known_std)
    scaled[:, N_MINUTE + N_CONTEXT :, :] = ((known - known_mean) / known_std)[:, :, None]
    return scaled


def make_model(params: dict, y_train: np.ndarray) -> ITransformerRange:
    model = ITransformerRange(
        params["window"],
        n_tokens=N_TOKENS,
        d_model=params["d_model"],
        n_heads=params["n_heads"],
        n_layers=params["n_layers"],
        dropout=params["dropout"],
    )
    if not params["residual"]:
        mean = y_train.mean(axis=(0, 1))
        with torch.no_grad():
            model.range_head.bias.copy_(torch.from_numpy(mean.astype(np.float32)))
    return model


def predict_parts(model, x, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    widths = []
    sides = []
    with torch.no_grad():
        for start in range(0, len(x), 64):
            xb = torch.from_numpy(x[start : start + 64]).to(device)
            width, side = model.forward_parts(xb)
            widths.append(width.cpu().numpy())
            sides.append(side.cpu().numpy())
    return np.concatenate(widths), np.concatenate(sides)


def forecast(model, x, today, residual: bool) -> np.ndarray:
    legs, _ = forecast_parts(model, x, today, residual)
    return legs


def forecast_parts(model, x, today, residual: bool) -> tuple[np.ndarray, np.ndarray]:
    device = next(model.parameters()).device
    raw, side = predict_parts(model, x, device)
    if residual:
        legs = reconstruct(
            torch.from_numpy(raw),
            torch.from_numpy(np.asarray(today, dtype=np.float32)),
        ).numpy()
    else:
        legs = np.maximum(raw, 1.0)
    return legs, side


def side_target(y: torch.Tensor) -> torch.Tensor:
    return y[..., 0] - y[..., 1]


def batch_loss(model, xb, yb, base, residual: bool, loss_fn) -> torch.Tensor:
    raw, side = model.forward_parts(xb)
    pred = reconstruct(raw, base) if residual else torch.clamp(raw, min=1.0)
    return loss_fn(pred, yb) + loss_fn(side, side_target(yb))


def fit_trial(panel, data, split, params, seed: int = 0) -> tuple:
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
            loss = batch_loss(model, xb, yb, base, params["residual"], loss_fn)
            loss.backward()
            opt.step()
        val_legs, val_side = forecast_parts(
            model, x[split["val"]], data["today"][split["val"]], params["residual"]
        )
        score, issued = selective_count(panel, data, split["val"], val_legs, val_side)
        side_mae = side_error(val_side, data["y"][split["val"]])
        conf = confidence(val_legs, val_side)
        print(
            f"  epoch {epoch} val score {score:.4f} issued {issued} "
            f"max gap {float(conf.max()):.4f} side mae {side_mae:.2f}",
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


def choose_seed_on_train(panel, data, split, params) -> tuple:
    """Fit each seed and keep the one with the best train score. The test is not scored."""
    rows = []
    best = None
    best_model = None
    x = scale_known(data["x"], split["train"])
    for seed in SEEDS:
        print(f"seed {seed}", flush=True)
        model, epoch, val_score, threshold = fit_trial(panel, data, split, params, seed)
        legs, side = forecast_parts(model, x[split["train"]], data["today"][split["train"]], params["residual"])
        train_score, issued = selective_count(panel, data, split["train"], legs, side)
        row = {
            "seed": int(seed),
            "best_epoch": int(epoch),
            "val_score": float(val_score),
            "train_score": float(train_score),
            "train_issued": int(issued),
            "threshold": float(threshold),
        }
        rows.append(row)
        print(
            f"seed {seed} train score {train_score:.4f} issued {issued} val score {val_score:.4f}",
            flush=True,
        )
        better = best is None or (
            (issued > 0 and best["train_issued"] == 0)
            or (
                (issued > 0) == (best["train_issued"] > 0)
                and (
                    train_score > best["train_score"]
                    or (train_score == best["train_score"] and seed < best["seed"])
                )
            )
        )
        if better:
            if best_model is not None:
                del best_model
            best = row
            best_model = model
            best_model.scaled_x = x
        else:
            del model
        torch.cuda.empty_cache()
    chosen = dict(best)
    chosen["seeds"] = rows
    return best_model, chosen


def refit(data, split, params, best_epoch: int):
    x = scale_known(data["x"], split["pretest"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    model = make_model(params, data["y"][split["pretest"]]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    loss_fn = nn.MSELoss()
    rows_all = np.flatnonzero(split["pretest"])
    for epoch in range(best_epoch + 1):
        model.train()
        order = rows_all.copy()
        np.random.default_rng(epoch).shuffle(order)
        for start in range(0, len(order), params["batch"]):
            rows = order[start : start + params["batch"]]
            xb = torch.from_numpy(x[rows]).to(device)
            yb = torch.from_numpy(data["y"][rows]).to(device)
            base = torch.from_numpy(data["today"][rows]).to(device)
            opt.zero_grad(set_to_none=True)
            loss = batch_loss(model, xb, yb, base, params["residual"], loss_fn)
            loss.backward()
            opt.step()
    model.scaled_x = x
    return model


def confidence(legs: np.ndarray, side: np.ndarray | None = None) -> np.ndarray:
    strength = np.maximum(legs[..., 0], legs[..., 1])
    gap = np.abs(legs[..., 0] - legs[..., 1]) if side is None else np.abs(side)
    return gap / np.maximum(strength, 1e-6)


def signed_side(legs: np.ndarray, side: np.ndarray) -> np.ndarray:
    strength = np.maximum(legs[..., 0], legs[..., 1])
    return np.where(side >= 0.0, strength, -strength)


def trade_outcomes(panel, data, mask, legs, side: np.ndarray) -> dict:
    signed = signed_side(legs, side)
    conf = confidence(legs, side).reshape(-1)
    side_flat = np.asarray(side, dtype=np.float64).reshape(-1)
    nets = []
    takes = []
    eligible = []
    idx = np.flatnonzero(mask)
    for local, row in enumerate(idx):
        start = int(data["next_start"][row])
        end = int(data["next_end"][row])
        for asset in range(len(ASSETS)):
            value = float(signed[local, asset])
            direction = 1 if value > 0 else -1
            strength = abs(value)
            spread_in = float(panel["spread"][start, asset]) * 10000.0
            spread_out = float(panel["spread"][end, asset]) * 10000.0
            covers_cost = np.isfinite(spread_in) and np.isfinite(spread_out) and strength > spread_in + spread_out
            chosen = float(side_flat[len(nets)])
            trade = (
                simulate_one(panel, asset, direction, strength, start, end)
                if covers_cost and chosen != 0.0
                else None
            )
            if trade is None:
                nets.append(0.0)
                takes.append(0.0)
                eligible.append(False)
                continue
            net, reason = trade
            nets.append(float(net))
            takes.append(1.0 if reason == 1 else 0.0)
            eligible.append(True)
    return {
        "nets": np.asarray(nets, dtype=np.float64),
        "takes": np.asarray(takes, dtype=np.float64),
        "conf": conf,
        "side": side_flat,
        "eligible": np.asarray(eligible, dtype=bool),
    }


def issued_mask(book: dict, threshold: float) -> np.ndarray:
    return book["eligible"] & (book["conf"] > threshold)


def choose_threshold(panel, data, mask, legs, side) -> tuple[float, float]:
    book = trade_outcomes(panel, data, mask, legs, side)
    best_threshold = 0.0
    best_score = float(np.where(book["eligible"], book["nets"], 0.0).mean())
    conf = book["conf"][book["eligible"]]
    if len(conf) == 0:
        return best_threshold, best_score
    for quantile in np.linspace(0.0, 0.9, 10):
        threshold = float(np.quantile(conf, quantile))
        taken = issued_mask(book, threshold)
        score = float(np.where(taken, book["nets"], 0.0).mean())
        if score > best_score:
            best_score = score
            best_threshold = threshold
    return best_threshold, best_score


def selective_score(panel, data, mask, legs, threshold: float, side) -> float:
    score, _ = selective_count(panel, data, mask, legs, side, threshold)
    return score


def selective_count(panel, data, mask, legs, side, threshold: float = SIDE_GAP) -> tuple[float, int]:
    book = trade_outcomes(panel, data, mask, legs, side)
    taken = issued_mask(book, threshold)
    return float(np.where(taken, book["nets"], 0.0).mean()), int(taken.sum())


def side_error(side: np.ndarray, y: np.ndarray) -> float:
    actual = y[..., 0] - y[..., 1]
    return float(np.mean(np.abs(side - actual)))


def score_split(panel, model, data, mask, residual: bool, threshold: float) -> dict:
    legs, side = forecast_parts(model, model.scaled_x[mask], data["today"][mask], residual)
    book = trade_outcomes(panel, data, mask, legs, side)
    taken = issued_mask(book, threshold)
    return summarize_book(book, taken, legs, threshold)


def summarize_book(book: dict, taken: np.ndarray, legs: np.ndarray, threshold: float) -> dict:
    n = int(len(taken))
    issued = int(taken.sum())
    nets = book["nets"]
    return {
        "opportunities": n,
        "issued": issued,
        "skipped": n - issued,
        "small_move_skips": int((~book["eligible"]).sum()),
        "coverage": float(taken.mean()) if n else float("nan"),
        "selective_score": float(np.where(taken, nets, 0.0).mean()) if n else float("nan"),
        "take_rate_issued": float(book["takes"][taken].mean()) if issued else float("nan"),
        "mean_net_bp_issued": float(nets[taken].mean()) if issued else float("nan"),
        "se_bp_issued": float(nets[taken].std(ddof=1) / np.sqrt(issued)) if issued > 1 else float("nan"),
        "always_take_rate": float(book["takes"][book["eligible"]].mean()) if book["eligible"].any() else float("nan"),
        "always_mean_net_bp": float(nets[book["eligible"]].mean()) if book["eligible"].any() else float("nan"),
        "pred_median_strength_bp": float(np.median(np.maximum(legs[..., 0], legs[..., 1]))),
        "forecast_long_share": float((book["side"] > 0.0).mean()) if n else float("nan"),
        "forecast_short_share": float((book["side"] < 0.0).mean()) if n else float("nan"),
        "issued_long": int(((book["side"] > 0.0) & taken).sum()),
        "issued_short": int(((book["side"] < 0.0) & taken).sum()),
        "median_abs_side_bp": float(np.median(np.abs(book["side"]))) if n else float("nan"),
        "threshold": threshold,
    }


def adaptive_walk(panel, model, data, split, name: str, residual: bool, threshold: float) -> dict:
    """Walk one split forward. ACI updates the threshold after each session."""
    train_legs, train_side = forecast_parts(
        model, model.scaled_x[split["train"]], data["today"][split["train"]], residual
    )
    train_book = trade_outcomes(panel, data, split["train"], train_legs, train_side)
    calib = train_book["conf"][train_book["eligible"]]
    legs, side = forecast_parts(model, model.scaled_x[split[name]], data["today"][split[name]], residual)
    book = trade_outcomes(panel, data, split[name], legs, side)
    alpha = float(np.mean(calib < threshold)) if len(calib) else 0.0
    alpha = min(max(alpha, 0.0), 0.9)
    taken = np.zeros(len(book["nets"]), dtype=bool)
    cursor = 0
    n_assets = len(ASSETS)
    sessions = int(split[name].sum())
    for _ in range(sessions):
        level = float(np.quantile(calib, alpha)) if len(calib) else threshold
        sl = slice(cursor, cursor + n_assets)
        local = book["eligible"][sl] & (book["conf"][sl] > max(level, SIDE_GAP))
        taken[sl] = local
        issued_nets = book["nets"][sl][local]
        if len(issued_nets):
            miss = float(np.mean(issued_nets <= 0.0))
            alpha = min(max(alpha + 0.02 * (miss - 0.45), 0.0), 0.9)
        cursor += n_assets
    out = summarize_book(book, taken, legs, threshold)
    out["final_alpha"] = alpha
    return out


def trial_brief(trial: optuna.trial.FrozenTrial) -> dict:
    return {
        "number": trial.number,
        "val_score": trial.value,
        "best_epoch": trial.user_attrs.get("best_epoch"),
        "threshold": trial.user_attrs.get("threshold"),
        "params": trial.params,
    }


if __name__ == "__main__":
    main()
