"""DL-only Optuna search with exponential forgetting of old samples.

Context length is fixed (64 x 15m = 16h). How fast old regimes are forgotten
is a hyperparameter: sample weight = 0.5 ** (age_bars / half_life_bars).

If a chosen value sits on the edge of its range, the range is shifted that
way and more trials are run. The last year is evaluated once, after search.

Artifacts: artifacts/dl_forget/
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from automl_dl.models import DecisionPatchModel, SequenceLSTMModel, TemporalTransformerModel
from automl_dl.pipeline import DEFAULT_FEATURES
from run_move_context_compare import (
    QUANTILES,
    evaluate,
    load_15m,
    prediction_frame,
    splitter_for,
)

CONTEXT = 64
OUT = Path("artifacts/dl_forget")
DEVICE = torch.device("cpu")
SEED = 42
INITIAL_TRIALS = 6
EXTRA_TRIALS = 4
MAX_SHIFTS = 2
FAMILIES = ("PatchTST", "TemporalTransformer", "LSTM")


def log(msg: str) -> None:
    print(msg, flush=True)


class SeqDS(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        moves: np.ndarray,
        weights: np.ndarray,
        indices: np.ndarray,
    ) -> None:
        self.features = features.astype(np.float32)
        self.labels = (labels.astype(np.int64) + 1).clip(0, 2)
        self.moves = moves.astype(np.float32)
        self.weights = weights.astype(np.float32)
        valid = indices.astype(np.int64)
        self.valid = valid[valid >= CONTEXT - 1]

    def __len__(self) -> int:
        return len(self.valid)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        end = int(self.valid[i])
        window = self.features[end - CONTEXT + 1 : end + 1]
        mean = window.mean(axis=0, keepdims=True)
        std = np.maximum(window.std(axis=0, keepdims=True), 1e-6)
        window = (window - mean) / std
        return (
            torch.from_numpy(np.ascontiguousarray(window)),
            torch.tensor(self.labels[end]),
            torch.tensor(self.moves[end]),
            torch.tensor(self.weights[end]),
        )


def forgetting_weights(n: int, train_idx: np.ndarray, half_life: float) -> np.ndarray:
    """Newer training bars weigh more. Age is measured in 15m bars."""
    weights = np.zeros(n, dtype=np.float32)
    newest = int(np.max(train_idx))
    age = newest - train_idx.astype(np.int64)
    weights[train_idx] = np.power(0.5, age / half_life).astype(np.float32)
    return weights


def class_weights(labels: np.ndarray) -> torch.Tensor:
    counts = np.bincount((labels.astype(np.int64) + 1).clip(0, 2), minlength=3).astype(np.float64)
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def weighted_loss(
    outputs: dict[str, torch.Tensor],
    *,
    direction: torch.Tensor,
    future_return: torch.Tensor,
    sample_weight: torch.Tensor,
    class_weight: torch.Tensor,
) -> torch.Tensor:
    ce = F.cross_entropy(
        outputs["direction_logits"],
        direction,
        weight=class_weight.to(direction.device),
        reduction="none",
    )
    pred = outputs["return_quantiles"]
    levels = pred.new_tensor(QUANTILES).view(1, -1)
    error = future_return.view(-1, 1) - pred
    pinball = torch.maximum(levels * error, (levels - 1.0) * error).mean(dim=-1)
    weight = sample_weight.clamp_min(1e-8)
    return ((ce + pinball) * weight).sum() / weight.sum()


def build_model(family: str, n_features: int, params: dict) -> torch.nn.Module:
    common = {
        "quantiles": QUANTILES,
        "d_model": int(params["d_model"]),
        "n_heads": int(params["n_heads"]),
        "n_layers": int(params["n_layers"]),
        "dropout": float(params["dropout"]),
    }
    if family == "PatchTST":
        return DecisionPatchModel(
            context_length=CONTEXT,
            patch_length=int(params["patch_length"]),
            input_features=n_features,
            **common,
        )
    if family == "TemporalTransformer":
        return TemporalTransformerModel(
            context_length=CONTEXT,
            input_features=n_features,
            **common,
        )
    return SequenceLSTMModel(
        input_features=n_features,
        quantiles=QUANTILES,
        hidden_size=int(params["d_model"]),
        n_layers=int(params["n_layers"]),
        dropout=float(params["dropout"]),
    )


def train_model(
    x: np.ndarray,
    y: np.ndarray,
    move: np.ndarray,
    train_idx: np.ndarray,
    params: dict,
    family: str,
) -> torch.nn.Module:
    weights = forgetting_weights(len(x), train_idx, float(params["half_life"]))
    ds = SeqDS(x, y, move, weights, train_idx)
    loader = DataLoader(ds, batch_size=int(params["batch_size"]), shuffle=True)
    model = build_model(family, int(x.shape[1]), params).to(DEVICE)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(params["lr"]),
        weight_decay=float(params["weight_decay"]),
    )
    cw = class_weights(y[train_idx])
    model.train()
    for _ in range(int(params["epochs"])):
        for xb, yb, rb, wb in loader:
            opt.zero_grad(set_to_none=True)
            loss = weighted_loss(
                model(xb.to(DEVICE)),
                direction=yb.to(DEVICE),
                future_return=rb.to(DEVICE),
                sample_weight=wb.to(DEVICE),
                class_weight=cw,
            )
            loss.backward()
            opt.step()
    return model


def predict_model(
    model: torch.nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    move: np.ndarray,
    indices: np.ndarray,
    index: pd.Index,
    batch_size: int,
) -> pd.DataFrame:
    ends = [int(i) for i in np.asarray(indices) if int(i) >= CONTEXT - 1]
    probs_parts: list[np.ndarray] = []
    q_parts: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(ends), batch_size):
            chunk = ends[start : start + batch_size]
            windows = np.empty((len(chunk), CONTEXT, x.shape[1]), dtype=np.float32)
            for row, end in enumerate(chunk):
                window = x[end - CONTEXT + 1 : end + 1].astype(np.float32)
                mean = window.mean(axis=0, keepdims=True)
                std = np.maximum(window.std(axis=0, keepdims=True), 1e-6)
                windows[row] = (window - mean) / std
            out = model(torch.from_numpy(windows).to(DEVICE))
            probs = torch.softmax(out["direction_logits"], dim=-1).cpu().numpy()
            probs = probs / np.clip(probs.sum(axis=1, keepdims=True), 1e-8, None)
            probs_parts.append(probs)
            q_parts.append(out["return_quantiles"].cpu().numpy())
    chosen = np.asarray(ends)
    probs = np.vstack(probs_parts)
    return prediction_frame(
        index[chosen],
        y[chosen],
        move[chosen],
        probs.argmax(axis=1) - 1,
        probs,
        np.vstack(q_parts),
    )


def oof_predict(
    panel: pd.DataFrame,
    cols: list[str],
    params: dict,
    family: str,
) -> pd.DataFrame:
    x = panel[cols].to_numpy(dtype=float)
    y = panel["label"].to_numpy(dtype=int)
    move = panel["signed_move"].to_numpy(dtype=float)
    parts = []
    for fold, (tr, va) in enumerate(splitter_for(len(panel)).split(len(panel))):
        model = train_model(x, y, move, np.asarray(tr), params, family)
        part = predict_model(
            model, x, y, move, np.asarray(va), panel.index, int(params["batch_size"])
        )
        parts.append(part.assign(fold=fold))
    return pd.concat(parts).sort_index()


def fit_predict_holdout(
    full: pd.DataFrame,
    train_end: int,
    cols: list[str],
    params: dict,
    family: str,
) -> pd.DataFrame:
    x = full[cols].to_numpy(dtype=float)
    y = full["label"].to_numpy(dtype=int)
    move = full["signed_move"].to_numpy(dtype=float)
    model = train_model(x, y, move, np.arange(train_end), params, family)
    return predict_model(
        model,
        x,
        y,
        move,
        np.arange(train_end, len(full)),
        full.index,
        int(params["batch_size"]),
    )


def trading_score(metrics: dict[str, float]) -> float:
    n_trades = float(metrics.get("trading_trade_count", 0.0))
    if n_trades < 10:
        return -1.0 + 0.01 * n_trades
    return (
        float(metrics.get("trading_sharpe", 0.0))
        - 2.0 * abs(float(metrics.get("trading_max_drawdown", 0.0)))
        + 0.5 * float(metrics.get("trading_total_return", 0.0))
    )


def default_space(family: str) -> dict:
    space: dict = {
        "lr": {"kind": "float", "low": 1e-4, "high": 3e-3, "log": True},
        "weight_decay": {"kind": "float", "low": 1e-6, "high": 1e-2, "log": True},
        "dropout": {"kind": "float", "low": 0.0, "high": 0.4, "log": False},
        "n_layers": {"kind": "int", "low": 1, "high": 3},
        "epochs": {"kind": "int", "low": 2, "high": 5},
        "half_life": {"kind": "float", "low": 96.0, "high": 35040.0, "log": True},
        "d_model": {"kind": "cat", "choices": [32, 64]},
        "batch_size": {"kind": "cat", "choices": [128, 256]},
    }
    if family != "LSTM":
        space["n_heads"] = {"kind": "cat", "choices": [2, 4]}
    if family == "PatchTST":
        space["patch_length"] = {"kind": "cat", "choices": [4, 8, 16]}
    return space


def suggest(trial: optuna.Trial, space: dict) -> dict:
    params: dict = {}
    for name, spec in space.items():
        if spec["kind"] == "float":
            params[name] = trial.suggest_float(name, spec["low"], spec["high"], log=spec["log"])
        elif spec["kind"] == "int":
            params[name] = trial.suggest_int(name, spec["low"], spec["high"])
        else:
            params[name] = trial.suggest_categorical(name, spec["choices"])
    if "n_heads" not in params:
        params["n_heads"] = 1
    d_model = int(params["d_model"])
    n_heads = int(params["n_heads"])
    if d_model % n_heads != 0:
        raise optuna.TrialPruned()
    if "patch_length" in params and CONTEXT % int(params["patch_length"]) != 0:
        raise optuna.TrialPruned()
    return params


def _near_edge(value: float, low: float, high: float, *, log: bool) -> str | None:
    if log:
        lo, hi, val = np.log(low), np.log(high), np.log(max(value, 1e-12))
    else:
        lo, hi, val = float(low), float(high), float(value)
    span = hi - lo
    if span <= 0:
        return None
    if val <= lo + 0.08 * span:
        return "low"
    if val >= hi - 0.08 * span:
        return "high"
    return None


def shift_space(space: dict, best: dict) -> tuple[dict, list[str]]:
    """Move a range when the best trial sits on its boundary."""
    updated = json.loads(json.dumps(space))
    moved: list[str] = []
    for name, spec in updated.items():
        if name not in best:
            continue
        if spec["kind"] == "cat":
            choices = [int(choice) for choice in spec["choices"]]
            if int(best[name]) not in choices:
                continue
            index = choices.index(int(best[name]))
            if index == 0 and choices[0] >= 2:
                smaller = max(1, choices[0] // 2)
                if name == "patch_length" and CONTEXT % smaller != 0:
                    smaller = choices[0]
                if smaller < choices[0]:
                    spec["choices"] = [smaller, choices[0], choices[1]]
                    moved.append(f"{name}->low")
            elif index == len(choices) - 1:
                larger = choices[-1] * 2
                if name == "patch_length" and CONTEXT % larger != 0:
                    larger = choices[-1]
                if larger > choices[-1]:
                    spec["choices"] = [choices[-2], choices[-1], larger]
                    moved.append(f"{name}->high")
            continue
        edge = _near_edge(
            float(best[name]),
            float(spec["low"]),
            float(spec["high"]),
            log=bool(spec.get("log", False)),
        )
        if edge is None:
            continue
        if spec.get("log"):
            lo, hi = np.log(spec["low"]), np.log(spec["high"])
            span = hi - lo
            if edge == "high":
                lo, hi = hi - 0.25 * span, hi + span
            else:
                lo, hi = lo - span, lo + 0.25 * span
            spec["low"], spec["high"] = float(np.exp(lo)), float(np.exp(hi))
        else:
            lo, hi = float(spec["low"]), float(spec["high"])
            span = hi - lo
            if edge == "high":
                lo, hi = hi - 0.25 * span, hi + span
            else:
                lo, hi = lo - span, lo + 0.25 * span
            if spec["kind"] == "int":
                lo, hi = int(np.floor(lo)), int(np.ceil(hi))
            spec["low"], spec["high"] = lo, hi
        if name == "dropout":
            spec["low"] = max(0.0, float(spec["low"]))
            spec["high"] = min(0.7, float(spec["high"]))
        if name == "n_layers":
            spec["low"] = max(1, int(spec["low"]))
            spec["high"] = min(8, int(spec["high"]))
        if name == "epochs":
            spec["low"] = max(1, int(spec["low"]))
            spec["high"] = min(20, int(spec["high"]))
        if name == "half_life":
            spec["low"] = max(16.0, float(spec["low"]))
            spec["high"] = min(96.0 * 365 * 5, float(spec["high"]))
        if name == "lr":
            spec["low"] = max(1e-5, float(spec["low"]))
            spec["high"] = min(1e-2, float(spec["high"]))
        if name == "weight_decay":
            spec["low"] = max(1e-8, float(spec["low"]))
            spec["high"] = min(0.1, float(spec["high"]))
        moved.append(f"{name}->{edge}")
    return updated, moved


def optimize_family(
    family: str,
    train: pd.DataFrame,
    candles: pd.DataFrame,
    cols: list[str],
) -> tuple[dict, list[dict]]:
    space = default_space(family)
    records: list[dict] = []
    best_params: dict | None = None
    best_score = -1e18
    for round_id in range(MAX_SHIFTS + 1):
        n_trials = INITIAL_TRIALS if round_id == 0 else EXTRA_TRIALS
        log(f"=== {family} round {round_id} trials={n_trials} space={json.dumps(space)} ===")

        def objective(trial: optuna.Trial) -> float:
            nonlocal best_params, best_score
            params = suggest(trial, space)
            preds = oof_predict(train, cols, params, family)
            metrics = evaluate(train, candles, preds, "15m")
            score = trading_score(metrics)
            trial.set_user_attr("metrics", {k: float(v) for k, v in metrics.items()})
            log(
                f"  [{family} r{round_id} t{trial.number}] score={score:.3f} "
                f"ret={metrics.get('trading_total_return', 0):.3f} "
                f"n={metrics.get('trading_trade_count', 0):.0f} "
                f"half_life={params['half_life']:.0f}"
            )
            row = {
                "family": family,
                "round": round_id,
                "score": score,
                **params,
                **{f"m_{k}": v for k, v in metrics.items()},
            }
            records.append(row)
            if score > best_score:
                best_score = score
                best_params = params
            return score

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(
                seed=SEED + round_id + FAMILIES.index(family) * 17
            ),
        )
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
        assert best_params is not None
        space, moved = shift_space(space, best_params)
        if not moved:
            log(f"{family}: best is inside the ranges, stop shifting")
            break
        log(f"{family}: shifted {moved}")
    assert best_params is not None
    return best_params, records


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    panel, candles = load_15m()
    cutoff = panel.index.max() - pd.DateOffset(years=1)
    train = panel.loc[panel.index < cutoff].copy()
    test = panel.loc[panel.index >= cutoff].copy()
    full = pd.concat([train, test])
    cols = list(DEFAULT_FEATURES)
    log(
        f"DL-only | fixed context={CONTEXT} bars | "
        f"train<{cutoff} n={len(train):,} holdout n={len(test):,}"
    )
    summary = []
    all_rows: list[dict] = []
    for family in FAMILIES:
        params, rows = optimize_family(family, train, candles, cols)
        all_rows.extend(rows)
        pd.DataFrame(all_rows).to_csv(OUT / "trials.csv", index=False)
        log(f"{family} refit best on full history, test on holdout")
        holdout = fit_predict_holdout(full, len(train), cols, params, family)
        holdout_m = evaluate(test, candles, holdout, "15m")
        summary.append(
            {
                "family": family,
                "context_bars": CONTEXT,
                "best_params": params,
                "holdout": holdout_m,
            }
        )
        log(
            f"{family} holdout ret={holdout_m.get('trading_total_return', 0):.4f} "
            f"n={holdout_m.get('trading_trade_count', 0):.0f} "
            f"ba={holdout_m.get('model_balanced_accuracy', 0):.3f} "
            f"half_life={params['half_life']:.0f}"
        )
        (OUT / "best.json").write_text(
            json.dumps(summary, indent=2, default=float),
            encoding="utf-8",
        )
    log(f"wrote {OUT}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        sys.exit(1)
