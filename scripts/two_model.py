"""Two learned models. Everything else is a formula.

1. PatchTST. One network, one job. This script compares three jobs on the
   validation half-year and keeps the best:
   - three point forecasts (the old head);
   - quantiles 10%, 50%, 90% of the next three-hour return;
   - the absolute three-hour return.
2. One CatBoost. It decides up, down or flat for the ATR barrier.
   Its inputs are lagged returns, ATR, volume, the hour, and the PatchTST outputs.

ATR, returns, the hour and position size 1 / predicted width are formulas.
No third learned model.

The test year is not used to choose the PatchTST job.

Usage (PYTHONPATH=scripts):
    python scripts/two_model.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import atr_catboost as ac
import next3_dl as base
import numpy as np
import pandas as pd
import patchtst_tune as pt
import torch
from sklearn.metrics import log_loss
from torch import nn

OUT = Path("reports/two_model")
ALPHAS = (0.1, 0.5, 0.9)
CAT_PARAMS = {
    "depth": 8,
    "lr": 0.024792244295566937,
    "l2": 0.3591127471229761,
    "random_strength": 0.5094912586937067,
    "min_data": 138,
}


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def pinball_np(y: np.ndarray, pred: np.ndarray, alpha: float) -> float:
    error = y - pred
    return float(np.mean(np.maximum(alpha * error, (alpha - 1) * error)))


def predict_raw(net: nn.Module, data: base.Data, rows: np.ndarray, params: dict) -> np.ndarray:
    net.eval()
    pieces = []
    chunks = torch.from_numpy(rows).to(base.DEVICE).split(8192)
    with torch.no_grad(), torch.autocast(
        base.DEVICE.type, dtype=torch.bfloat16, enabled=base.DEVICE.type == "cuda"
    ):
        for chunk in chunks:
            x = base.batch_x(data, chunk, params["window"], params["inputs"])
            pieces.append(net(x).float().cpu().numpy())
    return np.concatenate(pieces)


def fit_head(
    data: base.Data,
    params: dict,
    y_all: np.ndarray,
    kind: str,
) -> np.ndarray:
    """Train one PatchTST head. Returns predictions on every finite row, shape [n, k]."""
    train = base.select_train(data, params)
    val = base.eval_rows(data, "val", params)
    train = train[np.isfinite(y_all[train])]
    val = val[np.isfinite(y_all[val])]
    y_train = torch.from_numpy(y_all[train].astype(np.float32)).to(base.DEVICE)
    train_rows = torch.from_numpy(train).to(base.DEVICE)
    out_dim = 3 if kind == "quantile" else 1
    torch.manual_seed(0)
    net = pt.PatchTSTEx(params, base.channels(params["inputs"])).to(base.DEVICE)
    net.head = nn.Linear(net.head.in_features, out_dim).to(base.DEVICE)
    optim = torch.optim.AdamW(net.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    alphas = torch.tensor(ALPHAS, dtype=torch.float32, device=base.DEVICE)
    best_loss, best_state, bad = np.inf, None, 0
    rng = np.random.default_rng(0)
    for epoch in range(1, pt.MAX_EPOCHS + 1):
        net.train()
        for _ in range(pt.STEPS_PER_EPOCH):
            pick = torch.from_numpy(rng.integers(0, len(train), params["batch"])).to(base.DEVICE)
            amp = torch.autocast(
                base.DEVICE.type, dtype=torch.bfloat16, enabled=base.DEVICE.type == "cuda"
            )
            with amp:
                raw = net(base.batch_x(data, train_rows[pick], params["window"], params["inputs"]))
                raw = raw.float()
            target = y_train[pick]
            if kind == "quantile":
                error = target.unsqueeze(1) - raw
                loss = torch.maximum(alphas * error, (alphas - 1) * error).mean()
            else:
                loss = nn.functional.mse_loss(torch.nn.functional.softplus(raw.squeeze(1)), target)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optim.step()
        pred_val = raw_to_output(predict_raw(net, data, val, params), kind)
        actual = y_all[val]
        if kind == "quantile":
            losses = [pinball_np(actual, pred_val[:, i], a) for i, a in enumerate(ALPHAS)]
            score = float(np.mean(losses))
        else:
            score = float(np.mean((pred_val[:, 0] - actual) ** 2))
        log(f"{kind} epoch {epoch} val {score:.6f}")
        if score < best_loss - 1e-8:
            best_loss, bad = score, 0
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= pt.PATIENCE:
                break
    assert best_state is not None
    net.load_state_dict(best_state)
    rows = np.concatenate([data.rows[name] for name in ("train", "val", "test")])
    pred = raw_to_output(predict_raw(net, data, rows, params), kind)
    full = np.full((len(base.ASSETS) * data.t_count, pred.shape[1]), np.nan)
    full[rows] = pred
    del net
    return full


def raw_to_output(raw: np.ndarray, kind: str) -> np.ndarray:
    if kind == "vol":
        return np.log1p(np.exp(np.clip(raw, -20, 20)))
    ordered = np.sort(raw, axis=1)
    return ordered


def future_vector(frame: pd.DataFrame) -> np.ndarray:
    return frame["future"].to_numpy(np.float64)


def attach_columns(frame: pd.DataFrame, values: np.ndarray, columns: list[str]) -> None:
    for i, column in enumerate(columns):
        frame[column] = values[:, i]


def role_table(
    frame: pd.DataFrame,
    masks: dict[str, np.ndarray],
    columns: list[str],
) -> dict[str, float]:
    usable = frame["label"].notna() & np.isfinite(frame[columns]).all(axis=1)
    parts = {
        split: ac.xy(frame.loc[masks[split] & usable.to_numpy()], columns)
        for split in ("train", "val", "test")
    }
    model = ac.fit_model(CAT_PARAMS, parts["train"], parts["val"], early=True, iterations=ac.TREE_CAP)
    val_frame = frame.loc[masks["val"] & usable.to_numpy()].reset_index(drop=True)
    test_frame = frame.loc[masks["test"] & usable.to_numpy()].reset_index(drop=True)
    proba_val = model.predict_proba(parts["val"][0])
    proba_test = model.predict_proba(parts["test"][0])
    tau = ac.choose_tau(proba_val, val_frame["future"].to_numpy(), val_frame["t"].to_numpy() % ac.HORIZON)
    side = ac.sides(proba_test, tau)
    phase = (test_frame["t"].to_numpy() % ac.HORIZON) == 0
    take = phase & (side != 0)
    future = test_frame["future"].to_numpy()
    pnl = side[take] * future[take]
    return {
        "val_logloss": float(log_loss(parts["val"][1], proba_val)),
        "test_logloss": float(log_loss(parts["test"][1], proba_test)),
        "tau": tau,
        "trades": int(take.sum()),
        "mean_bp": float(pnl.mean() * 1e4) if take.any() else np.nan,
        "hit_rate": float((np.sign(future[take]) == side[take]).mean()) if take.any() else np.nan,
        "trees": int(model.tree_count_),
    }


def direct_scores(frame: pd.DataFrame, masks: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    for split in ("val", "test"):
        part = frame.loc[masks[split]].dropna(subset=["future", "pt_q10", "pt_vol"])
        y = part["future"].to_numpy()
        for alpha, column in ((0.1, "pt_q10"), (0.5, "pt_q50"), (0.9, "pt_q90")):
            model_loss = pinball_np(y, part[column].to_numpy(), alpha)
            constant = float(np.quantile(frame.loc[masks["train"], "future"].dropna(), alpha))
            base_loss = pinball_np(y, np.full(len(y), constant), alpha)
            rows.append(
                {
                    "split": split,
                    "target": column,
                    "skill": 1 - model_loss / base_loss,
                    "coverage_hint": float(((y >= part["pt_q10"]) & (y <= part["pt_q90"])).mean()),
                }
            )
        width = np.abs(y)
        sse = np.sum((part["pt_vol"].to_numpy() - width) ** 2)
        base = np.sum((width - width.mean()) ** 2)
        rows.append({"split": split, "target": "pt_vol", "r2": 1 - sse / base, "skill": np.nan})
    return pd.DataFrame(rows)


def run() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = base.load()
    params = json.loads(Path("reports/patchtst/config.json").read_text(encoding="utf-8"))["config"]
    frame = ac.attach_forecasts(ac.market_frame(data), ac.regression_forecasts(data))
    masks = ac.split_of(data)
    y = future_vector(frame)
    ok = np.isfinite(y)
    y_abs = np.abs(y)

    log("training PatchTST quantile head")
    quant = fit_head(data, params, y, "quantile")
    attach_columns(frame, quant, ["pt_q10", "pt_q50", "pt_q90"])
    frame.loc[~ok, ["pt_q10", "pt_q50", "pt_q90"]] = np.nan
    frame["pt_width"] = frame["pt_q90"] - frame["pt_q10"]

    log("training PatchTST volatility head")
    vol = fit_head(data, params, y_abs, "vol")
    frame["pt_vol"] = vol[:, 0]
    frame.loc[~ok, "pt_vol"] = np.nan

    scores = direct_scores(frame, masks)
    scores.to_csv(OUT / "patchtst_scores.csv", index=False)
    log(scores.round(4).to_string(index=False))

    roles = {
        "math_only": ac.PRICE_FEATURES,
        "point": ac.PRICE_FEATURES + ac.PATCH_FEATURES,
        "quantile": ac.PRICE_FEATURES + ["pt_q10", "pt_q50", "pt_q90", "pt_width"],
        "volatility": ac.PRICE_FEATURES + ["pt_vol"],
    }
    rows = []
    for name, columns in roles.items():
        metrics = role_table(frame, masks, columns)
        metrics["role"] = name
        rows.append(metrics)
        log(f"{name} val {metrics['val_logloss']:.4f} test {metrics['test_logloss']:.4f} bp {metrics['mean_bp']}")
    table = pd.DataFrame(rows).sort_values("val_logloss")
    table.to_csv(OUT / "roles.csv", index=False)
    winner = str(table.iloc[0]["role"])
    choice = {
        "models": ["PatchTST", "CatBoost"],
        "patchtst_job": winner,
        "chosen_on": "validation logloss of the single CatBoost",
        "formulas": ["ATR(14)", "lagged log returns", "hour sin/cos", "volume vs 24h mean"],
    }
    (OUT / "architecture.json").write_text(json.dumps(choice, indent=1), encoding="utf-8")
    log(f"winner {winner}")
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    run()
