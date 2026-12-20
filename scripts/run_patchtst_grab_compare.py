"""Compare DecisionPatchModel (PatchTST-style) feature ablations on BTC Oct 2024."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from automl_dl.data import BinanceOHLCVStore, mark_candle_availability
from automl_dl.evaluation import forecast_metrics
from automl_dl.features import add_market_features
from automl_dl.labels import forward_return_targets, triple_barrier_labels
from automl_dl.liquidity import build_grab_feature_frame
from automl_dl.models.decision_patch import DecisionPatchModel, decision_patch_loss
from automl_dl.pipeline import DEFAULT_FEATURES
from automl_dl.trading import RiskEngine, RiskParameters, backtest_signals, trading_metrics
from automl_dl.validation import PurgedWalkForwardSplit

SYMBOL = "BTC/USDT"
DECISION = "15m"
HORIZON = 16
CONTEXT = 32
PATCH = 4
DATA = Path("data")
OUT = Path("artifacts/grab_ablation")
WINDOW_START = "2024-10-01"
WINDOW_END = "2024-11-01"
DEVICE = torch.device("cpu")
EPOCHS = 8
BATCH = 64
LR = 1e-3
QUANTILES = (0.1, 0.5, 0.9)


class SequenceTable(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        returns: np.ndarray,
        *,
        indices: np.ndarray,
        context: int,
    ) -> None:
        self.features = features.astype(np.float32)
        self.labels = labels.astype(np.int64)
        # map {-1,0,1} -> {0,1,2}
        self.labels = self.labels + 1
        self.returns = returns.astype(np.float32)
        self.indices = indices.astype(np.int64)
        self.context = context
        self.valid = self.indices[self.indices >= context - 1]

    def __len__(self) -> int:
        return len(self.valid)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        end = int(self.valid[i])
        start = end - self.context + 1
        window = self.features[start : end + 1]
        # window normalize
        mean = window.mean(axis=0, keepdims=True)
        std = window.std(axis=0, keepdims=True)
        std = np.maximum(std, 1e-6)
        window = (window - mean) / std
        return (
            torch.from_numpy(window),
            torch.tensor(self.labels[end]),
            torch.tensor(self.returns[end]),
        )


def _build_panel(trade_grab: pd.DataFrame | None, mode: str) -> tuple[pd.DataFrame, list[str]]:
    store = BinanceOHLCVStore(DATA)
    candles = store.load(SYMBOL, DECISION)
    candles.index = pd.to_datetime(candles.index, utc=True)
    candles = candles.loc[(candles.index >= WINDOW_START) & (candles.index < WINDOW_END)].copy()
    featured = add_market_features(candles)
    labels = triple_barrier_labels(featured, horizon=HORIZON)
    returns = forward_return_targets(featured, (HORIZON,))
    table = featured[list(DEFAULT_FEATURES)].copy()
    table = table.join(labels).join(returns)
    feature_cols = list(DEFAULT_FEATURES)

    if trade_grab is not None and mode != "candles_only":
        tg = trade_grab.sort_index().add_prefix("tg_")
        table = pd.merge_asof(
            table.sort_index(),
            tg,
            left_index=True,
            right_index=True,
            direction="backward",
            allow_exact_matches=True,
        )
        tg_cols = [c for c in table.columns if c.startswith("tg_")]
        table[tg_cols] = table[tg_cols].fillna(0.0)
        if mode == "candles_plus_imbalance":
            keep = [
                c
                for c in tg_cols
                if any(x in c for x in ("imbalance_", "trade_intensity_z_"))
            ]
        else:
            keep = tg_cols
        feature_cols = feature_cols + keep

    table = table.dropna(subset=[*feature_cols, "label", f"return_h{HORIZON}"])
    return table, feature_cols


def _train_fold(
    model: DecisionPatchModel,
    train_loader: DataLoader,
    *,
    epochs: int,
) -> None:
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    model.train()
    for _ in range(epochs):
        for xb, yb, rb in train_loader:
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)
            rb = rb.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            out = model(xb)
            loss = decision_patch_loss(
                out, direction=yb, future_return=rb, quantiles=QUANTILES
            )
            loss.backward()
            opt.step()


@torch.no_grad()
def _predict(
    model: DecisionPatchModel,
    features: np.ndarray,
    indices: np.ndarray,
) -> pd.DataFrame:
    model.eval()
    rows = []
    for end in indices:
        if end < CONTEXT - 1:
            continue
        window = features[end - CONTEXT + 1 : end + 1].astype(np.float32)
        mean = window.mean(axis=0, keepdims=True)
        std = np.maximum(window.std(axis=0, keepdims=True), 1e-6)
        window = (window - mean) / std
        xb = torch.from_numpy(window).unsqueeze(0).to(DEVICE)
        out = model(xb)
        logits = out["direction_logits"].squeeze(0).cpu().numpy()
        probs = torch.softmax(out["direction_logits"], dim=-1).squeeze(0).cpu().numpy()
        q = out["return_quantiles"].squeeze(0).cpu().numpy()
        rows.append(
            {
                "i": int(end),
                "predicted_direction": int(logits.argmax()) - 1,
                "probability_short": float(probs[0]),
                "probability_flat": float(probs[1]),
                "probability_long": float(probs[2]),
                "return_q0.1": float(q[0]),
                "return_q0.5": float(q[1]),
                "return_q0.9": float(q[2]),
            }
        )
    return pd.DataFrame(rows)


def _run_mode(name: str, trade_grab: pd.DataFrame | None, *, risk_filter: bool) -> dict:
    table, feature_cols = _build_panel(trade_grab, name if not risk_filter else "candles_plus_grab")
    if risk_filter and trade_grab is not None and not any(c.startswith("tg_") for c in table.columns):
        tg = trade_grab.sort_index().add_prefix("tg_")
        table = pd.merge_asof(
            table.sort_index(),
            tg,
            left_index=True,
            right_index=True,
            direction="backward",
            allow_exact_matches=True,
        )
        tg_cols = [c for c in table.columns if c.startswith("tg_")]
        table[tg_cols] = table[tg_cols].fillna(0.0)

    features = table[feature_cols].to_numpy(dtype=float)
    labels = table["label"].to_numpy(dtype=int)
    returns = table[f"return_h{HORIZON}"].to_numpy(dtype=float)
    n = len(table)
    splitter = PurgedWalkForwardSplit(
        n_splits=2,
        test_size=max(40, n // 8),
        label_horizon=HORIZON,
        embargo=HORIZON,
        min_train_size=max(80, n // 3),
    )

    pred_parts: list[pd.DataFrame] = []
    for fold, (train_idx, val_idx) in enumerate(splitter.split(n)):
        train_idx = np.asarray(train_idx)
        val_idx = np.asarray(val_idx)
        train_ds = SequenceTable(
            features, labels, returns, indices=train_idx, context=CONTEXT
        )
        if len(train_ds) < 16:
            continue
        loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True, drop_last=False)
        model = DecisionPatchModel(
            context_length=CONTEXT,
            patch_length=PATCH,
            input_features=len(feature_cols),
            quantiles=QUANTILES,
            d_model=64,
            n_heads=4,
            n_layers=2,
        ).to(DEVICE)
        _train_fold(model, loader, epochs=EPOCHS)
        part = _predict(model, features, val_idx)
        part["fold"] = fold
        part["actual_direction"] = labels[part["i"].to_numpy()]
        part["actual_return"] = returns[part["i"].to_numpy()]
        part.index = table.index[part["i"].to_numpy()]
        pred_parts.append(part)

    if not pred_parts:
        raise RuntimeError(f"no predictions for {name}")
    preds = pd.concat(pred_parts).sort_index()
    metrics = forecast_metrics(
        direction_true=preds["actual_direction"].to_numpy(dtype=int),
        direction_predicted=preds["predicted_direction"].to_numpy(dtype=int),
        direction_probabilities=preds[
            ["probability_short", "probability_flat", "probability_long"]
        ].to_numpy(dtype=float),
        return_true=preds["actual_return"].to_numpy(dtype=float),
        return_quantiles=np.column_stack(
            [preds[f"return_q{q:g}"] for q in QUANTILES]
        ),
        quantiles=QUANTILES,
    )

    engine = RiskEngine(RiskParameters(round_trip_cost=0.0024, max_holding_bars=HORIZON))
    decision_candles = BinanceOHLCVStore(DATA).load(SYMBOL, DECISION)
    decision_candles.index = pd.to_datetime(decision_candles.index, utc=True)
    decision_candles = decision_candles.loc[
        (decision_candles.index >= WINDOW_START) & (decision_candles.index < WINDOW_END)
    ]
    atr = (
        add_market_features(decision_candles)["atr_pct"]
        .reindex(preds.index)
        .ffill()
        .fillna(0.01)
        .to_numpy(dtype=float)
    )
    active = (
        table["tg_strong_grab_active"].reindex(preds.index).fillna(0.0).to_numpy(dtype=float)
        if risk_filter and "tg_strong_grab_active" in table.columns
        else None
    )
    sides = (
        table["tg_grab_side"].reindex(preds.index).fillna(0.0).to_numpy(dtype=float)
        if risk_filter and "tg_grab_side" in table.columns
        else None
    )
    signal_rows = []
    for i, (_, row) in enumerate(preds.iterrows()):
        signal = engine.decide(
            direction_probabilities=row[
                ["probability_short", "probability_flat", "probability_long"]
            ].to_numpy(dtype=float),
            return_quantiles=row[["return_q0.1", "return_q0.5", "return_q0.9"]].to_numpy(
                dtype=float
            ),
            atr_return=float(atr[i]),
            strong_grab_active=bool(active[i] > 0.5) if active is not None else False,
            grab_side=int(sides[i]) if sides is not None else 0,
        )
        signal_rows.append(
            {
                "side": signal.side,
                "take_profit_return": signal.take_profit_return,
                "stop_loss_return": signal.stop_loss_return,
                "max_holding_bars": signal.max_holding_bars,
            }
        )
    signals = pd.DataFrame(signal_rows, index=preds.index)
    store = BinanceOHLCVStore(DATA)
    candles = mark_candle_availability(
        store.load(SYMBOL, DECISION)[["open", "high", "low", "close"]],
        DECISION,
    ).loc[preds.index]
    trades, equity = backtest_signals(candles, signals)
    trade_m = trading_metrics(trades, equity, periods_per_year=365 * 24 * 4)

    out = {
        "name": f"patchtst_{name}" + ("_risk" if risk_filter and not name.endswith("risk") else ""),
        "model": "DecisionPatchModel",
        "rows": float(len(table)),
        "n_features": float(len(feature_cols)),
        **{f"model_{k}": float(v) for k, v in metrics.items() if np.isfinite(v)},
        **{f"trading_{k}": float(v) for k, v in trade_m.items() if np.isfinite(v)},
    }
    if risk_filter:
        out["name"] = "patchtst_candles_plus_grab_risk"
    return out


def main() -> None:
    store = BinanceOHLCVStore(DATA)
    candles_1m = store.load(SYMBOL, "1m")
    candles_1m.index = pd.to_datetime(candles_1m.index, utc=True)
    candles_1m = candles_1m.loc[
        (candles_1m.index >= WINDOW_START) & (candles_1m.index < WINDOW_END)
    ]
    trade_bars = pd.read_parquet(
        DATA / "raw" / "BTC-USDT" / "trade_features" / "2024-10_1m.parquet"
    ).sort_index()
    trade_bars.index = pd.to_datetime(trade_bars.index, utc=True)
    print("building grab features...")
    trade_grab = build_grab_feature_frame(candles_1m, trade_bars)

    results = []
    for name, tg, risk in [
        ("candles_only", None, False),
        ("candles_plus_imbalance", trade_grab, False),
        ("candles_plus_grab", trade_grab, False),
        ("candles_plus_grab", trade_grab, True),
    ]:
        label = name if not risk else "candles_plus_grab_risk"
        print(f"=== patchtst {label} ===")
        metrics = _run_mode(name, tg, risk_filter=risk)
        results.append(metrics)
        print(json.dumps(metrics, indent=2))

    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(results).set_index("name")
    df.to_csv(OUT / "patchtst_ablation.csv")
    (OUT / "patchtst_ablation.json").write_text(df.to_json(indent=2), encoding="utf-8")

    hgb_path = OUT / "ablation_summary.csv"
    if hgb_path.exists():
        hgb = pd.read_csv(hgb_path).assign(family="HGB")
        patch = df.reset_index().assign(family="PatchTST")
        # unify name keys
        patch["ablation"] = patch["name"].str.replace("patchtst_", "", regex=False)
        hgb["ablation"] = hgb["name"]
        cols = [
            "family",
            "ablation",
            "model_balanced_accuracy",
            "trading_total_return",
            "trading_max_drawdown",
            "trading_trade_count",
            "trading_win_rate",
        ]
        merged = pd.concat(
            [
                hgb.rename(columns=lambda c: c)[
                    [c for c in cols if c in hgb.columns or c in ("family", "ablation")]
                ],
                patch[[c for c in cols if c in patch.columns]],
            ],
            ignore_index=True,
            sort=False,
        )
        merged.to_csv(OUT / "model_comparison.csv", index=False)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
