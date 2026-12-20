"""Checkpoint 3: simple ML models and a small LSTM baseline.

Key metric is balanced accuracy of the triple-barrier label on BTC 1h.
The last year is a fixed out-of-time test. Hyperparameters are chosen on an
inner time slice of the history only.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from automl_dl.data import BinanceOHLCVStore
from automl_dl.features import add_market_features
from automl_dl.labels import triple_barrier_labels
from automl_dl.pipeline import DEFAULT_FEATURES

SYMBOL = "BTC/USDT"
TIMEFRAME = "1h"
HORIZON = 24
TAKE_ATR = 2.0
STOP_ATR = 1.0
TEST_DAYS = 365
EMBARGO = HORIZON
CONTEXT = 24
EPOCHS = 6
BATCH = 512
HIDDEN = 32
SEEDS = (0, 1, 2, 3, 4)
FRACTIONS = (0.10, 0.25, 0.50, 1.00)
AUG_SEEDS = (0, 1, 2)
OUT = Path("reports/checkpoint3")
LABELS = (-1, 0, 1)
LABEL_NAMES = {-1: "SHORT", 0: "FLAT", 1: "LONG"}

BASE_FEATURES = list(DEFAULT_FEATURES)
ENG_FEATURES = BASE_FEATURES + [
    "ret_3",
    "ret_6",
    "ret_12",
    "ret_24",
    "vol_z",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
]


def log(message: str) -> None:
    print(message, flush=True)


def build_panel() -> pd.DataFrame:
    candles = BinanceOHLCVStore(Path("data")).load(SYMBOL, TIMEFRAME)
    candles.index = pd.to_datetime(candles.index, utc=True)
    featured = add_market_features(candles)
    close = featured["close"].astype(float)
    featured["ret_3"] = np.log(close / close.shift(3))
    featured["ret_6"] = np.log(close / close.shift(6))
    featured["ret_12"] = np.log(close / close.shift(12))
    featured["ret_24"] = np.log(close / close.shift(24))
    volume_mean = featured["log_volume"].rolling(24).mean()
    volume_std = featured["log_volume"].rolling(24).std()
    featured["vol_z"] = (featured["log_volume"] - volume_mean) / volume_std
    hour = featured.index.hour.to_numpy()
    dow = featured.index.dayofweek.to_numpy()
    featured["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    featured["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    featured["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    featured["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    labels = triple_barrier_labels(
        featured,
        horizon=HORIZON,
        take_profit_atr=TAKE_ATR,
        stop_loss_atr=STOP_ATR,
    )
    panel = featured.join(labels)
    panel = panel.replace([np.inf, -np.inf], np.nan).dropna(subset=[*ENG_FEATURES, "label"])
    return panel


def time_split(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    test_start = panel.index.max() - pd.Timedelta(days=TEST_DAYS)
    train = panel.loc[panel.index < test_start - pd.Timedelta(hours=EMBARGO)].copy()
    test = panel.loc[panel.index >= test_start].copy()
    return train, test, pd.Timestamp(test_start)


def inner_split(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cut = train.index[int(len(train) * 0.85)]
    inner = train.loc[train.index < cut - pd.Timedelta(hours=EMBARGO)].copy()
    valid = train.loc[train.index >= cut].copy()
    return inner, valid


def score(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=list(LABELS), average="macro")),
        "accuracy": float((y_true == y_pred).mean()),
    }


def scale(
    train: pd.DataFrame,
    other: pd.DataFrame,
    columns: list[str],
) -> tuple[np.ndarray, np.ndarray, StandardScaler]:
    scaler = StandardScaler()
    x_train = scaler.fit_transform(train[columns].to_numpy(dtype=float))
    x_other = scaler.transform(other[columns].to_numpy(dtype=float))
    return x_train, x_other, scaler


def fit_logreg(x: np.ndarray, y: np.ndarray, c: float, seed: int = 0) -> LogisticRegression:
    model = LogisticRegression(
        C=c,
        class_weight="balanced",
        max_iter=500,
        random_state=seed,
    )
    model.fit(x, y)
    return model


def fit_knn(x: np.ndarray, y: np.ndarray, k: int, weights: str) -> KNeighborsClassifier:
    model = KNeighborsClassifier(n_neighbors=k, weights=weights, n_jobs=-1)
    model.fit(x, y)
    return model


def select_logreg(inner: pd.DataFrame, valid: pd.DataFrame, columns: list[str]) -> dict:
    y_inner = inner["label"].to_numpy(dtype=int)
    y_valid = valid["label"].to_numpy(dtype=int)
    best: dict | None = None
    rows = []
    for c in (0.01, 0.1, 1.0, 10.0):
        x_inner, x_valid, _ = scale(inner, valid, columns)
        pred = fit_logreg(x_inner, y_inner, c).predict(x_valid)
        metrics = score(y_valid, pred)
        row = {"model": "logreg", "features": len(columns), "C": c, **metrics}
        rows.append(row)
        log(f"  logreg C={c} BA={metrics['balanced_accuracy']:.4f}")
        if best is None or metrics["balanced_accuracy"] > best["balanced_accuracy"]:
            best = row
    assert best is not None
    return {"best": best, "grid": rows}


def select_knn(inner: pd.DataFrame, valid: pd.DataFrame, columns: list[str]) -> dict:
    y_inner = inner["label"].to_numpy(dtype=int)
    y_valid = valid["label"].to_numpy(dtype=int)
    x_inner, x_valid, _ = scale(inner, valid, columns)
    best: dict | None = None
    rows = []
    for k in (5, 15, 31, 51):
        for weights in ("uniform", "distance"):
            pred = fit_knn(x_inner, y_inner, k, weights).predict(x_valid)
            metrics = score(y_valid, pred)
            row = {"model": "knn", "features": len(columns), "k": k, "weights": weights, **metrics}
            rows.append(row)
            log(f"  knn k={k} {weights} BA={metrics['balanced_accuracy']:.4f}")
            if best is None or metrics["balanced_accuracy"] > best["balanced_accuracy"]:
                best = row
    assert best is not None
    return {"best": best, "grid": rows}


def evaluate_tabular(
    train: pd.DataFrame,
    test: pd.DataFrame,
    columns: list[str],
    kind: str,
    params: dict,
) -> dict[str, float]:
    y_train = train["label"].to_numpy(dtype=int)
    y_test = test["label"].to_numpy(dtype=int)
    x_train, x_test, _ = scale(train, test, columns)
    if kind == "dummy":
        model = DummyClassifier(strategy="most_frequent")
        model.fit(x_train, y_train)
        pred = model.predict(x_test)
    elif kind == "logreg":
        pred = fit_logreg(x_train, y_train, float(params["C"])).predict(x_test)
    else:
        pred = fit_knn(x_train, y_train, int(params["k"]), str(params["weights"])).predict(x_test)
    return score(y_test, pred)


class TinyLSTM(nn.Module):
    def __init__(self, n_features: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(n_features, HIDDEN, num_layers=1, batch_first=True)
        self.head = nn.Linear(HIDDEN, 3)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        encoded, _ = self.lstm(values)
        return self.head(encoded[:, -1, :])


def windows(
    features: np.ndarray, labels: np.ndarray, context: int = CONTEXT
) -> tuple[np.ndarray, np.ndarray]:
    xs = np.empty((len(features) - context + 1, context, features.shape[1]), dtype=np.float32)
    for end in range(context - 1, len(features)):
        xs[end - context + 1] = features[end - context + 1 : end + 1]
    return xs, labels[context - 1 :].astype(np.int64)


def train_lstm(
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    seed: int,
    epochs: int = EPOCHS,
    augmentation: str = "none",
) -> TinyLSTM:
    torch.manual_seed(seed)
    np.random.seed(seed)
    x_win, y_win = windows(x_train, y_train)
    y_ce = torch.tensor(y_win + 1, dtype=torch.long)
    counts = np.bincount(y_ce.numpy(), minlength=3).astype(np.float64)
    weights = torch.tensor(counts.sum() / np.maximum(counts, 1.0), dtype=torch.float32)
    weights = weights / weights.mean()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_win), y_ce),
        batch_size=BATCH,
        shuffle=True,
    )
    model = TinyLSTM(x_train.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb = _augment(xb, augmentation)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
    return model


def _augment(xb: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "jitter":
        return xb + torch.randn_like(xb) * 0.05
    if mode == "scale":
        scale = 0.85 + 0.30 * torch.rand(xb.size(0), 1, 1)
        return xb * scale
    if mode == "both":
        noisy = xb + torch.randn_like(xb) * 0.05
        scale = 0.85 + 0.30 * torch.rand(xb.size(0), 1, 1)
        return noisy * scale
    return xb


def predict_lstm(model: TinyLSTM, features: np.ndarray) -> np.ndarray:
    x_win, _ = windows(features, np.zeros(len(features), dtype=np.int64))
    model.eval()
    preds = []
    with torch.no_grad():
        for start in range(0, len(x_win), BATCH):
            logits = model(torch.from_numpy(x_win[start : start + BATCH]))
            preds.append(torch.softmax(logits, dim=-1).numpy())
    probs = np.vstack(preds)
    return probs.argmax(axis=1) - 1, probs


def lstm_scores(
    train: pd.DataFrame,
    test: pd.DataFrame,
    columns: list[str],
    *,
    seed: int,
    train_fraction: float = 1.0,
    fraction_mode: str = "prefix",
    augmentation: str = "none",
) -> dict[str, float]:
    subset = _fraction(train, train_fraction, fraction_mode)
    x_train, x_test, _ = scale(subset, test, columns)
    y_train = subset["label"].to_numpy(dtype=int)
    y_test = test["label"].to_numpy(dtype=int)
    model = train_lstm(x_train, y_train, seed=seed, augmentation=augmentation)
    pred, probs = predict_lstm(model, x_test)
    # Windows drop the first CONTEXT-1 test rows.
    y_aligned = y_test[CONTEXT - 1 :]
    metrics = score(y_aligned, pred)
    metrics["n_train"] = float(len(subset))
    return metrics, pred, probs, y_aligned


def _fraction(train: pd.DataFrame, fraction: float, mode: str) -> pd.DataFrame:
    n = max(CONTEXT + 50, int(len(train) * fraction))
    n = min(n, len(train))
    if mode == "suffix":
        return train.iloc[-n:].copy()
    return train.iloc[:n].copy()


def error_report(
    test: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
) -> dict:
    aligned = test.iloc[CONTEXT - 1 :].copy()
    matrix = confusion_matrix(y_true, y_pred, labels=list(LABELS))
    aligned["actual"] = y_true
    aligned["predicted"] = y_pred
    aligned["confidence"] = probs.max(axis=1)
    wrong = aligned.loc[aligned["actual"] != aligned["predicted"]].sort_values(
        "confidence", ascending=False
    )
    worst = wrong.head(12).reset_index()
    time_col = worst.columns[0]
    worst = worst.rename(columns={time_col: "time"})
    worst["time"] = worst["time"].astype(str)
    worst = worst[
        [
            "time",
            "actual",
            "predicted",
            "confidence",
            "log_return",
            "atr_pct",
            "volatility",
            "log_volume",
        ]
    ]
    recalls = {}
    for index, label in enumerate(LABELS):
        row = matrix[index]
        recalls[LABEL_NAMES[label]] = float(row[index] / row.sum()) if row.sum() else 0.0
    return {
        "matrix": matrix.tolist(),
        "recall": recalls,
        "worst": worst,
    }


def run() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    panel = build_panel()
    train, test, test_start = time_split(panel)
    inner, valid = inner_split(train)
    log(f"panel={len(panel):,} train={len(train):,} test={len(test):,} start={test_start}")
    balance = {
        "train": train["label"].value_counts(normalize=True).sort_index().round(4).to_dict(),
        "test": test["label"].value_counts(normalize=True).sort_index().round(4).to_dict(),
    }
    log(f"balance train={balance['train']} test={balance['test']}")

    log("hyperparameters on base features")
    base_logreg = select_logreg(inner, valid, BASE_FEATURES)
    base_knn = select_knn(inner, valid, BASE_FEATURES)
    log("hyperparameters on engineered features")
    eng_logreg = select_logreg(inner, valid, ENG_FEATURES)
    eng_knn = select_knn(inner, valid, ENG_FEATURES)

    candidates = [
        ("base", "logreg", BASE_FEATURES, base_logreg["best"]),
        ("base", "knn", BASE_FEATURES, base_knn["best"]),
        ("engineered", "logreg", ENG_FEATURES, eng_logreg["best"]),
        ("engineered", "knn", ENG_FEATURES, eng_knn["best"]),
    ]
    best_name, best_kind, best_cols, best_params = max(
        candidates, key=lambda item: item[3]["balanced_accuracy"]
    )
    log(f"selected {best_kind} / {best_name} by inner BA={best_params['balanced_accuracy']:.4f}")

    test_rows = []
    dummy_metrics = evaluate_tabular(train, test, BASE_FEATURES, "dummy", {})
    test_rows.append({"model": "dummy_most_frequent", "features": "base", **dummy_metrics})
    for name, kind, columns, params in candidates:
        metrics = evaluate_tabular(train, test, columns, kind, params)
        test_rows.append({"model": kind, "features": name, "params": params, **metrics})
        log(f"TEST {kind} {name} BA={metrics['balanced_accuracy']:.4f}")

    x_coef, _, _ = scale(train, test, ENG_FEATURES)
    coef_model = fit_logreg(
        x_coef, train["label"].to_numpy(dtype=int), float(eng_logreg["best"]["C"])
    )
    coefficients = pd.DataFrame(
        coef_model.coef_.T,
        index=ENG_FEATURES,
        columns=[LABEL_NAMES[int(label)] for label in coef_model.classes_],
    )
    coefficients.to_csv(OUT / "logreg_coefficients.csv")

    log("LSTM seeds")
    seed_rows = []
    last_pred = last_probs = last_true = None
    for seed in SEEDS:
        metrics, pred, probs, y_true = lstm_scores(train, test, best_cols, seed=seed)
        seed_rows.append({"seed": seed, **metrics})
        last_pred, last_probs, last_true = pred, probs, y_true
        log(f"  seed={seed} BA={metrics['balanced_accuracy']:.4f}")
    seed_ba = np.array([row["balanced_accuracy"] for row in seed_rows])
    lstm_summary = {
        "mean": float(seed_ba.mean()),
        "std": float(seed_ba.std(ddof=1)),
        "seeds": seed_rows,
    }
    log(f"LSTM BA {lstm_summary['mean']:.4f} ± {lstm_summary['std']:.4f}")

    errors = error_report(test, last_true, last_pred, last_probs)
    errors["worst"].to_csv(OUT / "worst_examples.csv", index=False)

    log("learning curve")
    curve_rows = []
    for mode in ("prefix", "suffix"):
        for fraction in FRACTIONS:
            metrics, _, _, _ = lstm_scores(
                train,
                test,
                best_cols,
                seed=0,
                train_fraction=fraction,
                fraction_mode=mode,
            )
            curve_rows.append({"mode": mode, "fraction": fraction, **metrics})
            log(f"  {mode} {fraction:.0%} BA={metrics['balanced_accuracy']:.4f}")

    log("augmentation")
    aug_rows = []
    for mode in ("none", "jitter", "scale", "both"):
        scores = []
        for seed in AUG_SEEDS:
            metrics, _, _, _ = lstm_scores(train, test, best_cols, seed=seed, augmentation=mode)
            scores.append(metrics["balanced_accuracy"])
            aug_rows.append({"augmentation": mode, "seed": seed, **metrics})
        log(f"  {mode} {np.mean(scores):.4f} ± {np.std(scores, ddof=1):.4f}")

    classical_ba = max(row["balanced_accuracy"] for row in test_rows)
    report = {
        "key_metric": "balanced_accuracy",
        "task": {
            "symbol": SYMBOL,
            "timeframe": TIMEFRAME,
            "horizon_hours": HORIZON,
            "take_profit_atr": TAKE_ATR,
            "stop_loss_atr": STOP_ATR,
            "test_start": str(test_start),
            "n_train": int(len(train)),
            "n_test": int(len(test)),
        },
        "class_balance": {
            split: {str(k): float(v) for k, v in shares.items()}
            for split, shares in balance.items()
        },
        "grids": {
            "base_logreg": base_logreg,
            "base_knn": base_knn,
            "eng_logreg": eng_logreg,
            "eng_knn": eng_knn,
        },
        "selected_classical": {"features": best_name, "model": best_kind, "params": best_params},
        "test_classical": test_rows,
        "lstm": lstm_summary,
        "dl_minus_best_classical": float(lstm_summary["mean"] - classical_ba),
        "confusion_matrix": errors["matrix"],
        "recall": errors["recall"],
        "learning_curve": curve_rows,
        "augmentation": aug_rows,
    }
    (OUT / "report.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    pd.DataFrame(test_rows).to_csv(OUT / "classical_test.csv", index=False)
    pd.DataFrame(seed_rows).to_csv(OUT / "lstm_seeds.csv", index=False)
    pd.DataFrame(curve_rows).to_csv(OUT / "learning_curve.csv", index=False)
    pd.DataFrame(aug_rows).to_csv(OUT / "augmentation.csv", index=False)
    np.save(OUT / "confusion.npy", np.array(errors["matrix"]))
    log(f"wrote {OUT}")
    return report


if __name__ == "__main__":
    run()
