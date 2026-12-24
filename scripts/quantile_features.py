"""Native quantile and volatility forecasts, then a retuned classifier.

A plain CatBoost predicts, from prices known at time t, the next three hours:

- absolute close-to-close return (a volatility);
- the 10%, 50% and 90% quantiles of the signed return.

Those forecasts, and the gap between the 10% and 90% levels, become features.
The ATR up/down/flat classifier is tuned again, once as CatBoost and once as a
small MLP on the same columns. Feature importance is the rise in validation
logloss when a column is shuffled. CatBoost also reports its own importance.

The test year is scored once, after the validation half-year has chosen the
hyperparameters and the trade threshold.

Usage (PYTHONPATH=scripts):
    python scripts/quantile_features.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import atr_catboost as ac
import next3_dl as base
import numpy as np
import pandas as pd
import torch
from catboost import CatBoostRegressor
from sklearn.metrics import log_loss
from torch import nn

OUT = Path("reports/quantile_features")
QUANTILES = (0.1, 0.5, 0.9)
NATIVE_FEATURES = ac.PRICE_FEATURES
EXTRA = ["q10", "q50", "q90", "q_width", "vol_hat"]
ALL_FEATURES = ac.PRICE_FEATURES + ac.PATCH_FEATURES + EXTRA
TUNE_TRIALS = 16
MLP_TRIALS = 12
PERM_REPEATS = 5
TREE_CAP = 600


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def pinball(y: np.ndarray, pred: np.ndarray, alpha: float) -> float:
    error = y - pred
    return float(np.mean(np.maximum(alpha * error, (alpha - 1) * error)))


def native_params(trial: object) -> dict[str, float]:
    return {
        "depth": int(trial.suggest_int("depth", 4, 8)),
        "lr": float(trial.suggest_float("lr", 0.02, 0.2, log=True)),
        "l2": float(trial.suggest_float("l2", 0.3, 30.0, log=True)),
    }


def fit_regressor(
    params: dict[str, float],
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_valid: np.ndarray,
    y_valid: np.ndarray,
    loss: str,
) -> CatBoostRegressor:
    model = CatBoostRegressor(
        loss_function=loss,
        iterations=TREE_CAP,
        learning_rate=params["lr"],
        depth=int(params["depth"]),
        l2_leaf_reg=params["l2"],
        early_stopping_rounds=40,
        random_seed=0,
        verbose=False,
        allow_writing_files=False,
        thread_count=-1,
    )
    model.fit(x_train, y_train, eval_set=(x_valid, y_valid))
    return model


def tune_native(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_valid: np.ndarray,
    y_valid: np.ndarray,
) -> dict[str, float]:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial: object) -> float:
        params = native_params(trial)
        model = fit_regressor(params, x_train, y_train, x_valid, y_valid, "RMSE")
        pred = model.predict(x_valid)
        score = float(np.mean((pred - y_valid) ** 2))
        log(f"vol t{trial.number:02d} mse {score:.6f} trees {model.tree_count_}")
        return score

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=0))
    study.optimize(objective, n_trials=10)
    best = study.best_params
    return {"depth": int(best["depth"]), "lr": float(best["lr"]), "l2": float(best["l2"])}


def add_native_forecasts(frame: pd.DataFrame, masks: dict[str, np.ndarray]) -> pd.DataFrame:
    ready = np.isfinite(frame[NATIVE_FEATURES]).all(axis=1) & frame["future"].notna()
    train = masks["train"] & ready.to_numpy()
    valid = masks["val"] & ready.to_numpy()
    x_train = frame.loc[train, NATIVE_FEATURES].to_numpy(np.float32)
    x_valid = frame.loc[valid, NATIVE_FEATURES].to_numpy(np.float32)
    future_train = frame.loc[train, "future"].to_numpy(np.float64)
    future_valid = frame.loc[valid, "future"].to_numpy(np.float64)
    params = tune_native(x_train, np.abs(future_train), x_valid, np.abs(future_valid))
    log(f"native params depth {params['depth']} lr {params['lr']:.4f} l2 {params['l2']:.3f}")

    out = frame.copy()
    known = ready.to_numpy()
    x_all = frame.loc[known, NATIVE_FEATURES].to_numpy(np.float32)
    vol_model = fit_regressor(
        params, x_train, np.abs(future_train), x_valid, np.abs(future_valid), "RMSE"
    )
    out.loc[known, "vol_hat"] = vol_model.predict(x_all)
    for alpha in QUANTILES:
        name = f"q{int(alpha * 100)}"
        model = fit_regressor(
            params, x_train, future_train, x_valid, future_valid, f"Quantile:alpha={alpha}"
        )
        out.loc[known, name] = model.predict(x_all)
        log(f"{name} trees {model.tree_count_}")
    out["q_width"] = out["q90"] - out["q10"]
    (OUT / "native_params.json").write_text(json.dumps(params, indent=1), encoding="utf-8")
    score_native(out, masks)
    return out


def score_native(frame: pd.DataFrame, masks: dict[str, np.ndarray]) -> None:
    test = frame.loc[masks["test"]].dropna(subset=["future", "vol_hat", "q10", "q50", "q90"])
    train = frame.loc[masks["train"]].dropna(subset=["future"])
    y = test["future"].to_numpy()
    width = np.abs(y)
    train_abs = float(np.abs(train["future"]).mean())
    rows = []
    for name, pred in (
        ("train_mean", np.full(len(y), train_abs)),
        ("current_atr", test["atr_pct"].to_numpy()),
        ("vol_hat", test["vol_hat"].to_numpy()),
    ):
        sse = np.sum((pred - width) ** 2)
        base = np.sum((width - width.mean()) ** 2)
        rows.append({"target": "abs_return", "model": name, "r2": 1 - sse / base})
    for alpha, column in ((0.1, "q10"), (0.5, "q50"), (0.9, "q90")):
        model_loss = pinball(y, test[column].to_numpy(), alpha)
        constant = float(np.quantile(train["future"], alpha))
        base_loss = pinball(y, np.full(len(y), constant), alpha)
        rows.append(
            {
                "target": column,
                "model": "catboost",
                "pinball": model_loss,
                "pinball_constant": base_loss,
                "skill": 1 - model_loss / base_loss,
            }
        )
    pd.DataFrame(rows).to_csv(OUT / "native_scores.csv", index=False)
    log("native scores " + pd.DataFrame(rows).round(4).to_string(index=False))


def classifier_params(trial: object) -> dict[str, float]:
    return {
        "depth": int(trial.suggest_int("depth", 4, 8)),
        "lr": float(trial.suggest_float("lr", 0.02, 0.25, log=True)),
        "l2": float(trial.suggest_float("l2", 0.3, 30.0, log=True)),
        "random_strength": float(trial.suggest_float("random_strength", 0.0, 3.0)),
        "min_data": int(trial.suggest_int("min_data", 10, 200, log=True)),
    }


def tune_catboost(
    train: tuple[np.ndarray, np.ndarray],
    valid: tuple[np.ndarray, np.ndarray],
) -> dict[str, float]:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    rows: list[dict[str, float]] = []

    def objective(trial: object) -> float:
        params = classifier_params(trial)
        model = ac.fit_model(params, train, valid, early=True, iterations=ac.TREE_CAP)
        loss = float(log_loss(valid[1], model.predict_proba(valid[0])))
        rows.append({"val_logloss": loss, "trees": model.tree_count_, **params})
        log(f"catboost t{trial.number:02d} logloss {loss:.4f} trees {model.tree_count_}")
        return loss

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=1))
    study.optimize(objective, n_trials=TUNE_TRIALS)
    pd.DataFrame(rows).to_csv(OUT / "trials_catboost.csv", index=False)
    best = study.best_params
    return {
        "depth": int(best["depth"]),
        "lr": float(best["lr"]),
        "l2": float(best["l2"]),
        "random_strength": float(best["random_strength"]),
        "min_data": int(best["min_data"]),
    }


class MLP(nn.Module):
    def __init__(self, n_in: int, hidden: int, layers: int, dropout: float) -> None:
        super().__init__()
        blocks: list[nn.Module] = [nn.Linear(n_in, hidden), nn.GELU()]
        for _ in range(layers - 1):
            blocks += [nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.GELU()]
        blocks += [nn.Dropout(dropout), nn.Linear(hidden, 3)]
        self.net = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def fit_mlp(
    params: dict[str, float],
    train: tuple[np.ndarray, np.ndarray],
    valid: tuple[np.ndarray, np.ndarray],
) -> tuple[MLP, np.ndarray, np.ndarray]:
    x_mean = train[0].mean(axis=0)
    x_std = train[0].std(axis=0)
    x_std[x_std < 1e-8] = 1.0
    device = base.DEVICE
    counts = np.bincount(train[1], minlength=3).astype(np.float64)
    weights = len(train[1]) / (3 * counts)
    sample_w = torch.tensor(weights[train[1]], dtype=torch.float32, device=device)
    x_train = torch.tensor((train[0] - x_mean) / x_std, dtype=torch.float32, device=device)
    y_train = torch.tensor(train[1], dtype=torch.long, device=device)
    x_valid = torch.tensor((valid[0] - x_mean) / x_std, dtype=torch.float32, device=device)
    net = MLP(train[0].shape[1], int(params["hidden"]), int(params["layers"]), params["dropout"])
    net.to(device)
    optim = torch.optim.AdamW(
        net.parameters(), lr=params["lr"], weight_decay=params["weight_decay"]
    )
    best_loss, best_state, bad = np.inf, None, 0
    rng = np.random.default_rng(0)
    for _ in range(30):
        net.train()
        order = rng.permutation(len(train[1]))
        for start in range(0, len(order), 1024):
            batch = order[start : start + 1024]
            idx = torch.tensor(batch, device=device)
            loss = nn.functional.cross_entropy(net(x_train[idx]), y_train[idx], reduction="none")
            loss = (loss * sample_w[idx]).mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
        net.eval()
        with torch.no_grad():
            proba = torch.softmax(net(x_valid), dim=1).cpu().numpy()
        val_loss = float(log_loss(valid[1], proba))
        if val_loss < best_loss - 1e-4:
            best_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= 4:
                break
    assert best_state is not None
    net.load_state_dict(best_state)
    return net, x_mean, x_std


def mlp_proba(net: MLP, x_mean: np.ndarray, x_std: np.ndarray, x: np.ndarray) -> np.ndarray:
    net.eval()
    xt = torch.tensor((x - x_mean) / x_std, dtype=torch.float32, device=base.DEVICE)
    with torch.no_grad():
        return torch.softmax(net(xt), dim=1).cpu().numpy()


def tune_mlp(
    train: tuple[np.ndarray, np.ndarray],
    valid: tuple[np.ndarray, np.ndarray],
) -> dict[str, float]:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    rows: list[dict[str, float]] = []

    def objective(trial: object) -> float:
        params = {
            "hidden": int(trial.suggest_categorical("hidden", [32, 64, 128])),
            "layers": int(trial.suggest_int("layers", 1, 3)),
            "dropout": float(trial.suggest_float("dropout", 0.0, 0.4)),
            "lr": float(trial.suggest_float("lr", 1e-4, 3e-3, log=True)),
            "weight_decay": float(trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)),
        }
        net, x_mean, x_std = fit_mlp(params, train, valid)
        loss = float(log_loss(valid[1], mlp_proba(net, x_mean, x_std, valid[0])))
        rows.append({"val_logloss": loss, **params})
        log(f"mlp t{trial.number:02d} logloss {loss:.4f}")
        del net
        return loss

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=1))
    study.optimize(objective, n_trials=MLP_TRIALS)
    pd.DataFrame(rows).to_csv(OUT / "trials_mlp.csv", index=False)
    best = study.best_params
    return {
        "hidden": int(best["hidden"]),
        "layers": int(best["layers"]),
        "dropout": float(best["dropout"]),
        "lr": float(best["lr"]),
        "weight_decay": float(best["weight_decay"]),
    }


def permutation(
    predict: object,
    x: np.ndarray,
    y: np.ndarray,
    names: list[str],
) -> pd.DataFrame:
    base_loss = float(log_loss(y, predict(x)))
    rng = np.random.default_rng(0)
    rows = []
    for j, name in enumerate(names):
        lifted = []
        for _ in range(PERM_REPEATS):
            shuffled = x.copy()
            rng.shuffle(shuffled[:, j])
            lifted.append(float(log_loss(y, predict(shuffled))) - base_loss)
        rows.append(
            {
                "feature": name,
                "logloss_increase": float(np.mean(lifted)),
                "logloss_increase_std": float(np.std(lifted)),
            }
        )
        log(f"perm {name} {rows[-1]['logloss_increase']:+.5f}")
    table = pd.DataFrame(rows).sort_values("logloss_increase", ascending=False)
    table["share"] = table["logloss_increase"].clip(lower=0)
    table["share"] = table["share"] / table["share"].sum()
    return table


def run() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = base.load()
    frame = ac.market_frame(data)
    frame = ac.attach_forecasts(frame, ac.regression_forecasts(data))
    masks = ac.split_of(data)
    frame = add_native_forecasts(frame, masks)
    usable = frame["label"].notna() & np.isfinite(frame[ALL_FEATURES]).all(axis=1)
    parts = {
        split: ac.xy(frame.loc[masks[split] & usable.to_numpy()], ALL_FEATURES)
        for split in ("train", "val", "test")
    }
    cat_params = tune_catboost(parts["train"], parts["val"])
    cat = ac.fit_model(cat_params, parts["train"], parts["val"], early=True, iterations=ac.TREE_CAP)
    mlp_params = tune_mlp(parts["train"], parts["val"])
    mlp, x_mean, x_std = fit_mlp(mlp_params, parts["train"], parts["val"])
    log(f"catboost trees {cat.tree_count_} mlp hidden {mlp_params['hidden']}")

    val_x, val_y = parts["val"]
    cat_imp = permutation(cat.predict_proba, val_x, val_y, ALL_FEATURES)
    cat_imp.to_csv(OUT / "importance_catboost.csv", index=False)
    native = pd.DataFrame(
        {"feature": ALL_FEATURES, "prediction_values_change": cat.get_feature_importance()}
    ).sort_values("prediction_values_change", ascending=False)
    native.to_csv(OUT / "importance_catboost_builtin.csv", index=False)
    mlp_imp = permutation(lambda x: mlp_proba(mlp, x_mean, x_std, x), val_x, val_y, ALL_FEATURES)
    mlp_imp.to_csv(OUT / "importance_mlp.csv", index=False)

    val_frame = frame.loc[masks["val"] & usable.to_numpy()].reset_index(drop=True)
    test_frame = frame.loc[masks["test"] & usable.to_numpy()].reset_index(drop=True)
    rows = []
    for name, proba_val, proba_test in (
        ("catboost", cat.predict_proba(parts["val"][0]), cat.predict_proba(parts["test"][0])),
        (
            "mlp",
            mlp_proba(mlp, x_mean, x_std, parts["val"][0]),
            mlp_proba(mlp, x_mean, x_std, parts["test"][0]),
        ),
    ):
        tau = ac.choose_tau(
            proba_val, val_frame["future"].to_numpy(), val_frame["t"].to_numpy() % ac.HORIZON
        )
        side = ac.sides(proba_test, tau)
        packed = ac.pack(name, side, test_frame)
        rows.extend(packed)
        log(f"{name} tau {tau:.2f}")
    pd.DataFrame(rows).to_csv(OUT / "test_pnl.csv", index=False)
    summary = {
        "native": json.loads((OUT / "native_params.json").read_text(encoding="utf-8")),
        "catboost": {**cat_params, "trees": int(cat.tree_count_)},
        "mlp": mlp_params,
        "features": ALL_FEATURES,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    plot(cat_imp, mlp_imp)
    log("done")


def plot(cat_imp: pd.DataFrame, mlp_imp: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, table, title in (
        (axes[0], cat_imp, "CatBoost, перестановка"),
        (axes[1], mlp_imp, "MLP, перестановка"),
    ):
        ordered = table.sort_values("logloss_increase")
        ax.barh(ordered["feature"], ordered["logloss_increase"])
        ax.axvline(0, color="k", lw=0.8)
        ax.set_title(title)
        ax.set_xlabel("рост logloss на валидации")
    fig.tight_layout()
    fig.savefig(OUT / "importance.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    run()
