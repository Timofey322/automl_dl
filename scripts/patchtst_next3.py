"""PatchTST for the next three hourly closes: deeper tuning, retraining, test and forecast.

Builds on ``next3_dl.py`` (same data, target and metric). What changes:

- validation: three consecutive 120-day folds before the test year, expanding train
  window; a configuration is scored by the mean R² vs random walk over the folds, so the
  search cannot fit one particular half-year;
- search space of the real PatchTST: overlapping patches, channel-independent mode,
  pooling head, longer windows, learning-rate decay;
- final model: refit on all history before the test year with the epoch count found on
  the folds, five seeds averaged; the early-stopping variant on the old split is kept for
  comparison;
- ``forecast``: loads the saved weights and prints the next three prices for each asset.

Usage (PYTHONPATH=scripts):
    python scripts/patchtst_next3.py tune
    python scripts/patchtst_next3.py final
    python scripts/patchtst_next3.py plots
    python scripts/patchtst_next3.py forecast
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from next3_dl import (
    ASSETS,
    DEVICE,
    STEPS,
    WARMUP,
    Data,
    batch_x,
    channels,
    load,
    log,
    metrics,
    predict,
    r2_rw,
)
from torch import nn

OUT = Path("reports/patchtst_tuned")
PREVIOUS = Path("reports/next3_dl")
TRIALS = int(os.environ.get("PATCHTST_TRIALS", "50"))
FOLDS = 3
FOLD_DAYS = 120
MAX_EPOCHS = 20
STEPS_PER_EPOCH = 300
PATIENCE = 3
FINAL_SEEDS = (0, 1, 2, 3, 4)


class PatchTST(nn.Module):
    """Patch transformer; ``mode="ci"`` runs every input channel through shared weights."""

    def __init__(self, p: dict[str, Any], c: int) -> None:
        super().__init__()
        d = p["hidden"]
        self.patch = p["patch"]
        self.stride = p["stride"]
        self.ci = p["mode"] == "ci"
        self.pool = p["pool"]
        self.tokens = (p["window"] - self.patch) // self.stride + 1
        self.embed = nn.Linear(self.patch if self.ci else self.patch * c, d)
        self.pos = nn.Parameter(torch.randn(1, self.tokens, d) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d, p["heads"], p["ff"] * d, p["dropout"], activation="gelu",
            batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, p["layers"], enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        per_series = d * (self.tokens if self.pool == "flatten" else 1)
        self.head = nn.Sequential(
            nn.Dropout(p["dropout"]), nn.Linear(per_series * (c if self.ci else 1), STEPS)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, c = x.shape
        x = x.unfold(1, self.patch, self.stride)  # [B, tokens, C, patch]
        if self.ci:
            x = x.permute(0, 2, 1, 3).reshape(b * c, self.tokens, self.patch)
        else:
            x = x.reshape(b, self.tokens, c * self.patch)
        y = self.norm(self.encoder(self.embed(x) + self.pos))
        if self.pool == "mean":
            y = y.mean(dim=1)
        elif self.pool == "last":
            y = y[:, -1]
        else:
            y = y.reshape(y.shape[0], -1)
        return self.head(y.reshape(b, -1))


def rows_between(data: Data, start: int, stop: int) -> np.ndarray:
    times = np.arange(start, stop)
    rows = np.concatenate([a * data.t_count + times for a in range(len(ASSETS))])
    return rows[np.isfinite(data.target[rows]).all(axis=1) & np.isfinite(data.vol[rows])]


def test_start(data: Data) -> int:
    return int(data.rows["test"].min() % data.t_count)


def folds(data: Data) -> list[tuple[np.ndarray, np.ndarray]]:
    start = test_start(data)
    out = []
    for f in range(FOLDS):
        val_end = int(data.index.searchsorted(
            data.index[start] - pd.Timedelta(days=FOLD_DAYS * (FOLDS - 1 - f))))
        val_start = int(data.index.searchsorted(
            data.index[val_end] - pd.Timedelta(days=FOLD_DAYS)))
        out.append((rows_between(data, WARMUP, val_start - STEPS),
                    rows_between(data, val_start, val_end - STEPS)))
    return out


def fit(p: dict[str, Any], data: Data, train: np.ndarray, val: np.ndarray | None, seed: int,
        epochs: int = MAX_EPOCHS) -> tuple[nn.Module, float, int]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    y = torch.from_numpy(data.target[train].astype(np.float32)).to(DEVICE)
    train_t = torch.from_numpy(train).to(DEVICE)
    net = PatchTST(p, channels(p["inputs"])).to(DEVICE)
    optim = torch.optim.AdamW(net.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
    sched = torch.optim.lr_scheduler.ExponentialLR(optim, gamma=p["lr_decay"])
    best, best_state, best_epoch, bad = -np.inf, None, epochs, 0
    for epoch in range(1, epochs + 1):
        net.train()
        for _ in range(STEPS_PER_EPOCH):
            idx = torch.from_numpy(rng.integers(0, len(train), p["batch"])).to(DEVICE)
            with torch.autocast(DEVICE.type, dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
                pred = net(batch_x(data, train_t[idx], p["window"], p["inputs"])).float()
            loss = nn.functional.mse_loss(pred, y[idx])
            optim.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optim.step()
        sched.step()
        if val is None:
            continue
        score = r2_rw(predict(net, data, val, p), data.target[val]).mean()
        if score > best + 1e-6:
            best, best_state, best_epoch, bad = score, copy.deepcopy(net.state_dict()), epoch, 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    return net, float(best), best_epoch


def suggest(trial: Any) -> dict[str, Any]:
    patch = trial.suggest_categorical("patch", [4, 8, 12, 24])
    p = {
        "window": trial.suggest_categorical("window", [96, 168, 336]),
        "inputs": trial.suggest_categorical("inputs", ["own", "vol", "cross"]),
        "mode": trial.suggest_categorical("mode", ["mixed", "ci"]),
        "patch": patch,
        "stride": patch // trial.suggest_categorical("overlap", [1, 2]),
        "hidden": trial.suggest_categorical("hidden", [64, 128, 256]),
        "layers": trial.suggest_int("layers", 1, 3),
        "heads": trial.suggest_categorical("heads", [2, 4, 8]),
        "ff": trial.suggest_categorical("ff", [2, 4]),
        "pool": trial.suggest_categorical("pool", ["mean", "last", "flatten"]),
        "dropout": trial.suggest_float("dropout", 0.0, 0.3),
        "lr": trial.suggest_float("lr", 1e-4, 3e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-1, log=True),
        "batch": trial.suggest_categorical("batch", [512, 1024]),
        "lr_decay": trial.suggest_float("lr_decay", 0.6, 1.0),
    }
    p["target"] = "vol"
    return p


def params_from(row: dict[str, Any]) -> dict[str, Any]:
    p = {k: row[k] for k in ("window", "inputs", "mode", "patch", "hidden", "layers", "heads",
                             "ff", "pool", "dropout", "lr", "weight_decay", "batch", "lr_decay")}
    for k in ("window", "patch", "hidden", "layers", "heads", "ff", "batch"):
        p[k] = int(p[k])
    for k in ("dropout", "lr", "weight_decay", "lr_decay"):
        p[k] = float(p[k])
    p["stride"] = p["patch"] // int(row["overlap"])
    p["target"] = "vol"
    return p


def tune(data: Data) -> None:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    split = folds(data)
    for f, (tr, va) in enumerate(split):
        log(f"fold {f}: train {len(tr)} rows, val {len(va)} rows from "
            f"{data.index[va.min() % data.t_count]:%Y-%m-%d}")
    study = optuna.create_study(
        study_name="patchtst_next3", storage=f"sqlite:///{OUT / 'study.db'}", load_if_exists=True,
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=1, n_startup_trials=10),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10),
    )
    if not study.trials:
        previous = json.loads((PREVIOUS / "tuned_configs.json").read_text(encoding="utf-8"))
        old = previous["patchtst"]
        study.enqueue_trial({
            "patch": old["patch"], "window": old["window"], "inputs": old["inputs"],
            "mode": "mixed", "overlap": 1, "hidden": old["hidden"], "layers": old["layers"],
            "heads": old["heads"], "ff": 2, "pool": "mean", "dropout": old["dropout"],
            "lr": old["lr"], "weight_decay": old["weight_decay"], "batch": old["batch"],
            "lr_decay": 1.0,
        })

    def objective(trial: Any) -> float:
        p = suggest(trial)
        began = time.perf_counter()
        scores, epochs = [], []
        for f, (tr, va) in enumerate(split):
            _, score, epoch = fit(p, data, tr, va, seed=0)
            scores.append(score)
            epochs.append(epoch)
            trial.report(float(np.mean(scores)), f)
            if trial.should_prune():
                log(f"t{trial.number:02d} pruned after fold {f}: {np.round(scores, 5)}")
                raise optuna.TrialPruned()
        trial.set_user_attr("fold_scores", scores)
        trial.set_user_attr("epochs", epochs)
        trial.set_user_attr("seconds", time.perf_counter() - began)
        log(f"t{trial.number:02d} cv={np.mean(scores):+.5f} folds={np.round(scores, 5)} "
            f"epochs={epochs} {time.perf_counter() - began:.0f}s {trial.params}")
        return float(np.mean(scores))

    done = len([t for t in study.trials if t.state.is_finished()])
    study.optimize(objective, n_trials=max(0, TRIALS - done))
    rows = []
    for t in study.trials:
        if not t.state.is_finished():
            continue
        fold = t.user_attrs.get("fold_scores", [np.nan] * FOLDS)
        rows.append({"trial": t.number, "state": t.state.name, "cv_r2_rw": t.value,
                     **{f"fold{i}": s for i, s in enumerate(fold)},
                     "epochs": json.dumps(t.user_attrs.get("epochs")),
                     "seconds": t.user_attrs.get("seconds"), **t.params})
    pd.DataFrame(rows).to_csv(OUT / "tuning_trials.csv", index=False)
    importance = optuna.importance.get_param_importances(study)
    pd.Series(importance, name="importance").to_csv(OUT / "param_importance.csv")


def block_ci(pred: np.ndarray, rows: np.ndarray, data: Data, draws: int = 2000) -> dict:
    actual = data.target[rows]
    t = rows % data.t_count
    starts = np.unique(t)[::168]
    block = np.searchsorted(starts, t, side="right") - 1
    err = np.bincount(block, ((pred - actual) ** 2).sum(axis=1), len(starts))
    base = np.bincount(block, (actual**2).sum(axis=1), len(starts))
    picks = np.random.default_rng(0).integers(0, len(starts), (draws, len(starts)))
    samples = 1 - err[picks].sum(axis=1) / base[picks].sum(axis=1)
    return {"r2_rw_pooled": 1 - err.sum() / base.sum(), "se": samples.std(),
            "ci_low": np.percentile(samples, 2.5), "ci_high": np.percentile(samples, 97.5)}


def final(data: Data) -> None:
    trials = pd.read_csv(OUT / "tuning_trials.csv")
    done = trials[trials["state"] == "COMPLETE"].sort_values("cv_r2_rw", ascending=False)
    best = done.iloc[0].to_dict()
    p = params_from(best)
    epochs = max(1, int(round(float(np.median(json.loads(best["epochs"]))))))
    log(f"best trial {int(best['trial'])}: cv {best['cv_r2_rw']:+.5f}, refit epochs {epochs}, {p}")
    test = data.rows["test"]
    history = rows_between(data, WARMUP, test_start(data) - STEPS)
    models = OUT / "models"
    models.mkdir(exist_ok=True)
    preds: dict[str, list[np.ndarray]] = {"refit": [], "early_stop": []}
    for seed in FINAL_SEEDS:
        net, _, _ = fit(p, data, history, None, seed, epochs=epochs)
        preds["refit"].append(predict(net, data, test, p))
        torch.save(net.state_dict(), models / f"seed{seed}.pt")
        net, _, epoch = fit(p, data, data.rows["train"], data.rows["val"], seed)
        preds["early_stop"].append(predict(net, data, test, p))
        log(f"seed {seed}: refit {r2_rw(preds['refit'][-1], data.target[test]).mean():+.5f}, "
            f"early stop (epoch {epoch}) "
            f"{r2_rw(preds['early_stop'][-1], data.target[test]).mean():+.5f}")
    out = []
    candidates = {
        "patchtst_previous": np.load(PREVIOUS / "test_pred_patchtst.npy"),
        "patchtst_tuned_early_stop": np.mean(preds["early_stop"], axis=0),
        "patchtst_tuned_refit": np.mean(preds["refit"], axis=0),
    }
    seed_preds = {"patchtst_previous": [], "patchtst_tuned_early_stop": preds["early_stop"],
                  "patchtst_tuned_refit": preds["refit"]}
    for name, pred in candidates.items():
        np.save(OUT / f"test_pred_{name}.npy", pred)
        seed_scores = [r2_rw(s, data.target[test]).mean() for s in seed_preds[name]]
        out.append({"model": name, **metrics(pred, test, data), **block_ci(pred, test, data),
                    "seed_std": float(np.std(seed_scores)) if seed_scores else np.nan})
    pd.DataFrame(out).to_csv(OUT / "test_metrics.csv", index=False)
    pred = candidates["patchtst_tuned_refit"]
    per_asset = []
    for a, asset in enumerate(ASSETS):
        keep = test // data.t_count == a
        per_asset.append({"asset": asset, **metrics(pred[keep], test[keep], data)})
    pd.DataFrame(per_asset).to_csv(OUT / "test_by_asset.csv", index=False)
    (OUT / "config.json").write_text(json.dumps({
        "params": p, "refit_epochs": epochs, "best_trial": int(best["trial"]),
        "cv_r2_rw": best["cv_r2_rw"], "seeds": list(FINAL_SEEDS),
        "train_until": str(data.index[test_start(data) - STEPS]),
        "test_from": str(data.index[test_start(data)]),
    }, indent=1), encoding="utf-8")


def load_closes() -> pd.DataFrame:
    closes = pd.DataFrame(
        {a: pd.read_parquet(f"data/raw/{a}-USDT/1h.parquet")["close"] for a in ASSETS}
    ).dropna()
    closes.index = pd.to_datetime(closes.index, utc=True)
    return closes


def plots(data: Data) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    trials = pd.read_csv(OUT / "tuning_trials.csv")
    importance = pd.read_csv(OUT / "param_importance.csv", index_col=0)["importance"]
    test_m = pd.read_csv(OUT / "test_metrics.csv").set_index("model")
    test = data.rows["test"]
    actual = data.target[test]
    names = {"patchtst_previous": "PatchTST, прошлый прогон",
             "patchtst_tuned_early_stop": "PatchTST, дотюнен, ранняя остановка",
             "patchtst_tuned_refit": "PatchTST, дотюнен, переобучен на всей истории"}
    preds = {k: np.load(OUT / f"test_pred_{k}.npy") for k in names}
    colors = {"patchtst_previous": "#999999", "patchtst_tuned_early_stop": "#6baed6",
              "patchtst_tuned_refit": "#08519c"}

    # 1. tuning
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    done = trials[trials["state"] == "COMPLETE"]
    pruned = trials[trials["state"] == "PRUNED"]
    axes[0].scatter(done["trial"], done["cv_r2_rw"] * 100, s=18, label="полный прогон (3 окна)")
    axes[0].scatter(pruned["trial"], np.zeros(len(pruned)) + (done["cv_r2_rw"].min() * 100),
                    marker="x", color="#bbb", label="остановлен после 1–2 окон")
    best_so_far = trials.sort_values("trial")["cv_r2_rw"].fillna(-np.inf).cummax() * 100
    axes[0].plot(trials.sort_values("trial")["trial"], best_so_far, color="k", label="лучший")
    axes[0].axhline(0, color="gray", lw=0.7)
    axes[0].set(title="Подбор PatchTST: средний R² по трём окнам валидации",
                xlabel="попытка", ylabel="R² vs RW, %")
    axes[0].legend(fontsize=8)
    importance.sort_values().plot.barh(ax=axes[1], color="#08519c")
    axes[1].set(title="Важность гиперпараметров (fANOVA)", xlabel="доля объяснённой дисперсии")
    fig.tight_layout()
    fig.savefig(OUT / "tuning.png", dpi=120)
    plt.close(fig)

    # 2. test R² by step with CI
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), gridspec_kw={"width_ratios": [1.4, 1]})
    width = 0.27
    for i, key in enumerate(names):
        vals = [test_m.loc[key, f"r2_rw_t{k}"] * 100 for k in (1, 2, 3)]
        axes[0].bar(np.arange(3) + (i - 1) * width, vals, width, color=colors[key],
                    label=names[key])
    axes[0].axhline(0, color="k", lw=0.8)
    axes[0].set_xticks(range(3), ["t+1", "t+2", "t+3"])
    axes[0].set(title="R² на тестовом году по шагам (0 = «цена не изменится»)",
                ylabel="R² vs RW, %")
    axes[0].legend(fontsize=8)
    for i, key in enumerate(names):
        row = test_m.loc[key]
        axes[1].errorbar(row["r2_rw_pooled"] * 100, i,
                         xerr=[[(row["r2_rw_pooled"] - row["ci_low"]) * 100],
                               [(row["ci_high"] - row["r2_rw_pooled"]) * 100]],
                         fmt="o", color=colors[key], capsize=4)
    axes[1].axvline(0, color="k", lw=0.8)
    axes[1].set_yticks(range(len(names)), [names[k].replace(", ", "\n", 1) for k in names],
                       fontsize=8)
    axes[1].set(title="95% интервал (блочный бутстреп по неделям)", xlabel="R² vs RW, %")
    fig.tight_layout()
    fig.savefig(OUT / "test_r2.png", dpi=120)
    plt.close(fig)

    # 3. cumulative advantage over random walk through the test year
    order = np.argsort(test % data.t_count, kind="stable")
    t_sorted = test[order] % data.t_count
    fig, ax = plt.subplots(figsize=(14, 4.5))
    for key in names:
        gain = ((actual**2) - (preds[key] - actual) ** 2).sum(axis=1)[order]
        series = pd.Series(gain).groupby(t_sorted).sum().cumsum()
        ax.plot(data.index[series.index], series.to_numpy(), color=colors[key], label=names[key])
    ax.axhline(0, color="k", lw=0.8)
    ax.set(title="Накопленный выигрыш у «цена не изменится» на тесте (сумма разниц квадратов "
           "ошибок, вверх = модель лучше)", ylabel="Σ (ошибка RW² − ошибка модели²)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "cumulative_gain.png", dpi=120)
    plt.close(fig)

    # 4. calibration: does a bigger predicted move mean a bigger realised move?
    pred = preds["patchtst_tuned_refit"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for k, ax in enumerate(axes):
        bins = pd.qcut(pred[:, k], 10, labels=False, duplicates="drop")
        g = pd.DataFrame({"bin": bins, "pred": pred[:, k], "actual": actual[:, k]}).groupby("bin")
        mean, se = g["actual"].mean(), g["actual"].std() / np.sqrt(g.size())
        ax.errorbar(g["pred"].mean(), mean, yerr=1.96 * se, fmt="o-", capsize=3)
        lim = max(abs(g["pred"].mean()).max(), 0.05)
        ax.plot([-lim, lim], [-lim, lim], "k--", lw=0.8, label="идеально")
        ax.axhline(0, color="gray", lw=0.6)
        ax.set(title=f"t+{k + 1}: прогноз по децилям и факт", xlabel="средний прогноз (ед. vol)",
               ylabel="средний факт (ед. vol)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "calibration.png", dpi=120)
    plt.close(fig)

    # 5. price forecasts on the last test days
    closes = load_closes()
    fig, axes = plt.subplots(2, 2, figsize=(15, 8))
    last_hours, every = 120, 6
    for a, (asset, ax) in enumerate(zip(ASSETS, axes.ravel(), strict=True)):
        keep = np.where(test // data.t_count == a)[0]
        keep = keep[np.argsort(test[keep] % data.t_count)][-last_hours:]
        t_idx = test[keep] % data.t_count
        price = closes[asset].to_numpy()
        ax.plot(data.index[t_idx[0]: t_idx[-1] + STEPS + 1],
                price[t_idx[0]: t_idx[-1] + STEPS + 1], color="k", lw=1, label="цена")
        for j in range(0, len(keep), every):
            t = t_idx[j]
            vol = data.vol[test[keep[j]]]
            path = price[t] * np.exp(np.concatenate([[0.0], pred[keep[j]] * vol]))
            ax.plot(data.index[t: t + STEPS + 1], path, color="#e6550d", lw=1.6,
                    label="прогноз на 3 часа" if j == 0 else None)
        ax.set_title(f"{asset}/USDT, последние {last_hours} часов теста")
        ax.tick_params(axis="x", labelrotation=30, labelsize=8)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "forecasts.png", dpi=120)
    plt.close(fig)

    # 6. per asset and direction
    by_asset = pd.read_csv(OUT / "test_by_asset.csv").set_index("asset")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    (by_asset[["r2_rw_t1", "r2_rw_t2", "r2_rw_t3"]] * 100).plot.bar(ax=axes[0], rot=0)
    axes[0].axhline(0, color="k", lw=0.8)
    axes[0].set(title="R² по активам, дотюненный PatchTST", ylabel="R² vs RW, %")
    (by_asset[["dir_acc_t1", "dir_acc_t2", "dir_acc_t3"]] * 100).plot.bar(ax=axes[1], rot=0)
    axes[1].axhline(50, color="k", lw=0.8)
    axes[1].set_ylim(45, 55)
    axes[1].set(title="Доля угаданных направлений", ylabel="%")
    fig.tight_layout()
    fig.savefig(OUT / "by_asset.png", dpi=120)
    plt.close(fig)
    log("plots saved")


def forecast(data: Data) -> pd.DataFrame:
    """Next three prices for every asset from the latest hour, averaged over saved seeds."""
    cfg = json.loads((OUT / "config.json").read_text(encoding="utf-8"))
    p = cfg["params"]
    closes = load_closes()
    t = data.t_count - 1
    rows = np.array([a * data.t_count + t for a in range(len(ASSETS))])
    preds = []
    for seed in cfg["seeds"]:
        net = PatchTST(p, channels(p["inputs"])).to(DEVICE)
        net.load_state_dict(torch.load(OUT / "models" / f"seed{seed}.pt", map_location=DEVICE))
        preds.append(predict(net, data, rows, p))
    pred = np.mean(preds, axis=0)
    out = []
    for a, asset in enumerate(ASSETS):
        last = closes[asset].iloc[t]
        vol = data.vol[rows[a]]
        row = {"asset": asset, "time": str(data.index[t]), "close": last}
        for k in range(STEPS):
            row[f"close_t{k + 1}"] = last * np.exp(pred[a, k] * vol)
            row[f"change_t{k + 1}_%"] = (np.exp(pred[a, k] * vol) - 1) * 100
        out.append(row)
    table = pd.DataFrame(out)
    table.to_csv(OUT / "forecast_latest.csv", index=False)
    print(table.round(4).to_string(index=False))
    return table


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["tune", "final", "plots", "forecast", "all"])
    stage = parser.parse_args().stage
    OUT.mkdir(parents=True, exist_ok=True)
    data = load()
    for name, func in (("tune", tune), ("final", final), ("plots", plots),
                       ("forecast", forecast)):
        if stage in (name, "all"):
            func(data)


if __name__ == "__main__":
    main()
