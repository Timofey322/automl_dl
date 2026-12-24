"""100-trial search. Validation chooses the winner. The test is scored once."""

from __future__ import annotations

import json
from time import perf_counter

import numpy as np
import optuna
from market import HERE, prepare
from models import Entry, choose, continuation, neural, wait_net
from score import portfolio, summary

RUNS = HERE / "runs"
VAL = ("2023-01-01", "2025-07-28")
TEST = ("2025-07-28", "2026-12-18")
DEFAULT = {
    "width": 32,
    "dropout": 0.1,
    "lr": 0.001,
    "weight_decay": 0.0,
    "batch": 48,
    "attention": True,
}


def span(days, start, end):
    return np.flatnonzero((days >= start) & (days < end))


def policy_fixed(x, net, fit_end, end, params, seeds):
    drop = params["dropout"]
    common = dict(lr=params["lr"], weight_decay=params["weight_decay"], batch=params["batch"])
    def build(n):
        return Entry(n, params["attention"], params["width"], drop)

    split = int(0.8 * fit_end)
    early, _ = neural(x[:fit_end], net[:fit_end], split, fit_end, build, seeds=seeds, **common)
    held = early.mean(0)
    labels = continuation(held, net[split:fit_end])
    votes, epochs = neural(x, net, fit_end, end, build, seeds=seeds, **common)
    q = votes.mean(0)
    past = np.concatenate(
        [x[split:fit_end].reshape(fit_end - split, x.shape[1], -1), held / 100.0],
        axis=-1,
    )
    future = np.concatenate(
        [x[fit_end:end].reshape(end - fit_end, x.shape[1], -1), q / 100.0],
        axis=-1,
    )
    packed_x = np.concatenate([past, future], axis=0)
    packed_y = np.concatenate([labels, np.zeros((end - fit_end, net.shape[1], 1), np.float32)])
    wait_votes, wait_epochs = neural(
        packed_x,
        packed_y,
        len(past),
        len(packed_x),
        lambda n: wait_net(n, drop),  # noqa: E731
        seeds=seeds,
        **common,
    )
    return q, wait_votes.mean(0)[..., 0], {"entry": epochs, "wait": wait_epochs}


def session_score(days, net, cost, q, wait):
    at, side = choose(q, wait)
    book = portfolio(days, net, cost, at, side)
    return float(book.net_bp.mean()), book


def main():
    started = perf_counter()
    RUNS.mkdir(exist_ok=True)
    days, x, net, cost = prepare(until="2026-12-18")
    val = span(days, *VAL)
    test = span(days, *TEST)
    fit_val = int(val[0])
    fit_test = int(test[0])
    print(
        f"days {len(days)} val {len(val)} test {len(test)} "
        f"val {days[val[0]].date()}..{days[val[-1]].date()} "
        f"test {days[test[0]].date()}..{days[test[-1]].date()}",
        flush=True,
    )

    def objective(trial):
        params = {
            "width": trial.suggest_categorical("width", [16, 32, 64]),
            "dropout": trial.suggest_float("dropout", 0.0, 0.3),
            "lr": trial.suggest_float("lr", 3e-4, 3e-3, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 0.0, 1e-3),
            "batch": trial.suggest_categorical("batch", [32, 48, 64]),
            "attention": trial.suggest_categorical("attention", [True, False]),
        }
        q, wait, _ = policy_fixed(x, net, fit_val, int(val[-1]) + 1, params, seeds=(0,))
        assert len(q) == len(val)
        score, book = session_score(days[val], net[val], cost[val], q, wait)
        trial.set_user_attr("trades", int((book.action >= 0).sum()))
        print(
            f"trial {trial.number:03d} val {score:+.3f} "
            f"trades {trial.user_attrs['trades']} {params}",
            flush=True,
        )
        return score

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
    study.optimize(objective, n_trials=100, show_progress_bar=False)
    best = dict(study.best_params)
    print("best", study.best_value, best, flush=True)

    report = {
        "best_val": study.best_value,
        "best_params": best,
        "trials": [
            {
                "n": t.number,
                "val": t.value,
                "trades": t.user_attrs.get("trades"),
                "params": t.params,
            }
            for t in study.trials
        ],
    }
    for name, params in (("winner", best), ("pilot", DEFAULT)):
        q, wait, epochs = policy_fixed(x, net, fit_test, len(days), params, seeds=range(5))
        score, book = session_score(days[test], net[test], cost[test], q, wait)
        stats = summary(book)
        stats["epochs"] = epochs
        stats["params"] = params
        report[name] = stats
        book.to_csv(RUNS / f"search_{name}_test.csv", index=False)
        print(
            name,
            "test",
            json.dumps({k: stats[k] for k in ("mean", "se", "trades", "low", "high")}),
            flush=True,
        )

    report["seconds"] = round(perf_counter() - started, 1)
    (RUNS / "search.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("saved", RUNS / "search.json", "seconds", report["seconds"], flush=True)


if __name__ == "__main__":
    main()
