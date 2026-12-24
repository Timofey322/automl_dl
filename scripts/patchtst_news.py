"""Retrain the frozen PatchTST with four Forex Factory news channels.

Hyperparameters stay at ``reports/patchtst/config.json``. The only change is the
input: the four price channels plus time-until, time-since, surprise and a release
flag for high-impact USD prints. Three seeds. The test year is scored after training.

Usage (PYTHONPATH=scripts):
    python scripts/fetch_forexfactory.py
    python scripts/patchtst_news.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import forexfactory
import next3_dl as base
import numpy as np
import pandas as pd
import patchtst_tune as pt
import torch

OUT = Path("reports/patchtst_news")
PRICE_METRICS = Path("reports/patchtst/metrics.csv")


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def require_coverage(index: pd.DatetimeIndex) -> None:
    path = Path("data/raw/forexfactory/events.parquet")
    if not path.exists():
        raise SystemExit("missing data/raw/forexfactory/events.parquet; run fetch_forexfactory.py")
    events = pd.read_parquet(path)
    start = index[-1] - pd.Timedelta(days=base.TEST_DAYS)
    usd = events[
        (events["currency"] == "USD")
        & (events["impact"] == "high")
        & (events["time"] >= start)
        & (events["time"] <= index[-1] + pd.Timedelta(hours=1))
    ]
    log(f"test-year USD high-impact releases {len(usd)}")
    if len(usd) < 40:
        raise SystemExit(f"test year has only {len(usd)} USD high-impact releases")


def main() -> None:
    torch.set_float32_matmul_precision("high")
    OUT.mkdir(parents=True, exist_ok=True)
    saved = json.loads(Path("reports/patchtst/config.json").read_text(encoding="utf-8"))
    params = dict(saved["config"])
    params["inputs"] = "news"
    data = base.load()
    require_coverage(data.index)
    if float(data.news.detach().abs().sum()) == 0.0:
        raise SystemExit("news channels are all zero")
    log(
        f"device={base.DEVICE} channels={base.channels('news')} "
        f"train={len(data.rows['train'])} val={len(data.rows['val'])} test={len(data.rows['test'])}"
    )
    histories: list[dict[str, float]] = []
    collected: dict[str, list[np.ndarray]] = {"train": [], "val": [], "test": []}
    split_rows = {
        "train": base.select_train(data, params),
        "val": base.eval_rows(data, "val", params),
        "test": base.eval_rows(data, "test", params),
    }
    table: list[dict] = []
    for seed in pt.SEEDS:
        started = time.perf_counter()
        net, _score, epoch, history = pt.fit(data, params, seed)
        histories.extend(history)
        for split, rows in split_rows.items():
            pred = base.predict(net, data, rows, params)
            collected[split].append(pred)
            table.append(pt.metric_row(split, str(seed), pred, rows, data))
        log(
            f"seed {seed} best epoch {epoch} in {time.perf_counter() - started:.0f}s "
            f"test {table[-1]['r2_rw_mean']:+.5f}"
        )
        del net
        torch.cuda.empty_cache()
    for split, rows in split_rows.items():
        mean = np.mean(collected[split], axis=0)
        table.append(pt.metric_row(split, "mean", mean, rows, data))
    metrics = pd.DataFrame(table)
    metrics.to_csv(OUT / "metrics.csv", index=False)
    pd.DataFrame(histories).to_csv(OUT / "history.csv", index=False)
    (OUT / "config.json").write_text(
        json.dumps(
            {
                "selected_on": "val",
                "test_used_for_selection": False,
                "news_channels": list(forexfactory.CHANNELS),
                "config": params,
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    price = pd.read_csv(PRICE_METRICS)
    compare = price.merge(metrics, on=["split", "seed"], suffixes=("_price", "_news"))
    compare["r2_delta"] = compare["r2_rw_mean_news"] - compare["r2_rw_mean_price"]
    keep = ["split", "seed", "r2_rw_mean_price", "r2_rw_mean_news", "r2_delta", "dir_acc_t1_news"]
    compare[keep].to_csv(OUT / "compare.csv", index=False)
    log(compare[keep].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
