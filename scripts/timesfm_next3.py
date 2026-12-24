"""Zero-shot TimesFM 3.0 on the next three hourly closes.

Independent of PatchTST and CatBoost. Same assets, split and metric as
``scripts/next3_dl.py``: R² of vol-normalised cumulative log returns against the
random walk (forecast = last close). TimesFM 3.0 is non-commercial; this run is
research only.

Usage:
    PYTHONPATH=scripts python scripts/timesfm_next3.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import next3_dl as base
import numpy as np
import pandas as pd
import torch

OUT = Path("reports/timesfm_next3")
MODEL_ID = "google/timesfm-3.0-pytorch"
CONTEXT = 512
HORIZON = base.STEPS
BATCH = 32
# Evaluate every hour on the test year, same rows as the DL bakeoff.
STRIDE = 1


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def closes_panel() -> pd.DataFrame:
    closes = pd.DataFrame(
        {a: pd.read_parquet(f"data/raw/{a}-USDT/1h.parquet")["close"] for a in base.ASSETS}
    ).dropna()
    closes.index = pd.to_datetime(closes.index, utc=True)
    return closes


def vol_of(closes: pd.DataFrame) -> np.ndarray:
    log_close = np.log(closes.to_numpy(np.float64))
    ret = np.vstack([np.full((1, len(base.ASSETS)), np.nan), np.diff(log_close, axis=0)])
    return pd.DataFrame(ret).ewm(span=base.VOL_SPAN, min_periods=base.VOL_SPAN).std().to_numpy()


def test_times(index: pd.DatetimeIndex) -> np.ndarray:
    test_start = int(index.searchsorted(index[-1] - pd.Timedelta(days=base.TEST_DAYS)))
    return np.arange(test_start, len(index) - HORIZON, STRIDE)


def r2_rw(pred: np.ndarray, actual: np.ndarray) -> np.ndarray:
    return 1 - ((pred - actual) ** 2).sum(axis=0) / (actual**2).sum(axis=0)


def score(pred: np.ndarray, actual: np.ndarray) -> dict[str, float]:
    r2 = r2_rw(pred, actual)
    out: dict[str, float] = {"r2_rw_mean": float(r2.mean())}
    for k in range(HORIZON):
        moved = actual[:, k] != 0
        out[f"r2_rw_t{k + 1}"] = float(r2[k])
        out[f"mae_t{k + 1}"] = float(np.mean(np.abs(pred[:, k] - actual[:, k])))
        out[f"dir_acc_t{k + 1}"] = float(
            np.mean(np.sign(pred[moved, k]) == np.sign(actual[moved, k]))
        )
        out[f"forecast_std_t{k + 1}"] = float(np.std(pred[:, k]))
        out[f"actual_std_t{k + 1}"] = float(np.std(actual[:, k]))
    gap = np.max(np.abs(pred), axis=1)
    out["median_abs_forecast_vol"] = float(np.median(gap))
    return out


def forecast_batch(forecaster, contexts: list[np.ndarray]) -> np.ndarray:
    """Return median prices, shape [batch, HORIZON]."""
    outs = list(forecaster.predict_batch(contexts, horizon=HORIZON))
    return np.stack([np.asarray(o.forecast, dtype=np.float64) for o in outs], axis=0)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    closes = closes_panel()
    prices = closes.to_numpy(np.float64)
    vol = vol_of(closes)
    index = closes.index
    times = test_times(index)
    times = times[times >= CONTEXT]
    log(
        f"device={device} context={CONTEXT} horizon={HORIZON} "
        f"test hours {len(times)} x {len(base.ASSETS)} assets"
    )

    from timesfm import TimesFM3Forecaster

    forecaster = TimesFM3Forecaster.from_pretrained(
        MODEL_ID, device=device, per_core_batch_size=BATCH
    )
    log(f"loaded {MODEL_ID}")

    pred_rows: list[np.ndarray] = []
    actual_rows: list[np.ndarray] = []
    meta: list[dict] = []
    started = time.perf_counter()
    jobs: list[tuple[int, int]] = [
        (asset, int(t)) for t in times for asset in range(len(base.ASSETS))
    ]
    for start in range(0, len(jobs), BATCH):
        chunk = jobs[start : start + BATCH]
        contexts = [
            prices[t - CONTEXT + 1 : t + 1, asset].astype(np.float32) for asset, t in chunk
        ]
        forecast = forecast_batch(forecaster, contexts)
        for i, (asset, t) in enumerate(chunk):
            last = prices[t, asset]
            scale = vol[t, asset]
            if not np.isfinite(scale) or scale <= 0 or last <= 0:
                continue
            future = prices[t + 1 : t + 1 + HORIZON, asset]
            if not np.isfinite(future).all() or (future <= 0).any():
                continue
            actual = (np.log(future) - np.log(last)) / scale
            point = forecast[i]
            if not np.isfinite(point).all() or (point <= 0).any():
                continue
            pred = (np.log(point) - np.log(last)) / scale
            pred_rows.append(pred)
            actual_rows.append(actual)
            meta.append(
                {
                    "asset": base.ASSETS[asset],
                    "time": str(index[t]),
                    "close": float(last),
                    "vol": float(scale),
                    "y1": float(actual[0]),
                    "y2": float(actual[1]),
                    "y3": float(actual[2]),
                    "p1": float(pred[0]),
                    "p2": float(pred[1]),
                    "p3": float(pred[2]),
                    "price_p1": float(point[0]),
                    "price_p2": float(point[1]),
                    "price_p3": float(point[2]),
                }
            )
        if (start // BATCH) % 40 == 0:
            done = min(start + BATCH, len(jobs))
            elapsed = time.perf_counter() - started
            rate = done / max(elapsed, 1e-6)
            log(f"{done}/{len(jobs)} forecasts, {rate:.1f}/s")

    pred = np.asarray(pred_rows, dtype=np.float64)
    actual = np.asarray(actual_rows, dtype=np.float64)
    metrics = score(pred, actual)
    frame = pd.DataFrame(meta)
    by_asset = []
    for asset, part in frame.groupby("asset"):
        scored = score(
            part[["p1", "p2", "p3"]].to_numpy(),
            part[["y1", "y2", "y3"]].to_numpy(),
        )
        scored["asset"] = asset
        scored["rows"] = int(len(part))
        by_asset.append(scored)

    summary = {
        "model": MODEL_ID,
        "license": "TimesFM Non-Commercial License v1.0",
        "context": CONTEXT,
        "horizon": HORIZON,
        "stride": STRIDE,
        "device": device,
        "rows": int(len(frame)),
        "seconds": float(time.perf_counter() - started),
        "test_from": str(frame["time"].min()) if len(frame) else None,
        "test_to": str(frame["time"].max()) if len(frame) else None,
        "metrics": metrics,
        "note": (
            "Targets are cumulative log returns to t+1,t+2,t+3 divided by causal "
            "EWMA vol (span 168). R² is against the random walk (zero forecast)."
        ),
    }
    frame.to_parquet(OUT / "test_frame.parquet", index=False)
    pd.DataFrame(by_asset).to_csv(OUT / "by_asset.csv", index=False)
    pd.DataFrame([{"split": "test", **metrics}]).to_csv(OUT / "metrics.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    log(json.dumps(metrics, indent=1))
    print(pd.DataFrame(by_asset)[["asset", "rows", "r2_rw_mean", "dir_acc_t1"]].round(5))


if __name__ == "__main__":
    main()
