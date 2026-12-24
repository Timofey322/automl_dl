"""Fine-tune TimesFM 2.5 with LoRA on hourly crypto closes.

Train windows end before the validation half-year. Validation picks the adapter.
The test year is scored only after that, with R² vs random walk and the signed
bp profit metric (same costs as ``timesfm_pnl.py``).

Zero-shot TimesFM 2.5 is scored with the same windows so the LoRA delta is clean.
TimesFM 3.0 stays out of this run: official LoRA is on the 2.5 Transformers
checkpoint (Apache-2.0).

Usage:
    PYTHONPATH=scripts python scripts/timesfm_lora.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import next3_dl as base
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

OUT = Path("reports/timesfm_lora")
ADAPTER = OUT / "adapter"
MODEL_ID = "google/timesfm-2.5-200m-transformers"
CONTEXT = 512  # multiple of 32
HORIZON = 3
EPOCHS = 6
BATCH = 16
LR = 1e-4
LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
NUM_SAMPLES = 8000
SEED = 0
# Test scoring every 3rd hour keeps runtime near one LoRA epoch and matches a
# non-overlapping 3h grid when horizon == 3.
TEST_STRIDE = 3
COSTS = (0.0, 0.0004)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


class RandomWindows(Dataset):
    def __init__(
        self,
        series: list[np.ndarray],
        context: int,
        horizon: int,
        n: int,
        seed: int,
    ) -> None:
        self.series = series
        self.context = context
        self.horizon = horizon
        self.samples: list[tuple[int, int]] = []
        rng = np.random.default_rng(seed)
        need = context + horizon
        ok = [i for i, s in enumerate(series) if len(s) >= need]
        for _ in range(n):
            i = int(rng.choice(ok))
            start = int(rng.integers(0, len(series[i]) - need + 1))
            self.samples.append((i, start))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        idx, start = self.samples[i]
        s = self.series[idx]
        ctx = torch.tensor(s[start : start + self.context], dtype=torch.float32)
        tgt = torch.tensor(
            s[start + self.context : start + self.context + self.horizon],
            dtype=torch.float32,
        )
        return ctx, tgt


class StrideWindows(Dataset):
    """Windows whose last context bar sits inside [lo, hi)."""

    def __init__(
        self,
        series: list[np.ndarray],
        context: int,
        horizon: int,
        lo: int,
        hi: int,
        stride: int,
    ) -> None:
        self.series = series
        self.context = context
        self.horizon = horizon
        self.samples: list[tuple[int, int]] = []
        for asset, s in enumerate(series):
            # t = index of last context bar; forecast uses s[t+1 : t+1+horizon]
            first = max(context - 1, lo)
            last = min(hi - 1, len(s) - 1 - horizon)
            for t in range(first, last + 1, stride):
                start = t - context + 1
                self.samples.append((asset, start))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        idx, start = self.samples[i]
        s = self.series[idx]
        ctx = torch.tensor(s[start : start + self.context], dtype=torch.float32)
        tgt = torch.tensor(
            s[start + self.context : start + self.context + self.horizon],
            dtype=torch.float32,
        )
        return ctx, tgt, idx, start + self.context - 1


def closes_and_cuts() -> tuple[pd.DataFrame, int, int]:
    closes = pd.DataFrame(
        {a: pd.read_parquet(f"data/raw/{a}-USDT/1h.parquet")["close"] for a in base.ASSETS}
    ).dropna()
    closes.index = pd.to_datetime(closes.index, utc=True)
    test_cut = closes.index[-1] - pd.Timedelta(days=base.TEST_DAYS)
    test_start = int(closes.index.searchsorted(test_cut))
    val_cut = closes.index[test_start] - pd.Timedelta(days=base.VAL_DAYS)
    val_start = int(closes.index.searchsorted(val_cut))
    return closes, val_start, test_start


def vol_of(closes: pd.DataFrame) -> np.ndarray:
    log_close = np.log(closes.to_numpy(np.float64))
    ret = np.vstack([np.full((1, len(base.ASSETS)), np.nan), np.diff(log_close, axis=0)])
    return pd.DataFrame(ret).ewm(span=base.VOL_SPAN, min_periods=base.VOL_SPAN).std().to_numpy()


def r2_rw(pred: np.ndarray, actual: np.ndarray) -> float:
    return float(1 - ((pred - actual) ** 2).sum() / (actual**2).sum())


def load_base(device: str):
    from transformers import TimesFm2_5ModelForPrediction

    model = TimesFm2_5ModelForPrediction.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map=device,
    )
    return model


def apply_lora(model):
    from peft import LoraConfig, get_peft_model

    cfg = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules="all-linear",
        lora_dropout=LORA_DROPOUT,
        bias="none",
    )
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    return model


@torch.no_grad()
def avg_loss(model, loader: DataLoader, device: str, context: int) -> float:
    model.eval()
    total, n = 0.0, 0
    for batch in loader:
        context_x, target = batch[0].to(device), batch[1].to(device)
        out = model(
            past_values=context_x,
            future_values=target,
            forecast_context_len=context,
        )
        total += float(out.loss.item())
        n += 1
    return total / max(n, 1)


def train_lora(
    train_series: list[np.ndarray],
    val_loader: DataLoader,
    device: str,
) -> Path:
    model = apply_lora(load_base(device))
    train_ds = RandomWindows(train_series, CONTEXT, HORIZON, NUM_SAMPLES, SEED)
    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True, drop_last=True)
    optim = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=EPOCHS * len(train_loader))
    best = float("inf")
    history = []
    ADAPTER.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running, n = 0.0, 0
        started = time.perf_counter()
        for context_x, target in train_loader:
            context_x = context_x.to(device)
            target = target.to(device)
            out = model(
                past_values=context_x,
                future_values=target,
                forecast_context_len=CONTEXT,
            )
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            optim.zero_grad()
            sched.step()
            running += float(out.loss.item())
            n += 1
        train_loss = running / max(n, 1)
        val_loss = avg_loss(model, val_loader, device, CONTEXT)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "seconds": time.perf_counter() - started,
            }
        )
        log(
            f"epoch {epoch}/{EPOCHS} train {train_loss:.4f} val {val_loss:.4f} "
            f"in {history[-1]['seconds']:.0f}s"
        )
        if val_loss < best:
            best = val_loss
            model.save_pretrained(ADAPTER)
            log(f"saved adapter val_loss={best:.4f}")
    pd.DataFrame(history).to_csv(OUT / "history.csv", index=False)
    return ADAPTER


@torch.no_grad()
def predict_prices(model, past: torch.Tensor, context: int) -> np.ndarray:
    out = model(past_values=past, forecast_context_len=context)
    pred = out.mean_predictions[:, :HORIZON].float().cpu().numpy()
    return pred


def score_model(
    name: str,
    model,
    closes: pd.DataFrame,
    vol: np.ndarray,
    test_start: int,
    device: str,
) -> tuple[pd.DataFrame, dict]:
    prices = closes.to_numpy(np.float64)
    index = closes.index
    rows = []
    jobs: list[tuple[int, int]] = []
    for t in range(test_start, len(index) - HORIZON, TEST_STRIDE):
        if t < CONTEXT - 1:
            continue
        for asset in range(len(base.ASSETS)):
            jobs.append((asset, t))
    started = time.perf_counter()
    for start in range(0, len(jobs), BATCH):
        chunk = jobs[start : start + BATCH]
        past = torch.stack(
            [
                torch.tensor(
                    prices[t - CONTEXT + 1 : t + 1, asset], dtype=torch.float32
                )
                for asset, t in chunk
            ]
        ).to(device)
        forecast = predict_prices(model, past, CONTEXT)
        for i, (asset, t) in enumerate(chunk):
            last = prices[t, asset]
            scale = vol[t, asset]
            future = prices[t + 1 : t + 1 + HORIZON, asset]
            point = forecast[i]
            if not (np.isfinite(scale) and scale > 0 and last > 0):
                continue
            if not (np.isfinite(future).all() and (future > 0).all()):
                continue
            if not (np.isfinite(point).all() and (point > 0).all()):
                continue
            actual = (np.log(future) - np.log(last)) / scale
            pred = (np.log(point) - np.log(last)) / scale
            actual_ret = future / last - 1.0
            pred_ret = point / last - 1.0
            rows.append(
                {
                    "model": name,
                    "asset": base.ASSETS[asset],
                    "time": str(index[t]),
                    "close": float(last),
                    "y1": float(actual[0]),
                    "y2": float(actual[1]),
                    "y3": float(actual[2]),
                    "p1": float(pred[0]),
                    "p2": float(pred[1]),
                    "p3": float(pred[2]),
                    "ret1": float(actual_ret[0]),
                    "ret3": float(actual_ret[2]),
                    "pred_ret1": float(pred_ret[0]),
                    "pred_ret3": float(pred_ret[2]),
                }
            )
        if (start // BATCH) % 50 == 0:
            log(f"{name} {min(start + BATCH, len(jobs))}/{len(jobs)}")
    frame = pd.DataFrame(rows)
    pred = frame[["p1", "p2", "p3"]].to_numpy()
    actual = frame[["y1", "y2", "y3"]].to_numpy()
    metrics = {
        "model": name,
        "rows": int(len(frame)),
        "seconds": float(time.perf_counter() - started),
        "r2_rw_mean": r2_rw(pred, actual),
        "r2_rw_t1": r2_rw(pred[:, 0], actual[:, 0]),
        "r2_rw_t3": r2_rw(pred[:, 2], actual[:, 2]),
        "dir_acc_t1": float(np.mean(np.sign(pred[:, 0]) == np.sign(actual[:, 0]))),
        "dir_acc_t3": float(np.mean(np.sign(pred[:, 2]) == np.sign(actual[:, 2]))),
    }
    for cost in COSTS:
        sign = np.sign(frame["pred_ret3"].to_numpy())
        take = sign != 0
        # TEST_STRIDE == HORIZON, so rows are already a non-overlapping 3h grid.
        pnl = sign[take] * frame["ret3"].to_numpy()[take] - cost
        metrics[f"phase_mean_bp_cost{int(cost * 1e4)}"] = float(pnl.mean() * 1e4)
        metrics[f"phase_se_bp_cost{int(cost * 1e4)}"] = float(
            pnl.std(ddof=1) / np.sqrt(len(pnl)) * 1e4
        )
        metrics[f"phase_hit_cost{int(cost * 1e4)}"] = float(np.mean(pnl > 0))
        metrics[f"phase_trades_cost{int(cost * 1e4)}"] = int(len(pnl))
        edge = take & (np.abs(frame["pred_ret3"].to_numpy()) >= cost)
        if edge.any():
            epnl = sign[edge] * frame["ret3"].to_numpy()[edge] - cost
            metrics[f"edge_mean_bp_cost{int(cost * 1e4)}"] = float(epnl.mean() * 1e4)
            metrics[f"edge_trades_cost{int(cost * 1e4)}"] = int(len(epnl))
        else:
            metrics[f"edge_mean_bp_cost{int(cost * 1e4)}"] = float("nan")
            metrics[f"edge_trades_cost{int(cost * 1e4)}"] = 0
    return frame, metrics


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    closes, val_start, test_start = closes_and_cuts()
    prices = closes.to_numpy(np.float64)
    vol = vol_of(closes)
    train_series = [prices[:val_start, a].astype(np.float32) for a in range(len(base.ASSETS))]
    full_series = [prices[:test_start, a].astype(np.float32) for a in range(len(base.ASSETS))]
    val_ds = StrideWindows(full_series, CONTEXT, HORIZON, val_start, test_start, stride=6)
    val_loader = DataLoader(val_ds, batch_size=BATCH)
    log(
        f"device={device} train_end={closes.index[val_start - 1]} "
        f"val_end={closes.index[test_start - 1]} val_windows={len(val_ds)}"
    )

    if not (ADAPTER / "adapter_config.json").exists():
        train_lora(train_series, val_loader, device)
    else:
        log(f"reuse adapter {ADAPTER}")

    from peft import PeftModel

    base_model = load_base(device)
    base_model.eval()
    zs_frame, zs_metrics = score_model("zeroshot", base_model, closes, vol, test_start, device)
    del base_model
    torch.cuda.empty_cache()

    ft_base = load_base(device)
    ft_model = PeftModel.from_pretrained(ft_base, str(ADAPTER))
    ft_model.eval()
    ft_frame, ft_metrics = score_model("lora", ft_model, closes, vol, test_start, device)

    metrics = pd.DataFrame([zs_metrics, ft_metrics])
    metrics.to_csv(OUT / "metrics.csv", index=False)
    pd.concat([zs_frame, ft_frame], ignore_index=True).to_parquet(
        OUT / "test_frame.parquet", index=False
    )
    summary = {
        "model_id": MODEL_ID,
        "context": CONTEXT,
        "horizon": HORIZON,
        "epochs": EPOCHS,
        "lora_r": LORA_R,
        "lora_alpha": LORA_ALPHA,
        "num_samples": NUM_SAMPLES,
        "test_stride": TEST_STRIDE,
        "val_start": str(closes.index[val_start]),
        "test_start": str(closes.index[test_start]),
        "zeroshot": zs_metrics,
        "lora": ft_metrics,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(metrics.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
