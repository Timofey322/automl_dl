"""Regression of the next session excursions up and down.

Each asset has two positive targets, in basis points from the session open.
Direction is the larger excursion. Strength is that larger excursion.
Yesterday's excursions enter as eight extra tokens, scaled on the train split.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import DATA_DIR, RUN_DIR  # noqa: E402
from range_model import ITransformerRange  # noqa: E402

from data import is_open  # noqa: E402

FILE_ASSETS = ("usa500", "usatech", "usa30", "ussc2000")

WINDOW = 672
NY = "America/New_York"
ASSETS = ("SPX", "NDX", "DJI", "RUT")
N_MINUTE_TOKENS = 12
N_TOKENS = 20


def main() -> None:
    print("loading bid and ask", flush=True)
    panel = load_panel()
    index = panel["index"]
    channels = minute_channels(panel)
    sessions = session_table(panel)
    x, y, today, stamps = build_samples(channels, sessions, index)
    print(f"sessions {len(stamps)} from {stamps[0]} to {stamps[-1]}", flush=True)
    val_start, test_start = split_stamps(stamps)
    train = stamps < val_start
    val = (stamps >= val_start) & (stamps < test_start)
    test = stamps >= test_start
    x = scale_known(x, train)
    model, best_epoch = fit(x[train], y[train], today[train], x[val], y[val], today[val])
    report = {
        "target": (
            "next session up and down excursions bp from the first mid close; "
            "direction is the larger excursion, strength is its size"
        ),
        "window_minutes": WINDOW,
        "best_epoch": best_epoch,
        "train_sessions": int(train.sum()),
        "val": scores(model, x[val], y[val], today[val], y[train]),
        "test": scores(model, x[test], y[test], today[test], y[train]),
    }
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    (RUN_DIR / "main_move.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def load_panel() -> dict:
    start = pd.Timestamp("2020-01-01", tz="UTC")
    highs, lows, closes, spreads, volumes = [], [], [], [], []
    for asset in FILE_ASSETS:
        bid = _read(asset, "bid", start)
        ask = _read(asset, "ask", start)
        both = bid.join(ask, how="inner", lsuffix="_bid", rsuffix="_ask")
        mid_close = (both["close_bid"] + both["close_ask"]) / 2.0
        highs.append(((both["high_bid"] + both["high_ask"]) / 2.0).rename(asset))
        lows.append(((both["low_bid"] + both["low_ask"]) / 2.0).rename(asset))
        closes.append(mid_close.rename(asset))
        spreads.append(((both["close_ask"] - both["close_bid"]) / mid_close).rename(asset))
        volumes.append((both["volume_bid"] + both["volume_ask"]).rename(asset))
    close = pd.concat(closes, axis=1, join="inner").sort_index()
    high = pd.concat(highs, axis=1).reindex(close.index)
    low = pd.concat(lows, axis=1).reindex(close.index)
    spread = pd.concat(spreads, axis=1).reindex(close.index)
    volume = pd.concat(volumes, axis=1).reindex(close.index)
    opened = is_open(close.index)
    return {
        "index": close.index[opened],
        "high": high.loc[opened].to_numpy(np.float64),
        "low": low.loc[opened].to_numpy(np.float64),
        "close": close.loc[opened].to_numpy(np.float64),
        "spread": spread.loc[opened].to_numpy(np.float64),
        "volume": volume.loc[opened].to_numpy(np.float64),
    }


def _read(asset: str, side: str, start: pd.Timestamp) -> pd.DataFrame:
    path = DATA_DIR / f"{asset}_m1_{side}.csv"
    frame = pd.read_csv(path, usecols=["timestamp", "high", "low", "close", "volume"])
    stamp = pd.to_datetime(frame["timestamp"], unit="ms", utc=True)
    keep = stamp >= start
    out = frame.loc[keep, ["high", "low", "close", "volume"]].copy()
    out.index = stamp[keep]
    return out[~out.index.duplicated(keep="last")].sort_index()


def minute_channels(panel: dict) -> np.ndarray:
    close = panel["close"]
    index = panel["index"]
    dt = index.to_series().diff().dt.total_seconds().div(60.0).to_numpy().copy()
    dt[0] = np.nan
    log_ret = np.log(close / np.roll(close, 1, axis=0))
    log_ret[0] = np.nan
    scaled = log_ret / np.sqrt(dt)[:, None]
    vol = pd.DataFrame(scaled).ewm(span=1335, min_periods=1335).std().shift(1).to_numpy()
    ret = np.clip(scaled / vol, -10.0, 10.0)
    base = pd.DataFrame(panel["volume"]).ewm(span=1335, min_periods=1335).mean().shift(1)
    rel = panel["volume"] / base.to_numpy()
    return np.concatenate([ret, panel["spread"], rel], axis=1).astype(np.float32)


def session_table(panel: dict) -> pd.DataFrame:
    local = panel["index"].tz_convert(NY)
    day = local.normalize()
    evening = np.asarray(local.hour) >= 18
    session = day + pd.to_timedelta(evening.astype(int), unit="D")
    frame = pd.DataFrame(
        {
            "session": session,
            "row": np.arange(len(panel["index"])),
        }
    )
    rows = []
    for session_id, part in frame.groupby("session", sort=True):
        start = int(part["row"].iloc[0])
        end = int(part["row"].iloc[-1])
        if end - start + 1 < WINDOW:
            continue
        item = {"session": session_id, "start": start, "end": end}
        for j, name in enumerate(ASSETS):
            open_px = float(panel["close"][start, j])
            high = float(np.nanmax(panel["high"][start : end + 1, j]))
            low = float(np.nanmin(panel["low"][start : end + 1, j]))
            up = 10000.0 * (high - open_px) / open_px
            down = 10000.0 * (open_px - low) / open_px
            item[f"up_{name}"] = up
            item[f"down_{name}"] = down
            item[f"range_{name}"] = up if up >= down else -down
        rows.append(item)
    return pd.DataFrame(rows)


def build_samples(channels, sessions, index):
    xs = []
    ys = []
    todays = []
    stamps = []
    ups = sessions[[f"up_{name}" for name in ASSETS]].to_numpy(np.float32)
    downs = sessions[[f"down_{name}" for name in ASSETS]].to_numpy(np.float32)
    legs = np.stack([ups, downs], axis=-1)
    for i in range(len(sessions) - 1):
        end = int(sessions["end"].iloc[i])
        start = end - WINDOW + 1
        window = channels[start : end + 1]
        label = legs[i + 1]
        known = legs[i]
        if (
            not np.isfinite(window).all()
            or not np.isfinite(label).all()
            or not np.isfinite(known).all()
        ):
            continue
        extra = np.concatenate([known[:, 0], known[:, 1]]).astype(np.float32)
        tokens = np.concatenate(
            [window.T, np.repeat(extra[:, None], WINDOW, axis=1)],
            axis=0,
        )
        xs.append(tokens)
        ys.append(label)
        todays.append(known)
        stamps.append(index[end])
    return (
        np.stack(xs).astype(np.float32),
        np.stack(ys).astype(np.float32),
        np.stack(todays).astype(np.float32),
        pd.DatetimeIndex(stamps),
    )


def split_stamps(stamps: pd.DatetimeIndex) -> tuple[pd.Timestamp, pd.Timestamp]:
    span = stamps[-1] - stamps[0]
    val_start = stamps[0] + span * 0.60
    test_start = stamps[0] + span * 0.80
    return val_start, test_start


def fit(x_train, y_train, today_train, x_val, y_val, today_val):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    model = ITransformerRange(
        WINDOW, n_tokens=N_TOKENS, d_model=512, n_heads=2, n_layers=1, dropout=0.09
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=1e-3)
    loss_fn = nn.MSELoss()
    best = 1e18
    best_epoch = 0
    best_state = None
    wait = 0
    start_mae = float(np.mean(np.abs(today_val - y_val)))
    print(f"yesterday val excursion mae {start_mae:.2f} bp", flush=True)
    for epoch in range(40):
        model.train()
        order = np.arange(len(x_train))
        np.random.default_rng(epoch).shuffle(order)
        for start in range(0, len(order), 64):
            rows = order[start : start + 64]
            xb = torch.from_numpy(x_train[rows]).to(device)
            yb = torch.from_numpy(y_train[rows]).to(device)
            base = torch.from_numpy(today_train[rows]).to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(reconstruct(model(xb), base), yb)
            loss.backward()
            opt.step()
        pred = reconstruct(
            torch.from_numpy(predict(model, x_val, device)),
            torch.from_numpy(today_val),
        ).numpy()
        mae = float(np.mean(np.abs(pred - y_val)))
        print(f"epoch {epoch} val excursion mae {mae:.2f} bp", flush=True)
        if mae < best:
            best = mae
            best_epoch = epoch
            wait = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= 5:
                break
    model.load_state_dict(best_state)
    return model, best_epoch


@torch.no_grad()
def predict(model, x, device) -> np.ndarray:
    model.eval()
    parts = []
    for start in range(0, len(x), 64):
        xb = torch.from_numpy(x[start : start + 64]).to(device)
        parts.append(model(xb).cpu().numpy())
    return np.concatenate(parts)


def scale_known(x, train) -> np.ndarray:
    """Scale the eight yesterday-excursion tokens with train mean and std."""
    scaled = np.array(x, dtype=np.float32, copy=True)
    extra = scaled[:, N_MINUTE_TOKENS:, 0]
    mean = extra[train].mean(axis=0)
    std = extra[train].std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    scaled[:, N_MINUTE_TOKENS:, :] = ((extra - mean) / std)[:, :, None]
    return scaled


def reconstruct(delta: torch.Tensor, yesterday: torch.Tensor) -> torch.Tensor:
    return torch.clamp(yesterday + delta, min=1.0)


def signed_move(legs: np.ndarray) -> np.ndarray:
    up = legs[..., 0]
    down = legs[..., 1]
    return np.where(up >= down, up, -down)


def scores(model, x, y, today, y_train) -> dict:
    device = next(model.parameters()).device
    pred = reconstruct(
        torch.from_numpy(predict(model, x, device)),
        torch.from_numpy(np.asarray(today, dtype=np.float32)),
    ).numpy()
    signed_pred = signed_move(pred)
    signed_y = signed_move(y)
    signed_today = signed_move(today)
    signed_mean = signed_move(y_train).mean(axis=0, keepdims=True)
    mean_legs = y_train.mean(axis=0, keepdims=True)
    out = {
        "n": int(len(y)),
        "share_main_up": float(np.mean(signed_y > 0)),
        "median_strength_bp": float(np.median(np.abs(signed_y))),
        "pred_median_strength_bp": float(np.median(np.abs(signed_pred))),
        "excursion_mae_bp": float(np.mean(np.abs(pred - y))),
        "yesterday_excursion_mae_bp": float(np.mean(np.abs(today - y))),
        "train_mean_excursion_mae_bp": float(np.mean(np.abs(mean_legs - y))),
        "model": metric(signed_pred, signed_y, signed_mean),
        "yesterday": metric(signed_today, signed_y, signed_mean),
        "train_mean": metric(np.repeat(signed_mean, len(y), axis=0), signed_y, signed_mean),
    }
    by_asset = {}
    for j, name in enumerate(ASSETS):
        by_asset[name] = {
            "model_mae": float(np.mean(np.abs(signed_pred[:, j] - signed_y[:, j]))),
            "yesterday_mae": float(np.mean(np.abs(signed_today[:, j] - signed_y[:, j]))),
            "model_direction": direction_hit(signed_pred[:, j], signed_y[:, j]),
            "yesterday_direction": direction_hit(signed_today[:, j], signed_y[:, j]),
            "model_strength_mae": float(
                np.mean(np.abs(np.abs(signed_pred[:, j]) - np.abs(signed_y[:, j])))
            ),
            "yesterday_strength_mae": float(
                np.mean(np.abs(np.abs(signed_today[:, j]) - np.abs(signed_y[:, j])))
            ),
            "median_strength_bp": float(np.median(np.abs(signed_y[:, j]))),
            "pred_median_strength_bp": float(np.median(np.abs(signed_pred[:, j]))),
            "share_main_up": float(np.mean(signed_y[:, j] > 0)),
        }
    out["by_asset"] = by_asset
    return out


def direction_hit(pred, y) -> float:
    return float(np.mean(np.sign(pred) == np.sign(y)))


def metric(pred, y, train_mean) -> dict[str, float]:
    err = pred - y
    sse = float(np.sum(err**2))
    base = float(np.sum((y - train_mean) ** 2))
    return {
        "mae_bp": float(np.mean(np.abs(err))),
        "rmse_bp": float(np.sqrt(np.mean(err**2))),
        "r2_vs_train_mean": float(1.0 - sse / base) if base > 0 else float("nan"),
        "direction_hit": direction_hit(pred, y),
        "strength_mae_bp": float(np.mean(np.abs(np.abs(pred) - np.abs(y)))),
    }


if __name__ == "__main__":
    main()
