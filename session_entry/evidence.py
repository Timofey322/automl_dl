"""Walk-forward evidence for width, side, stop and threshold. Rules are in SPEC.txt, part 1.

Every calendar year is forecast by models fitted on earlier years only. One
session is one observation: the indices move together, so trades inside a
session are averaged before any error is computed. Costs are half the entry
spread, half the exit spread and the round-trip commission, because the panel
holds mid prices.

    python session_entry/evidence.py --block dev
    python session_entry/evidence.py --block clean
"""

from __future__ import annotations

import argparse
import json
import sys
from math import erf, sqrt
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import RUN_DIR  # noqa: E402
from data import is_open  # noqa: E402
from range_model import ITransformerRange  # noqa: E402
from range_regression import NY, _read, minute_channels  # noqa: E402

FILES = ("usa500", "usatech", "usa30")
NAMES = ("SPX", "NDX", "DJI")
N = len(FILES)
START = "2013-10-01"
MIN_LEN = 672
COMMISSION_BP = 1.05
BLOCKS = {
    "clean": ("2016-01-01", "2020-01-01"),
    "dev": ("2020-01-01", "2025-07-28"),
    "burned": ("2025-07-28", "2027-01-01"),
}
SEEDS = (0, 1, 2, 3, 4)
NET = {"window": 256, "batch": 64, "d_model": 128, "n_layers": 3, "n_heads": 2,
       "dropout": 0.067, "lr": 0.00132, "weight_decay": 3.6e-5}
MA_PERIODS = (15, 60, 336, 1320, 6600)
VOL_SPANS = (336, 1320)
ALPHAS = (10.0, 100.0, 1000.0, 10000.0, 100000.0)


# ---------------------------------------------------------------- data

def load_panel() -> dict:
    path = RUN_DIR / "evidence_panel.npz"
    if path.exists():
        z = np.load(path)
        panel = {k: z[k] for k in ("high", "low", "close", "spread", "volume")}
        panel["index"] = pd.DatetimeIndex(pd.to_datetime(z["ns"], unit="ns", utc=True))
        return panel
    cols = {k: [] for k in ("high", "low", "close", "spread", "volume")}
    for asset in FILES:
        bid = _read(asset, "bid", pd.Timestamp(START, tz="UTC"))
        ask = _read(asset, "ask", pd.Timestamp(START, tz="UTC"))
        both = bid.join(ask, how="inner", lsuffix="_bid", rsuffix="_ask")
        mid = (both["close_bid"] + both["close_ask"]) / 2.0
        cols["close"].append(mid.rename(asset))
        cols["high"].append(((both["high_bid"] + both["high_ask"]) / 2.0).rename(asset))
        cols["low"].append(((both["low_bid"] + both["low_ask"]) / 2.0).rename(asset))
        cols["spread"].append(((both["close_ask"] - both["close_bid"]) / mid).rename(asset))
        cols["volume"].append((both["volume_bid"] + both["volume_ask"]).rename(asset))
    frames = {k: pd.concat(v, axis=1, join="inner").sort_index() for k, v in cols.items()}
    keep = is_open(frames["close"].index)
    panel = {k: f.loc[keep].to_numpy(np.float64) for k, f in frames.items()}
    panel["index"] = frames["close"].index[keep]
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(path, ns=panel["index"].as_unit("ns").asi8, **{k: panel[k] for k in cols})
    return panel


def sessions_of(panel: dict) -> pd.DataFrame:
    local = panel["index"].tz_convert(NY)
    minute = np.asarray(local.hour) * 60 + np.asarray(local.minute)
    day = local.normalize() + pd.to_timedelta((np.asarray(local.hour) >= 18).astype(int), unit="D")
    frame = pd.DataFrame({"day": day.tz_localize(None), "minute": minute, "row": np.arange(len(minute))})
    rows = []
    for key, part in frame.groupby("day", sort=True):
        if len(part) < MIN_LEN:
            continue
        m, r = part["minute"].to_numpy(), part["row"].to_numpy()
        cash = r[(m >= 570) & (m < 960)]
        late = r[(m >= 930) & (m < 960)]
        # A half-day closes early: no cash trade and no last half hour.
        full = len(cash) >= 370 and len(late) >= 28
        rows.append({
            "day": key, "start": r[0], "end": r[-1],
            "cash0": cash[0] if full else -1, "cash1": cash[-1] if full else -1,
            "late0": late[0] if full else -1,
        })
    return pd.DataFrame(rows)


def excursions(panel, start: int, end: int) -> tuple[np.ndarray, np.ndarray]:
    entry = panel["close"][start]
    high = np.nanmax(panel["high"][start : end + 1], axis=0)
    low = np.nanmin(panel["low"][start : end + 1], axis=0)
    return 1e4 * (high / entry - 1.0), 1e4 * (1.0 - low / entry)


def build(panel: dict, ses: pd.DataFrame) -> dict:
    """Per-session measurements. Row i describes session i itself, not its forecast."""
    k = len(ses)
    keys = ("up", "down", "ret", "rv", "cup", "cdown", "cret", "night", "rod", "last60", "ma1320", "ma6600", "cc")
    out = {key: np.full((k, N), np.nan) for key in keys}
    close = panel["close"]
    logp = np.log(close)
    ma = {p: pd.DataFrame(close).rolling(p, min_periods=p).mean().to_numpy() for p in (1320, 6600)}
    prev_cash = None
    for i, s in enumerate(ses.itertuples()):
        a, b = s.start, s.end
        out["up"][i], out["down"][i] = excursions(panel, a, b)
        out["ret"][i] = 1e4 * (close[b] / close[a] - 1.0)
        steps = np.diff(logp[a : b + 1 : 5], axis=0)
        out["rv"][i] = 1e4 * np.sqrt((steps**2).sum(axis=0))
        out["last60"][i] = 1e4 * (close[b] / close[b - 60] - 1.0)
        out["ma1320"][i] = 1e4 * (close[b] / ma[1320][b] - 1.0)
        out["ma6600"][i] = 1e4 * (close[b] / ma[6600][b] - 1.0)
        if i:
            out["cc"][i] = 1e4 * (close[b] / close[ses["end"].iloc[i - 1]] - 1.0)
        if s.cash0 >= 0:
            out["cup"][i], out["cdown"][i] = excursions(panel, s.cash0, s.cash1)
            out["cret"][i] = 1e4 * (close[s.cash1] / close[s.cash0] - 1.0)
            if prev_cash is not None:
                # Both signals stop one minute before the entry minute.
                out["night"][i] = 1e4 * (close[s.cash0 - 1] / close[prev_cash] - 1.0)
                out["rod"][i] = 1e4 * (close[s.late0 - 1] / close[prev_cash] - 1.0)
            prev_cash = s.cash1
    return out


# ---------------------------------------------------------------- features

def rolling(x: np.ndarray, n: int) -> np.ndarray:
    return pd.DataFrame(x).rolling(n, min_periods=n).mean().to_numpy()


def lag(x: np.ndarray) -> np.ndarray:
    out = np.full_like(x, np.nan)
    out[1:] = x[:-1]
    return out


def width_features(m: dict, cash: bool) -> np.ndarray:
    """Known before session i opens (session trade) or before 9:30 (cash trade)."""
    span = np.maximum(m["up"] + m["down"], 1.0)
    parts = [lag(np.log(rolling(z, n))) for z in (span, np.maximum(m["rv"], 1.0)) for n in (1, 5, 22)]
    if cash:
        parts.append(np.log1p(np.abs(m["night"])))
    return np.stack(parts, axis=-1)


def side_features(m: dict, ses: pd.DataFrame, cash: bool) -> np.ndarray:
    vol = np.maximum(rolling(m["rv"], 22), 1.0)
    span = np.maximum(m["up"] + m["down"], 1.0)
    parts = [
        m["cc"] / vol,
        rolling(m["cc"], 5) * sqrt(5) / vol,
        rolling(m["cc"], 22) * sqrt(22) / vol,
        (m["up"] - m["down"]) / span,
        (m["ret"] + m["down"]) / span,
        m["last60"] / vol,
        m["ma1320"] / vol,
        m["ma6600"] / vol,
        np.log(span / rolling(span, 22)),
    ]
    parts.append(np.repeat(np.nanmean(parts[0], axis=1, keepdims=True), N, axis=1))
    parts = [lag(p) for p in parts]
    if cash:
        night = m["night"] / lag(vol)
        parts += [night, np.repeat(np.nanmean(night, axis=1, keepdims=True), N, axis=1)]
    dow = pd.DatetimeIndex(ses["day"]).dayofweek.to_numpy()
    parts += [np.repeat((dow == d).astype(float)[:, None], N, axis=1) for d in range(4)]
    return np.clip(np.stack(parts, axis=-1), -10, 10)


# ---------------------------------------------------------------- linear models

def with_assets(f: np.ndarray) -> np.ndarray:
    eye = np.broadcast_to(np.eye(N)[None], (len(f), N, N))
    return np.concatenate([f, eye], axis=-1)


def ols(f: np.ndarray, y: np.ndarray, train: np.ndarray) -> np.ndarray:
    x = with_assets(f)
    ok = train[:, None] & np.isfinite(x).all(-1) & np.isfinite(y)
    beta, *_ = np.linalg.lstsq(x[ok], y[ok], rcond=None)
    return x @ beta


def ridge(f: np.ndarray, y: np.ndarray, train: np.ndarray) -> np.ndarray:
    """Pooled ridge with a free intercept. Alpha comes from the last fifth of train by MSE."""
    ok_all = np.isfinite(f).all(-1) & np.isfinite(y)
    idx = np.flatnonzero(train)
    cut = idx[int(len(idx) * 0.8)]
    row = np.arange(len(f))

    def fit(rows, alpha):
        ok = ok_all & rows[:, None]
        x, t = f[ok], y[ok]
        mu, sd = x.mean(0), np.maximum(x.std(0), 1e-9)
        z = (x - mu) / sd
        beta = np.linalg.solve(z.T @ z + alpha * np.eye(z.shape[1]), z.T @ (t - t.mean()))
        return t.mean() + ((f - mu) / sd) @ beta

    held = ok_all & (train & (row >= cut))[:, None]
    errors = [np.mean((fit(train & (row < cut), a)[held] - y[held]) ** 2) for a in ALPHAS]
    return fit(train, ALPHAS[int(np.argmin(errors))])


# ---------------------------------------------------------------- network

def net_inputs(panel: dict, ses: pd.DataFrame, m: dict) -> np.ndarray:
    channels = minute_channels(panel)
    close = pd.DataFrame(panel["close"])
    ctx = [1e4 * (close / close.rolling(p, min_periods=p).mean() - 1.0) for p in MA_PERIODS]
    lr = np.log(close / close.shift(1))
    ctx += [lr.rolling(s, min_periods=s).std() * 1e4 for s in VOL_SPANS]
    ctx = np.concatenate([c.to_numpy() for c in ctx], axis=1).astype(np.float32)
    series = np.concatenate([channels, ctx], axis=1)
    w = NET["window"]
    x = np.full((len(ses), series.shape[1] + 2 * N, w), np.nan, dtype=np.float32)
    ends = ses["end"].to_numpy()
    for i in range(1, len(ses)):
        e = int(ends[i - 1])
        x[i, : series.shape[1]] = series[e - w + 1 : e + 1].T
        x[i, series.shape[1] :] = np.concatenate([m["up"][i - 1], m["down"][i - 1]])[:, None]
    return x


def fit_net(x, y_width, y_side, train, predict_rows, seed: int) -> tuple[np.ndarray, np.ndarray]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    ok = np.isfinite(x).all((1, 2)) & np.isfinite(y_width).all(1) & np.isfinite(y_side).all(1)
    idx = np.flatnonzero(train & ok)
    cut = int(len(idx) * 0.85)
    fit_idx, stop_idx = idx[:cut], idx[cut:]
    slow = slice(3 * N, x.shape[1])
    mu = x[fit_idx][:, slow].mean(axis=(0, 2))[None, :, None]
    sd = np.maximum(x[fit_idx][:, slow].std(axis=(0, 2)), 1e-6)[None, :, None]

    def batch(rows):
        b = x[rows].copy()
        b[:, slow] = np.clip((b[:, slow] - mu) / sd, -10, 10)
        return torch.from_numpy(b).to(device)

    model = ITransformerRange(NET["window"], n_tokens=x.shape[1], n_assets=N, d_model=NET["d_model"],
                              n_heads=NET["n_heads"], n_layers=NET["n_layers"], dropout=NET["dropout"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=NET["lr"], weight_decay=NET["weight_decay"])
    loss_fn = nn.HuberLoss()
    tw = torch.from_numpy(y_width.astype(np.float32)).to(device)
    ts = torch.from_numpy(y_side.astype(np.float32)).to(device)

    def loss_on(rows):
        width, side = model.forward_parts(batch(rows))
        return loss_fn(width[..., 0], tw[rows]) + loss_fn(side, ts[rows])

    best, state, wait = np.inf, None, 0
    rng = np.random.default_rng(seed)
    for _ in range(30):
        model.train()
        order = rng.permutation(fit_idx)
        for s in range(0, len(order), NET["batch"]):
            opt.zero_grad(set_to_none=True)
            loss_on(order[s : s + NET["batch"]]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            held = float(loss_on(stop_idx))
        if held < best - 1e-5:
            best, wait = held, 0
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= 5:
                break
    model.load_state_dict(state)
    model.eval()
    width_out = np.full((len(x), N), np.nan)
    side_out = np.full((len(x), N), np.nan)
    rows = predict_rows[np.isfinite(x[predict_rows]).all((1, 2))]
    with torch.no_grad():
        for s in range(0, len(rows), 128):
            r = rows[s : s + 128]
            width, side = model.forward_parts(batch(r))
            width_out[r] = width[..., 0].cpu().numpy()
            side_out[r] = side.cpu().numpy()
    return width_out, side_out


# ---------------------------------------------------------------- trades

def trade(panel, asset, side, dist_bp, start, end) -> float:
    """Net bp of one trade. dist_bp None means exit by time. A tie inside a minute is a stop."""
    entry = panel["close"][start, asset]
    row, price = end, panel["close"][end, asset]
    if dist_bp is not None:
        d = entry * dist_bp / 1e4
        hi = panel["high"][start + 1 : end + 1, asset]
        lo = panel["low"][start + 1 : end + 1, asset]
        stop = lo <= entry - d if side > 0 else hi >= entry + d
        take = hi >= entry + d if side > 0 else lo <= entry - d
        si = int(np.argmax(stop)) if stop.any() else 10**9
        ti = int(np.argmax(take)) if take.any() else 10**9
        if min(si, ti) < 10**9:
            hit_stop = si <= ti
            row = start + 1 + min(si, ti)
            price = entry - side * d if hit_stop else entry + side * d
    spread = panel["spread"][[start, row], asset]
    cost = 0.5e4 * np.maximum(spread, 0.0).sum() + COMMISSION_BP
    return 1e4 * side * (price / entry - 1.0) - cost


def book(panel, ses, score, width, window: str, barrier: bool, rows) -> tuple[np.ndarray, np.ndarray]:
    """Net bp and net in width units, [session, asset]. NaN where no trade is possible."""
    bp = np.full((len(ses), N), np.nan)
    a_col, b_col = {"session": ("start", "end"), "cash": ("cash0", "cash1"), "late": ("late0", "cash1")}[window]
    starts, ends = ses[a_col].to_numpy(), ses[b_col].to_numpy()
    for i in rows:
        if starts[i] < 0:
            continue
        for j in range(N):
            if np.isfinite(score[i, j]) and np.isfinite(width[i, j]) and score[i, j] != 0:
                side = 1 if score[i, j] > 0 else -1
                bp[i, j] = trade(panel, j, side, width[i, j] if barrier else None, int(starts[i]), int(ends[i]))
    return bp, bp / width


# ---------------------------------------------------------------- statistics

def nw(series: np.ndarray, lags: int = 5) -> dict:
    v = series[np.isfinite(series)]
    n = len(v)
    d = v - v.mean()
    s = (d @ d) / n
    for k in range(1, lags + 1):
        s += 2 * (1 - k / (lags + 1)) * (d[k:] @ d[:-k]) / n
    se = sqrt(max(s, 1e-18) / n)
    t = v.mean() / se
    return {"n": n, "mean": float(v.mean()), "se": float(se), "t": float(t),
            "p_one_sided": float(0.5 * (1 - erf(t / sqrt(2)))), "mde80": float(2.49 * se)}


def by_session(x: np.ndarray) -> np.ndarray:
    count = np.isfinite(x).sum(1)
    return np.where(count > 0, np.nansum(x, axis=1) / np.maximum(count, 1), np.nan)


def holm(p: dict) -> dict:
    out, running = {}, 0.0
    for i, (key, value) in enumerate(sorted(p.items(), key=lambda kv: kv[1])):
        running = max(running, min(1.0, value * (len(p) - i)))
        out[key] = running
    return out


def rank_ic(score, result) -> dict:
    """Session-level product of ranks: does a larger |score| earn more?"""
    ok = np.isfinite(score) & np.isfinite(result)
    a, b = np.full(score.shape, np.nan), np.full(score.shape, np.nan)
    a[ok] = pd.Series(np.abs(score[ok])).rank(pct=True) - 0.5
    b[ok] = pd.Series(result[ok]).rank(pct=True) - 0.5
    a, b = a - np.nanmean(a), b - np.nanmean(b)
    return nw(by_session(12.0 * a * b))


# ---------------------------------------------------------------- run

def walk(panel, ses, m, first: str, last: str) -> dict:
    day = pd.DatetimeIndex(ses["day"])
    width = np.maximum(np.maximum(m["up"], m["down"]), 1.0)
    cash_width = np.maximum(np.maximum(m["cup"], m["cdown"]), 1.0)
    fw, fcw = width_features(m, False), width_features(m, True)
    fs, fcs = side_features(m, ses, False), side_features(m, ses, True)
    x = net_inputs(panel, ses, m)
    keys = ("har", "median", "yesterday", "net_width", "cash_har", "S1", "S2", "S4")
    out = {key: np.full((len(ses), N), np.nan) for key in keys}
    out["seeds"] = np.full((len(SEEDS), len(ses), N), np.nan)
    for year in range(pd.Timestamp(first).year, (pd.Timestamp(last) - pd.Timedelta(days=1)).year + 1):
        train = np.asarray(day < pd.Timestamp(year, 1, 1))
        rows = np.flatnonzero((day.year == year) & (day >= first) & (day < last))
        if not len(rows):
            continue
        har = np.exp(ols(fw, np.log(width), train))
        cash_har = np.exp(ols(fcw, np.log(cash_width), train))
        out["har"][rows], out["cash_har"][rows] = har[rows], cash_har[rows]
        out["median"][rows] = np.nanmedian(width[train], axis=0)
        out["yesterday"][rows] = lag(width)[rows]
        out["S1"][rows] = ridge(fs, np.clip(m["ret"] / har, -3, 3), train)[rows]
        out["S4"][rows] = ridge(fcs, np.clip(m["cret"] / cash_har, -3, 3), train)[rows]
        widths = []
        for k, seed in enumerate(SEEDS):
            w, s = fit_net(x, np.log(width / har), np.clip((m["up"] - m["down"]) / har, -3, 3), train, rows, seed)
            widths.append(w[rows])
            out["seeds"][k][rows] = s[rows]
        out["net_width"][rows] = har[rows] * np.exp(np.mean(widths, axis=0))
        out["S2"][rows] = out["seeds"][:, rows].mean(0)
        print(f"year {year} train {int(train.sum())} forecast {len(rows)}", flush=True)
    out["S3"] = m["rod"]
    return out


def evaluate(panel, ses, m, f, name: str) -> dict:
    first, last = BLOCKS[name]
    day = pd.DatetimeIndex(ses["day"])
    mask = np.asarray((day >= first) & (day < last))
    rows = np.flatnonzero(mask)
    width = np.maximum(np.maximum(m["up"], m["down"]), 1.0)
    rep: dict = {"sessions": int(mask.sum()), "width": {}, "side": {}, "seeds": [], "exit": {}, "threshold": {}}

    err = {k: np.where(mask[:, None], np.abs(np.log(f[k] / width)), np.nan)
           for k in ("median", "yesterday", "har", "net_width")}
    for k, e in err.items():
        pred = np.log(f[k][mask])
        rep["width"][k] = {"log_mae": float(np.nanmean(e)),
                           "mae_bp": float(np.nanmean(np.abs(f[k][mask] - width[mask]))),
                           "corr_log": float(np.corrcoef(pred.ravel(), np.log(width[mask]).ravel())[0, 1])}
    rep["width"]["W1_har_vs_median"] = nw(by_session(err["median"] - err["har"]))
    rep["width"]["W2_net_vs_har"] = nw(by_session(err["har"] - err["net_width"]))

    ones = np.ones_like(f["har"])
    plan = {"S1": ("session", True, f["har"]), "S2": ("session", True, f["har"]),
            "S3": ("late", False, f["har"]), "S4": ("cash", True, f["cash_har"])}
    p_zero, p_long, cache = {}, {}, {}
    for key, (window, barrier, w) in plan.items():
        bp, r = book(panel, ses, f[key], w, window, barrier, rows)
        lbp, lr = book(panel, ses, np.where(np.isfinite(f[key]), ones, np.nan), w, window, barrier, rows)
        cache[key] = r
        net, diff = nw(by_session(r)), nw(by_session(r - lr))
        gross_side = {"session": m["ret"], "cash": m["cret"]}.get(window)
        hit = None
        if gross_side is not None:
            ok = np.isfinite(bp)
            hit = float((np.sign(f[key][ok]) == np.sign(gross_side[ok])).mean())
        rep["side"][key] = {
            "trades": int(np.isfinite(bp).sum()), "long_share": float((f[key][np.isfinite(bp)] > 0).mean()),
            "net_bp": nw(by_session(bp)), "net_R": net, "always_long_bp": nw(by_session(lbp)),
            "always_long_R": nw(by_session(lr)), "minus_long_R": diff, "sign_hit": hit}
        p_zero[key], p_long[key] = net["p_one_sided"], diff["p_one_sided"]
        rep["threshold"][key] = rank_ic(np.where(np.isfinite(bp), f[key], np.nan), r)
    both = holm({k: max(p_zero[k], p_long[k]) for k in plan})
    for k in plan:
        rep["side"][k]["holm_p"] = both[k]
    for k in range(len(SEEDS)):
        bp, r = book(panel, ses, f["seeds"][k], f["har"], "session", True, rows)
        rep["seeds"].append({"seed": SEEDS[k], "net_bp": nw(by_session(bp))["mean"], "t_R": nw(by_session(r))["t"]})
    for label, score in (("always_long", ones), ("S1", f["S1"]), ("S2", f["S2"])):
        _, rb = book(panel, ses, score, f["har"], "session", True, rows)
        _, rt = book(panel, ses, score, f["har"], "session", False, rows)
        rep["exit"][label] = {"barrier_R": nw(by_session(rb)), "time_R": nw(by_session(rt)),
                              "barrier_minus_time_R": nw(by_session(rb - rt)),
                              "std_barrier": float(np.nanstd(by_session(rb))), "std_time": float(np.nanstd(by_session(rt)))}
    return rep


def show(name: str, rep: dict) -> None:
    print(f"\n=== {name}: {rep['sessions']} sessions")
    for k in ("median", "yesterday", "har", "net_width"):
        print(f"width {k:10s} " + " ".join(f"{a} {b:.3f}" for a, b in rep["width"][k].items()))
    for k in ("W1_har_vs_median", "W2_net_vs_har"):
        print(f"{k}: gain {rep['width'][k]['mean']:+.4f} t {rep['width'][k]['t']:+.2f}")
    for k, s in rep["side"].items():
        print(f"{k} n {s['trades']} long {s['long_share']:.2f} hit {s['sign_hit']} "
              f"net {s['net_bp']['mean']:+.2f}±{s['net_bp']['se']:.2f} bp (mde {s['net_bp']['mde80']:.1f}) "
              f"R t {s['net_R']['t']:+.2f} | long {s['always_long_bp']['mean']:+.2f} bp t {s['always_long_R']['t']:+.2f} "
              f"| minus long t {s['minus_long_R']['t']:+.2f} | holm p {s['holm_p']:.3f} "
              f"| |score| IC t {rep['threshold'][k]['t']:+.2f}")
    print("seeds", [(s["seed"], round(s["net_bp"], 2), round(s["t_R"], 2)) for s in rep["seeds"]])
    for k, e in rep["exit"].items():
        print(f"exit {k}: barrier t {e['barrier_R']['t']:+.2f} time t {e['time_R']['t']:+.2f} "
              f"diff {e['barrier_minus_time_R']['mean']:+.4f} t {e['barrier_minus_time_R']['t']:+.2f} "
              f"std {e['std_barrier']:.3f}/{e['std_time']:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--block", choices=("dev", "clean"), required=True)
    args = parser.parse_args()
    panel = load_panel()
    ses = sessions_of(panel)
    m = build(panel, ses)
    print(f"sessions {len(ses)} from {ses['day'].iloc[0].date()} to {ses['day'].iloc[-1].date()}", flush=True)
    names = ("dev", "burned") if args.block == "dev" else ("clean",)
    f = walk(panel, ses, m, BLOCKS[names[0]][0], BLOCKS[names[-1]][1])
    report = {name: evaluate(panel, ses, m, f, name) for name in names}
    (RUN_DIR / f"evidence_{args.block}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez(RUN_DIR / f"evidence_{args.block}_forecasts.npz", day=ses["day"].to_numpy(), **f)
    for name in names:
        show(name, report[name])


if __name__ == "__main__":
    main()
