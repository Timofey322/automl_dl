"""Published Noise Area rule on CFD minutes. No fitted parameters.

    python noise_area.py            SPX, 2015-2026, protocol NOISE_AREA.txt
    python noise_area.py --holdout  NDX, 2013-2014, protocol NOISE_AREA_NDX.txt
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from market import ASSETS, CACHE, FEE
from score import nw

RUNS = Path(__file__).resolve().parent / "runs"
SIGNAL = np.arange(29, 360, 30)  # last bar closed before 10:00, 10:30, ..., 15:30
LOOKBACK = 14
PUBLISHED = pd.Timestamp("2024-05-10")


def load(since=2014):
    with np.load(CACHE) as z:
        t = pd.to_datetime(z["ns"], utc=True).tz_convert("America/New_York").tz_localize(None)
        minute = np.asarray(t.hour * 60 + t.minute - 570)
        near = (t.year >= since) & (t.weekday < 5) & (minute >= -30) & (minute < 390)
        raw = {k: z[k][near] for k in ("close", "high", "low", "spread", "volume")}
    day, minute = t[near].normalize(), minute[near]
    rows, days, prev = [], [], None
    codes, names = pd.factorize(day)
    edges = np.r_[np.flatnonzero(np.r_[True, np.diff(codes) != 0]), len(codes)]
    for i, name in enumerate(names):
        s = slice(edges[i], edges[i + 1])
        m, cash = minute[s], minute[s] >= 0
        if not cash.any():
            continue
        c = raw["close"][s]
        k = m[cash]
        if prev is not None and len(k) >= 300 and k[0] < 5 and k[-1] >= 385:
            # The last quote before 9:30 is the opening price of a round-the-clock CFD.
            start = c[~cash][-1] if (~cash).any() else c[cash][0]
            grid = {q: np.full((390, 3), np.nan) for q in raw}
            for q in raw:
                grid[q][k] = raw[q][s][cash]
            grid["volume"] = np.nan_to_num(grid["volume"])
            grid["close"] = pd.DataFrame(np.vstack([start, grid["close"]])).ffill().to_numpy()[1:]
            grid["spread"] = pd.DataFrame(grid["spread"]).ffill().bfill().to_numpy()
            for q in ("high", "low"):
                grid[q] = np.where(np.isnan(grid[q]), grid["close"], grid[q])
            rows.append((start, prev, grid))
            days.append(name)
        prev = c[cash][-1]
    out = {q: np.stack([r[2][q] for r in rows]) for q in raw}
    out["open"], out["prev"] = np.stack([r[0] for r in rows]), np.stack([r[1] for r in rows])
    assert all(np.isfinite(a).all() for a in out.values())
    return pd.DatetimeIndex(days), out


def targets(d):
    """Position wanted after each check: day, check, asset."""
    price = d["close"][:, SIGNAL]
    move = np.abs(price / d["open"][:, None] - 1)
    sigma = np.full_like(move, np.nan)
    for i in range(LOOKBACK, len(move)):
        sigma[i] = move[i - LOOKBACK : i].mean(0)
    typical = (d["high"] + d["low"] + d["close"]) / 3 * d["volume"]
    vwap = (np.cumsum(typical, 1) / np.maximum(np.cumsum(d["volume"], 1), 1e-9))[:, SIGNAL]
    upper = np.maximum(d["open"], d["prev"])[:, None] * (1 + sigma)
    lower = np.minimum(d["open"], d["prev"])[:, None] * (1 - sigma)
    return (price > np.maximum(upper, vwap)).astype(int) - (price < np.minimum(lower, vwap))


def trades(days, d, want, delay=1):
    book = []
    for i, k in np.ndindex(len(days), len(ASSETS)):
        side, entry = 0, -1
        for bar, new in [*zip(SIGNAL + delay, want[i, :, k]), (389, 0)]:
            if new == side:
                continue
            if side:
                a, b = d["close"][i, entry, k], d["close"][i, bar, k]
                cost = 5e3 * (d["spread"][i, entry, k] + d["spread"][i, bar, k]) + FEE
                book.append((days[i], k, side, entry, bar, 1e4 * side * (b / a - 1), cost))
            side, entry = new, bar
    book = pd.DataFrame(book, columns=["day", "asset", "side", "entry", "exit", "gross", "cost"])
    book["net"] = book.gross - book.cost
    return book


def daily(book, days, column="net"):
    table = book.pivot_table(index="day", columns="asset", values=column, aggfunc="sum")
    return table.reindex(index=days, columns=range(len(ASSETS))).fillna(0).to_numpy()


def check(days, d, want, book):
    # Independent minute-by-minute cash account, without the trade list.
    rng = np.random.default_rng(0)
    totals = daily(book, days)
    for i in rng.choice(np.arange(LOOKBACK, len(days)), 400, replace=False):
        for k in range(len(ASSETS)):
            pos = units = pnl = 0.0
            for bar in range(390):
                px, half = d["close"][i, bar, k], d["spread"][i, bar, k] / 2
                hit = np.flatnonzero(SIGNAL + 1 == bar)
                new = 0 if bar == 389 else want[i, hit[0], k] if len(hit) else pos
                if new != pos:
                    if pos:
                        pnl += 1e4 * units * px - 1e4 * half - FEE / 2
                    units = new / px
                    if new:
                        pnl -= 1e4 * units * px + 1e4 * half + FEE / 2
                    pos = new
            assert abs(pnl - totals[i, k]) < 1e-6
    # Changing prices after a check must not change that check or earlier ones.
    for i, j in zip(rng.integers(LOOKBACK, len(days), 5), rng.integers(0, 12, 5)):
        z = {q: a.copy() for q, a in d.items()}
        for q in ("close", "high", "low", "volume"):
            z[q][i, SIGNAL[j] + 1 :] *= 1.5
            z[q][i + 1 :] *= 1.5
        new = targets(z)
        assert (new[:i] == want[:i]).all() and (new[i, : j + 1] == want[i, : j + 1]).all()
    print("checks passed", flush=True)


def describe(net, book=None):
    out = {**nw(net), "sessions": len(net), "sharpe": float(net.mean() / net.std() * 252**0.5)}
    equity = np.cumsum(np.r_[0, net])
    out["drawdown_bp"] = float((np.maximum.accumulate(equity) - equity).max())
    if book is not None and len(book):
        out.update(
            trades=len(book),
            gross_trade=float(book.gross.mean()),
            cost_trade=float(book.cost.mean()),
            net_trade=float(book.net.mean()),
            win=float((book.net > 0).mean()),
            long=[int((book.side > 0).sum()), float(book.net[book.side > 0].mean())],
            short=[int((book.side < 0).sum()), float(book.net[book.side < 0].mean())],
        )
    return out


def holdout():
    """NDX before 2015. This span was not scored by the 2015-2026 check."""
    days, d = load(since=2013)
    want = targets(d)
    book = trades(days, d, want)
    check(days, d, want, book)
    net, gross = daily(book, days), daily(book, days, "gross")
    use = np.asarray((np.arange(len(days)) >= LOOKBACK) & (days.year < 2015))
    part = book[book.day.isin(days[use])]
    report = {
        "first": str(days[use][0].date()),
        "last": str(days[use][-1].date()),
        "NDX": describe(net[use, 1], part[part.asset == 1]),
        "NDX_gross": nw(gross[use, 1]),
        "SPX": describe(net[use, 0], part[part.asset == 0]),
        "DJI": describe(net[use, 2], part[part.asset == 2]),
    }
    s = report["NDX"]
    report["gate"] = bool(s["mean"] > 0 and s["p"] < 0.05)
    part.to_csv(RUNS / "noise_area_ndx_trades.csv", index=False)
    (RUNS / "noise_area_ndx.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report["first"], report["last"], "sessions", int(use.sum()))
    for key in ("NDX", "SPX", "DJI"):
        x = report[key]
        print(
            f"{key} {x['mean']:+.2f}±{x['se']:.2f} [{x['low']:+.2f};{x['high']:+.2f}] "
            f"p={x['p']:.3f} n={x['trades']} gross/tr={x['gross_trade']:+.2f} "
            f"cost={x['cost_trade']:.2f} net/tr={x['net_trade']:+.2f} win={x['win']:.3f}"
        )
    g = report["NDX_gross"]
    print(f"NDX gross/session {g['mean']:+.2f}±{g['se']:.2f} p={g['p']:.3f}")
    print("gate", report["gate"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout", action="store_true")
    if parser.parse_args().holdout:
        holdout()
        return
    days, d = load()
    want = targets(d)
    book = trades(days, d, want)
    check(days, d, want, book)
    fast = trades(days, d, want, delay=0)
    use = np.asarray(days.year >= 2015)
    net, quick = daily(book, days), daily(fast, days)

    last = d["close"][:, -1]
    ret = pd.DataFrame(last).pct_change()
    lever = np.minimum(4, 0.02 / ret.rolling(LOOKBACK).std().shift().to_numpy())
    hold = 1e4 * (last / d["close"][:, 30] - 1)
    hold -= 5e3 * (d["spread"][:, 30] + d["spread"][:, -1]) + FEE

    blocks = {
        "all": use,
        "before": use & np.asarray(days <= PUBLISHED),
        "after": np.asarray(days > PUBLISHED),
    }
    report = {}
    for name, mask in blocks.items():
        part = book[book.day.isin(days[mask])]
        r = {a: describe(net[mask, k], part[part.asset == k]) for k, a in enumerate(ASSETS)}
        r["MEAN3"] = describe(net[mask].mean(1))
        r["SPX_no_delay"] = describe(quick[mask, 0])
        r["SPX_vol_target"] = describe((net * lever)[mask, 0])
        r["SPX_long_10_to_close"] = describe(hold[mask, 0])
        r["SPX_minus_long"] = nw(net[mask, 0] - hold[mask, 0])
        report[name] = r
    report["years_SPX"] = {
        int(y): [
            int((days.year == y).sum()),
            int(((book.asset == 0) & (book.day.dt.year == y)).sum()),
            float(net[days.year == y, 0].mean()),
            float(daily(book, days, "gross")[days.year == y, 0].mean()),
        ]
        for y in np.unique(days.year[use])
    }
    a, b = report["all"]["SPX"], report["after"]["SPX"]
    report["gate"] = {"A": a["mean"] > 0 and a["p"] < 0.05, "B": b["mean"] > 0}
    book[book.day.dt.year >= 2015].to_csv(RUNS / "noise_area_trades.csv", index=False)
    (RUNS / "noise_area.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(days[use][0].date(), days[-1].date())
    for name in blocks:
        for key, s in report[name].items():
            extra = ""
            if "trades" in s:
                extra = (
                    f" n={s['trades']} gross/tr={s['gross_trade']:+.2f} cost={s['cost_trade']:.2f} "
                    f"net/tr={s['net_trade']:+.2f} win={s['win']:.3f} L={s['long']} S={s['short']}"
                )
            print(
                f"{name:6s} {key:21s} days={s.get('sessions', 0)} {s['mean']:+.2f}±{s['se']:.2f} "
                f"[{s['low']:+.2f};{s['high']:+.2f}] p={s['p']:.3f} sh={s.get('sharpe', 0):+.2f} "
                f"dd={s.get('drawdown_bp', 0):.0f}{extra}"
            )
    print(json.dumps(report["years_SPX"]))
    print("gate", report["gate"])


if __name__ == "__main__":
    main()
