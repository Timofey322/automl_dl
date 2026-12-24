"""Score cached year-ahead forecasts, including all no-trade sessions."""

import json
from math import erfc, sqrt

import numpy as np
import pandas as pd
from market import ASSETS
from models import choose
from pilot import KINDS, RUNS


def nw(x):
    x = np.asarray(x, dtype=float)
    d = x - x.mean()
    var = d @ d + 2 * sum((1 - k / 6) * (d[k:] @ d[:-k]) for k in range(1, 6))
    se = sqrt(max(var, 0)) / len(x)
    p = erfc(x.mean() / (sqrt(2) * se)) / 2 if se else 1.0
    return {
        "mean": float(x.mean()),
        "se": se,
        "low": float(x.mean() - 1.96 * se),
        "high": float(x.mean() + 1.96 * se),
        "p": p,
    }


def portfolio(days, net, cost, at, side):
    take = at >= 0
    row = np.arange(len(days))
    pnl = np.where(take, net[row, at, side], 0).astype(float)
    fees = np.where(take, cost[row, at, side // 2], 0).astype(float)
    return pd.DataFrame(
        {
            "day": days,
            "decision_bar": at,
            "action": side,
            "net_bp": pnl,
            "cost_bp": fees,
            "gross_bp": pnl + fees,
        }
    )


def summary(book):
    r = book.net_bp.to_numpy()
    traded = book[book.action >= 0]
    equity = np.cumsum(np.r_[0, r])
    streak = longest = 0
    for value in traded.net_bp:
        streak = streak + 1 if value < 0 else 0
        longest = max(longest, streak)
    stats = {
        **nw(r),
        "sessions": len(book),
        "trades": len(traded),
        "gross": float(book.gross_bp.mean()),
        "cost": float(book.cost_bp.mean()),
        "drawdown_bp": float((np.maximum.accumulate(equity) - equity).max()),
        "loss_streak": longest,
        "sum_bp": float(r.sum()),
    }
    if len(traded):
        stats.update(
            per_trade=float(traded.net_bp.mean()),
            win=float((traded.net_bp > 0).mean()),
            first=int((traded.decision_bar == 0).sum()),
            entry_quartiles=np.percentile(traded.decision_bar + 1, [25, 50, 75]).tolist(),
        )
    for label, frame in (
        ("long", traded[traded.action % 2 == 0]),
        ("short", traded[traded.action % 2 == 1]),
    ):
        stats[label] = [len(frame), float(frame.net_bp.mean()) if len(frame) else None]
    stats["assets"] = {name: int((traded.action // 2 == j).sum()) for j, name in enumerate(ASSETS)}
    stats["year"] = {
        str(y): [len(df), int((df.action >= 0).sum()), float(df.net_bp.mean())]
        for y, df in book.groupby(book.day.dt.year)
    }
    return stats


def main():
    with np.load(RUNS / "market.npz") as data:
        days, net, cost = data["days"], data["net"], data["cost"]
    controls = ["flat", "long_spx", "ridge", "catboost", "no_wait"]
    books = {}
    for name, value in (("flat", -1), ("long_spx", 0)):
        action = np.full(len(days), value)
        books[name] = portfolio(days, net, cost, action, action)
    for kind in KINDS:
        with np.load(RUNS / f"{kind}.npz") as preds:
            np.testing.assert_array_equal(preds["days"], days)
            q, wait = preds["q"], preds["wait"]
        books[kind] = portfolio(days, net, cost, *choose(q, wait))
        if kind == "tcn":
            books["no_wait"] = portfolio(days, net, cost, *choose(q))
            b = books[kind]
            b["predicted_bp"] = np.where(
                b.action >= 0, q[np.arange(len(b)), b.decision_bar, b.action], np.nan
            )
    stats = {k: summary(b) for k, b in books.items()}
    main_book = books["tcn"]
    paired = {k: nw(main_book.net_bp - b.net_bp) for k, b in books.items() if k != "tcn"}
    worst = 0.0
    for j, k in enumerate(sorted(controls, key=lambda key: paired[key]["p"])):
        worst = max(worst, min(1.0, paired[k]["p"] * (len(controls) - j)))
        paired[k]["holm"] = worst
    stats["tcn"]["changed_by_wait"] = int(
        (
            (main_book.decision_bar != books["no_wait"].decision_bar)
            | (main_book.action != books["no_wait"].action)
        ).sum()
    )
    if stats["tcn"]["trades"]:
        taken = main_book.dropna(subset=["predicted_bp"])
        stats["tcn"]["predicted_bp"] = float(taken.predicted_bp.mean())
        stats["tcn"]["gross_per_trade"] = float(taken.gross_bp.mean())
        stats["tcn"]["cost_per_trade"] = float(taken.cost_bp.mean())
        if taken.predicted_bp.nunique() > 1 and taken.net_bp.nunique() > 1:
            stats["tcn"]["prediction_corr"] = float(taken.predicted_bp.corr(taken.net_bp))
    pd.concat(books, names=["strategy", "row"]).droplevel(1).to_csv(RUNS / "sessions.csv")
    report = {"strategies": stats, "paired": paired}
    (RUNS / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    for k, s in stats.items():
        print(
            f"{k:14s} n={s['trades']:4d} net={s['mean']:+.3f} se={s['se']:.3f} "
            f"gross={s['gross']:+.3f} dd={s['drawdown_bp']:.1f}"
        )
    print(json.dumps(stats["tcn"]))
    print(json.dumps(paired))


if __name__ == "__main__":
    main()
