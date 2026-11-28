"""Quantitative audit of the liquidity-pool detector on BTC Oct 2024."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression

from automl_dl.liquidity import breakout_events, fractal_swings, score_liquidity_pools

ROOT = Path("data/raw/BTC-USDT")
START, END = "2024-10-01", "2024-11-01"


def main() -> None:
    bars = pd.read_parquet(ROOT / "trade_features/2024-10_1m.parquet").sort_index()
    bars.index = pd.to_datetime(bars.index, utc=True)
    candles = pd.read_parquet(ROOT / "1m.parquet").sort_index()
    candles.index = pd.to_datetime(candles.index, utc=True)
    candles = candles.loc[(candles.index >= START) & (candles.index < END)].copy()

    swings = fractal_swings(candles["high"], candles["low"], left=3, right=3)
    pools = score_liquidity_pools(swings, bars, window_minutes=15, approach_minutes=30)
    pools = pools.dropna(subset=["liquidity_score"]).copy()
    pools["score_q"] = pd.qcut(pools["liquidity_score"], q=4, labels=["Q1", "Q2", "Q3", "Q4"])

    print("=== DETECTOR PIPELINE ===")
    print(f"candles={len(candles)} swings={len(swings)} scored_pools={len(pools)}")
    print(pools["kind"].value_counts().to_string())
    print("\nscore describe:")
    print(pools["liquidity_score"].describe(percentiles=[0.25, 0.5, 0.75, 0.9, 0.95]).to_string())

    feat_cols = [
        "liquidity_score",
        "imbalance_15m",
        "imbalance_60m",
        "imbalance_240m",
        "approach_speed",
        "trade_count_win",
        "notional_win",
    ]
    print("\n--- pool features by quartile (mean) ---")
    print(pools.groupby("score_q", observed=True)[feat_cols].mean().round(4).to_string())

    print("\n--- alignment sanity Q1 vs Q4 ---")
    for kind in ["high", "low"]:
        sub = pools[pools.kind == kind]
        for q in ["Q1", "Q4"]:
            s = sub[sub.score_q == q]
            print(
                f"{kind} {q}: n={len(s)} "
                f"imb15={s.imbalance_15m.mean():.4f} "
                f"imb60={s.imbalance_60m.mean():.4f} "
                f"imb240={s.imbalance_240m.mean():.4f} "
                f"approach={s.approach_speed.mean():.5f} "
                f"count={s.trade_count_win.mean():.0f}"
            )

    parts: list[pd.DataFrame] = []
    for h in [15, 60, 240]:
        ev = breakout_events(
            pools,
            candles,
            horizon_minutes=h,
            max_age_hours=12,
            mode="close",
            min_beyond_atr=0.25,
            confirm_bars=2,
            max_prior_sweeps=0,
        )
        if ev.empty:
            continue
        ev = ev.merge(
            pools[["kind", "pivot_time", "level", "score_q", "liquidity_score"]],
            on=["kind", "pivot_time", "level", "liquidity_score"],
            how="left",
        )
        parts.append(ev)
    events = pd.concat(parts, ignore_index=True)

    print("\n=== BREAKOUT EVENTS ===")
    uniq = events.drop_duplicates(["kind", "pivot_time", "level"])
    print(f"event_rows={len(events)} unique_pools_hit={len(uniq)} hit_rate={len(uniq)/len(pools):.3f}")
    print("break_kind @60m:")
    print(events.loc[events.horizon_minutes == 60, "break_kind"].value_counts(normalize=True).round(3).to_string())

    rows = []
    for (h, q), g in events.groupby(["horizon_minutes", "score_q"], observed=True):
        c = g["continuation"]
        rows.append(
            {
                "horizon": int(h),
                "q": str(q),
                "n": len(g),
                "mean_cont": c.mean(),
                "med_cont": c.median(),
                "winrate": float((c > 0).mean()),
                "mean_abs_fwd": g["fwd_log_return"].abs().mean(),
                "mean_mfe": g["mfe"].mean(),
                "mean_mae": g["mae"].mean(),
            }
        )
    summ = pd.DataFrame(rows)
    print("\n--- continuation by horizon x quartile ---")
    print(summ.round(6).to_string(index=False))

    print("\n=== Q4-Q1 gaps + tests ===")
    for h in [15, 60, 240]:
        sub = events[events.horizon_minutes == h]
        q1 = sub.loc[sub.score_q == "Q1", "continuation"]
        q4 = sub.loc[sub.score_q == "Q4", "continuation"]
        a1 = sub.loc[sub.score_q == "Q1", "fwd_log_return"].abs()
        a4 = sub.loc[sub.score_q == "Q4", "fwd_log_return"].abs()
        u_cont = stats.mannwhitneyu(q4, q1, alternative="two-sided")
        u_abs = stats.mannwhitneyu(a4, a1, alternative="two-sided")
        rho, p = stats.spearmanr(sub["liquidity_score"], sub["continuation"])
        rho_a, p_a = stats.spearmanr(sub["liquidity_score"], sub["fwd_log_return"].abs())
        print(
            f"h={h}: Q4-Q1 mean_cont={q4.mean()-q1.mean():.6g} "
            f"wr Q4={(q4>0).mean():.3f} Q1={(q1>0).mean():.3f} MW_p={u_cont.pvalue:.3f}"
        )
        print(
            f"      Q4-Q1 mean_|fwd|={a4.mean()-a1.mean():.6g} MW_p={u_abs.pvalue:.3f} "
            f"spearman(score,cont)={rho:.4f}(p={p:.3f}) "
            f"spearman(score,|fwd|)={rho_a:.4f}(p={p_a:.3f})"
        )

    print("\n=== by kind @60m ===")
    h60 = events[events.horizon_minutes == 60]
    for kind in ["high", "low"]:
        sub = h60[h60.kind == kind]
        for q in ["Q1", "Q4"]:
            c = sub.loc[sub.score_q == q, "continuation"]
            abs_fwd = sub.loc[sub.score_q == q, "fwd_log_return"].abs().mean()
            print(
                f"{kind} {q}: n={len(c)} mean={c.mean():.6g} "
                f"wr={(c>0).mean():.3f} |fwd|={abs_fwd:.6g}"
            )

    print("\n=== what drives score (Spearman among pools) ===")
    for col in [
        "trade_count_win",
        "notional_win",
        "approach_speed",
        "imbalance_15m",
        "imbalance_60m",
        "imbalance_240m",
    ]:
        r, p = stats.spearmanr(pools["liquidity_score"], pools[col], nan_policy="omit")
        print(f"score vs {col}: rho={r:.3f} p={p:.2e}")

    h60c = h60.dropna(subset=["liquidity_score", "trade_count_win", "continuation"]).copy()
    x = np.log1p(h60c[["trade_count_win"]].to_numpy())
    resid = h60c["liquidity_score"] - LinearRegression().fit(x, h60c["liquidity_score"]).predict(x)
    r, p = stats.spearmanr(resid, h60c["continuation"])
    r2, p2 = stats.spearmanr(resid, h60c["fwd_log_return"].abs())
    print("\n=== residual score (de-volumed) @60m ===")
    print(f"resid vs continuation: rho={r:.4f} p={p:.3f}")
    print(f"resid vs |fwd|: rho={r2:.4f} p={p2:.3f}")


if __name__ == "__main__":
    main()
