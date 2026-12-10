"""Fast search: detect liquidity-grab candidates once, then filter/score offline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from automl_dl.liquidity import _atr, fractal_swings, score_liquidity_pools

ROOT = Path("data/raw/BTC-USDT")
START, END = "2024-10-01", "2024-11-01"
OUT = Path("artifacts")


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    bars = pd.read_parquet(ROOT / "trade_features/2024-10_1m.parquet").sort_index()
    bars.index = pd.to_datetime(bars.index, utc=True)
    candles = pd.read_parquet(ROOT / "1m.parquet").sort_index()
    candles.index = pd.to_datetime(candles.index, utc=True)
    candles = candles.loc[(candles.index >= START) & (candles.index < END)].copy()
    return candles, bars


def detect_grabs(
    pools: pd.DataFrame,
    candles: pd.DataFrame,
    trade_bars: pd.DataFrame,
    *,
    max_age_hours: int = 24,
    min_sweep_atr: float = 0.05,
    reject_within_minutes: int = 45,
    atr_window: int = 60,
    horizons: tuple[int, ...] = (15, 30, 60, 120),
) -> pd.DataFrame:
    """One pass: first sweep+reject per pool, with features and multi-horizon reversal."""
    atr = _atr(candles, window=atr_window)
    close = candles["close"].astype(float).to_numpy()
    high = candles["high"].astype(float).to_numpy()
    low = candles["low"].astype(float).to_numpy()
    idx = candles.index
    idx_map = {ts: i for i, ts in enumerate(idx)}
    atr_arr = atr.to_numpy(dtype=float)

    # trade features aligned to candle index
    tb = trade_bars.reindex(idx)
    climax_arr = tb["trade_intensity_z_15m"].to_numpy(dtype=float) if "trade_intensity_z_15m" in tb else np.full(len(idx), np.nan)
    imb1 = tb["imbalance_1m"].to_numpy(dtype=float) if "imbalance_1m" in tb else np.full(len(idx), np.nan)
    imb15 = tb["imbalance_15m"].to_numpy(dtype=float) if "imbalance_15m" in tb else np.full(len(idx), np.nan)
    imb60 = tb["imbalance_60m"].to_numpy(dtype=float) if "imbalance_60m" in tb else np.full(len(idx), np.nan)
    imb240 = tb["imbalance_240m"].to_numpy(dtype=float) if "imbalance_240m" in tb else np.full(len(idx), np.nan)
    buy_ratio_1m = tb["buy_volume_ratio_1m"].to_numpy(dtype=float) if "buy_volume_ratio_1m" in tb else np.full(len(idx), np.nan)

    events: list[dict[str, object]] = []
    max_age_bars = max_age_hours * 60

    for row in pools.itertuples(index=False):
        known_at = pd.Timestamp(row.known_at)
        if known_at not in idx_map:
            # nearest previous bar
            pos = idx.searchsorted(known_at)
            if pos >= len(idx):
                continue
            known_i = pos
        else:
            known_i = idx_map[known_at]

        level = float(row.level)
        kind = str(row.kind)
        start_i = known_i + 1
        end_i = min(known_i + max_age_bars, len(idx) - 1)
        if start_i >= end_i:
            continue

        # touches in prior 48h
        hist_start = max(0, known_i - 48 * 60)
        a0 = atr_arr[known_i] if np.isfinite(atr_arr[known_i]) else np.nan
        band = (a0 * 0.15) if np.isfinite(a0) and a0 > 0 else level * 1e-4
        touches = int(
            np.sum((high[hist_start:known_i] >= level - band) & (low[hist_start:known_i] <= level + band))
        )

        sweep_i = -1
        reject_i = -1
        a_sweep = np.nan
        for i in range(start_i, end_i + 1):
            a = atr_arr[i]
            if not np.isfinite(a) or a <= 0:
                continue
            if kind == "high":
                swept = high[i] > level + min_sweep_atr * a
            else:
                swept = low[i] < level - min_sweep_atr * a
            if not swept:
                continue
            j_end = min(i + reject_within_minutes, end_i)
            if kind == "high":
                rej = np.where(close[i : j_end + 1] <= level)[0]
            else:
                rej = np.where(close[i : j_end + 1] >= level)[0]
            if len(rej) == 0:
                continue
            sweep_i = i
            reject_i = i + int(rej[0])
            a_sweep = a
            break
        if sweep_i < 0:
            continue

        # same-bar reject is allowed (long wick grab)
        ext = high[sweep_i] if kind == "high" else low[sweep_i]
        sweep_depth = abs(ext - level) / a_sweep
        cz = climax_arr[sweep_i]
        i15 = imb15[sweep_i]
        i60 = imb60[sweep_i]
        i240 = imb240[sweep_i]
        post = imb1[reject_i : reject_i + 5]
        post_imb = float(np.nanmean(post)) if len(post) else np.nan
        # pressure into pool on sweep bar
        into_pool = buy_ratio_1m[sweep_i]
        if kind == "high":
            pressure_into = i15 if np.isfinite(i15) else np.nan
            flip = np.isfinite(pressure_into) and pressure_into > 0 and np.isfinite(post_imb) and post_imb < 0
        else:
            pressure_into = i15 if np.isfinite(i15) else np.nan
            flip = np.isfinite(pressure_into) and pressure_into < 0 and np.isfinite(post_imb) and post_imb > 0

        pool_score = float(row.liquidity_score) if np.isfinite(row.liquidity_score) else 1.0
        approach = float(row.approach_speed) if hasattr(row, "approach_speed") and np.isfinite(row.approach_speed) else 0.0
        cz_pos = cz if np.isfinite(cz) and cz > 0 else 0.0
        grab_score = (
            pool_score
            * (1.0 + cz_pos)
            * (1.0 + sweep_depth)
            * (1.0 + np.log1p(touches))
            * (1.0 + approach * 50.0)
        )
        # alternate score emphasizing flip + climax at sweep
        align = abs(pressure_into) if np.isfinite(pressure_into) else 0.0
        grab_score_v2 = (1.0 + cz_pos) * (1.0 + sweep_depth) * (1.0 + align) * (1.0 + np.log1p(touches))
        if flip:
            grab_score_v2 *= 1.5

        entry = close[reject_i]
        rec: dict[str, object] = {
            "kind": kind,
            "level": level,
            "pivot_time": row.pivot_time,
            "known_at": known_at,
            "sweep_time": idx[sweep_i],
            "reject_time": idx[reject_i],
            "liquidity_score": pool_score,
            "grab_score": grab_score,
            "grab_score_v2": grab_score_v2,
            "climax_z": cz,
            "imbalance_15m": i15,
            "imbalance_60m": i60,
            "imbalance_240m": i240,
            "post_imb_1m": post_imb,
            "pressure_flip": bool(flip),
            "touches": touches,
            "sweep_depth_atr": sweep_depth,
            "approach_speed": approach,
            "reject_delay": reject_i - sweep_i,
        }
        for h in horizons:
            end_h = min(reject_i + h, len(idx) - 1)
            fwd = float(np.log(close[end_h] / entry))
            rev = -fwd if kind == "high" else fwd
            # MFE in reversal direction
            if kind == "high":
                mfe = float(np.log(entry / low[reject_i : end_h + 1].min()))
                mae = float(np.log(high[reject_i : end_h + 1].max() / entry))
            else:
                mfe = float(np.log(high[reject_i : end_h + 1].max() / entry))
                mae = float(np.log(entry / low[reject_i : end_h + 1].min()))
            rec[f"reversal_{h}"] = rev
            rec[f"mfe_{h}"] = mfe
            rec[f"mae_{h}"] = mae
        events.append(rec)

    return pd.DataFrame(events)


def eval_slice(df: pd.DataFrame, score_col: str, rev_col: str, name: str) -> dict | None:
    sub = df.dropna(subset=[score_col, rev_col]).copy()
    if len(sub) < 100:
        return None
    try:
        sub["q"] = pd.qcut(sub[score_col], q=4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop")
    except ValueError:
        return None
    if sub["q"].nunique() < 4:
        return None
    q1 = sub.loc[sub["q"] == "Q1", rev_col]
    q4 = sub.loc[sub["q"] == "Q4", rev_col]
    if len(q1) < 20 or len(q4) < 20:
        return None
    mw = stats.mannwhitneyu(q4, q1, alternative="greater")
    rho, p = stats.spearmanr(sub[score_col], sub[rev_col])
    return {
        "name": name,
        "n": len(sub),
        "q4_q1": float(q4.mean() - q1.mean()),
        "mean_q4": float(q4.mean()),
        "mean_q1": float(q1.mean()),
        "wr_q4": float((q4 > 0).mean()),
        "wr_q1": float((q1 > 0).mean()),
        "mw_p": float(mw.pvalue),
        "spearman": float(rho),
        "spearman_p": float(p),
        "score": score_col,
        "rev": rev_col,
    }


def main() -> None:
    candles, bars = load()
    print("scoring pools...")
    swings = fractal_swings(candles["high"], candles["low"], left=3, right=3)
    pools = score_liquidity_pools(swings, bars, window_minutes=15, approach_minutes=30)
    pools = pools.dropna(subset=["liquidity_score"]).copy()
    print(f"pools={len(pools)}")

    print("detecting grabs...")
    grabs = detect_grabs(pools, candles, bars)
    print(f"grab events={len(grabs)}")
    OUT.mkdir(exist_ok=True)
    grabs.to_parquet(OUT / "liquidity_grabs_raw.parquet")

    rows: list[dict] = []
    # offline filters
    filter_grid = []
    for min_depth in [0.05, 0.15, 0.3]:
        for min_z in [None, 0.5, 1.0]:
            for flip_only in [False, True]:
                for min_touches in [1, 3, 5]:
                    for max_delay in [15, 30, 45]:
                        filter_grid.append((min_depth, min_z, flip_only, min_touches, max_delay))

    score_cols = ["grab_score", "grab_score_v2", "liquidity_score", "climax_z", "sweep_depth_atr"]
    rev_cols = [c for c in grabs.columns if c.startswith("reversal_")]

    for min_depth, min_z, flip_only, min_touches, max_delay in filter_grid:
        mask = (
            (grabs["sweep_depth_atr"] >= min_depth)
            & (grabs["touches"] >= min_touches)
            & (grabs["reject_delay"] <= max_delay)
        )
        if min_z is not None:
            mask &= grabs["climax_z"].fillna(-999) >= min_z
        if flip_only:
            mask &= grabs["pressure_flip"]
        part = grabs.loc[mask]
        tag = f"d{min_depth}_z{min_z}_flip{int(flip_only)}_t{min_touches}_del{max_delay}"
        for sc in score_cols:
            if sc not in part.columns:
                continue
            for rc in rev_cols:
                res = eval_slice(part, sc, rc, f"{tag}|{sc}|{rc}")
                if res:
                    rows.append(res)

    # also: binary "strong grab" vs rest — strong = climax + flip + depth
    strong = grabs[
        (grabs["climax_z"].fillna(-999) >= 0.75)
        & grabs["pressure_flip"]
        & (grabs["sweep_depth_atr"] >= 0.15)
    ]
    weak = grabs.drop(index=strong.index, errors="ignore")
    for rc in rev_cols:
        if len(strong) >= 30 and len(weak) >= 30:
            mw = stats.mannwhitneyu(strong[rc].dropna(), weak[rc].dropna(), alternative="greater")
            rows.append(
                {
                    "name": f"strong_vs_weak|{rc}",
                    "n": len(strong) + len(weak),
                    "q4_q1": float(strong[rc].mean() - weak[rc].mean()),
                    "mean_q4": float(strong[rc].mean()),
                    "mean_q1": float(weak[rc].mean()),
                    "wr_q4": float((strong[rc] > 0).mean()),
                    "wr_q1": float((weak[rc] > 0).mean()),
                    "mw_p": float(mw.pvalue),
                    "spearman": np.nan,
                    "spearman_p": np.nan,
                    "score": "strong_flag",
                    "rev": rc,
                }
            )

    res_df = pd.DataFrame(rows)
    if res_df.empty:
        print("no evaluable slices")
        return
    res_df = res_df.sort_values(["mw_p", "q4_q1"], ascending=[True, False])
    res_df.to_csv(OUT / "liquidity_edge_all.csv", index=False)
    print("\n=== TOP 20 ===")
    print(res_df.head(20).to_string(index=False))
    hits = res_df[(res_df.mw_p < 0.05) & (res_df.q4_q1 > 0) & (res_df.wr_q4 > res_df.wr_q1)]
    print(f"\nhits p<0.05 with wr lift: {len(hits)}")
    if not hits.empty:
        hits.to_csv(OUT / "liquidity_edge_hits.csv", index=False)
        print(hits.head(15).to_string(index=False))
    # also softer hits: p<0.1
    soft = res_df[(res_df.mw_p < 0.1) & (res_df.q4_q1 > 0)]
    print(f"soft hits p<0.1: {len(soft)}")


if __name__ == "__main__":
    main()
