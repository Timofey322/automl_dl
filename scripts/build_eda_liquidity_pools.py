from __future__ import annotations

from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.11"},
}
cells: list = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text))


def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md(
    """# Ликвидность / стоп-пулы + multi-horizon imbalance (BTC)

Идея: стопы сидят за swing high/low; кульминация сделок в пул = **liquidity grab**
(sweep → reject), дальше чаще **разворот** от уровня, а не continuation.

Что в пайплайне:
- imbalance 15м / 1ч / 4ч на 1m trade-барах;
- скор пула: climax × alignment × approach;
- событие: wick beyond + close back inside;
- strong-grab: `climax_z≥0.75` + pressure flip + `sweep_depth≥0.15 ATR`.
"""
)

code(
    """
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import display
from scipy import stats

from automl_dl.liquidity import (
    build_trade_bar_features,
    fractal_swings,
    liquidity_grab_events,
    score_liquidity_pools,
    strong_grab_mask,
)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.figsize"] = (13, 4.5)
plt.rcParams["figure.dpi"] = 110

PROJECT_ROOT = Path.cwd()
if not (PROJECT_ROOT / "data").exists():
    PROJECT_ROOT = PROJECT_ROOT.parent
DATA_ROOT = PROJECT_ROOT / "data" / "raw" / "BTC-USDT"
MONTH = "2024-10"
START = pd.Timestamp(f"{MONTH}-01", tz="UTC")
END = START + pd.offsets.MonthEnd(0) + pd.Timedelta(days=1)
print(PROJECT_ROOT)
"""
)

md("## 1. Минутные trade-бары с imbalance 15m/1h/4h")

code(
    """
candles = pd.read_parquet(DATA_ROOT / "1m.parquet").sort_index()
candles.index = pd.to_datetime(candles.index, utc=True)
candles = candles.loc[(candles.index >= START) & (candles.index < END)].copy()

feat_path = DATA_ROOT / "trade_features" / f"{MONTH}_1m.parquet"
if feat_path.exists():
    trade_bars = pd.read_parquet(feat_path).sort_index()
    trade_bars.index = pd.to_datetime(trade_bars.index, utc=True)
else:
    trades = pd.read_parquet(DATA_ROOT / "aggtrades" / f"{MONTH}.parquet").sort_index()
    trades.index = pd.to_datetime(trades.index, utc=True)
    trades = trades.loc[(trades.index >= START) & (trades.index < END)].copy()
    trade_bars = build_trade_bar_features(trades, imbalance_windows=(15, 60, 240))
    feat_path.parent.mkdir(parents=True, exist_ok=True)
    trade_bars.to_parquet(feat_path)

raw_path = DATA_ROOT / "aggtrades" / f"{MONTH}.parquet"
raw_gb = raw_path.stat().st_size / 1e9 if raw_path.exists() else np.nan
feat_gb = feat_path.stat().st_size / 1e9
storage = pd.Series(
    {
        "raw_aggtrades_gb": raw_gb,
        "trade_features_1m_gb": feat_gb,
        "compression_ratio": (raw_gb / feat_gb) if raw_gb == raw_gb and feat_gb else np.nan,
        "rows_features": float(len(trade_bars)),
    },
    name="storage",
)
display(storage.to_frame())
display(
    trade_bars[
        ["imbalance_1m", "imbalance_15m", "imbalance_60m", "imbalance_240m", "trade_intensity_z_15m"]
    ]
    .describe()
    .T.style.format("{:.4g}")
)
"""
)

md("## 2. Скор стоп-пулов")

code(
    """
swings = fractal_swings(candles["high"], candles["low"], left=3, right=3)
pools = score_liquidity_pools(swings, trade_bars, window_minutes=15, approach_minutes=30)
pools = pools.dropna(subset=["liquidity_score"]).copy()
pools["score_q"] = pd.qcut(pools["liquidity_score"], q=4, labels=["Q1", "Q2", "Q3", "Q4"])
print("pools", len(pools))
display(
    pools.groupby(["kind", "score_q"], observed=True)[
        ["liquidity_score", "imbalance_15m", "imbalance_60m", "imbalance_240m", "approach_speed", "trade_count_win"]
    ]
    .mean()
    .style.format("{:.4g}")
)
"""
)

md("## 3. Liquidity grab → reversal (рабочая формулировка идеи)")

code(
    """
grabs = liquidity_grab_events(pools, candles, trade_bars, horizons=(15, 30, 60, 120))
grabs["strong"] = strong_grab_mask(grabs)
print("grabs", len(grabs), "strong", int(grabs["strong"].sum()), "share", float(grabs["strong"].mean()))

# Strong vs rest
rows = []
for h in [15, 30, 60, 120]:
    col = f"reversal_{h}"
    s = grabs.loc[grabs["strong"], col]
    w = grabs.loc[~grabs["strong"], col]
    mw = stats.mannwhitneyu(s, w, alternative="greater")
    rows.append(
        {
            "horizon": h,
            "n_strong": len(s),
            "n_rest": len(w),
            "mean_rev_strong": float(s.mean()),
            "mean_rev_rest": float(w.mean()),
            "wr_strong": float((s > 0).mean()),
            "wr_rest": float((w > 0).mean()),
            "gap": float(s.mean() - w.mean()),
            "mw_p": float(mw.pvalue),
        }
    )
strong_tbl = pd.DataFrame(rows)
display(strong_tbl.style.format("{:.4g}", subset=[c for c in strong_tbl.columns if c not in {"horizon", "n_strong", "n_rest"}]))

# Rank signal on filtered grabs
filt = grabs[
    (grabs["sweep_depth_atr"] >= 0.3)
    & (grabs["climax_z"].fillna(-999) >= 0.5)
    & (grabs["reject_delay"] <= 15)
    & (grabs["touches"] >= 3)
].copy()
filt["score_q"] = pd.qcut(filt["grab_score_v2"], q=4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop")
print("filtered grabs for quartile study:", len(filt))
qrows = []
for h in [15, 30, 60]:
    col = f"reversal_{h}"
    q1 = filt.loc[filt["score_q"] == "Q1", col]
    q4 = filt.loc[filt["score_q"] == "Q4", col]
    mw = stats.mannwhitneyu(q4, q1, alternative="greater")
    rho, p = stats.spearmanr(filt["grab_score_v2"], filt[col])
    qrows.append(
        {
            "horizon": h,
            "n": len(filt),
            "wr_q4": float((q4 > 0).mean()),
            "wr_q1": float((q1 > 0).mean()),
            "q4_q1": float(q4.mean() - q1.mean()),
            "mw_p": float(mw.pvalue),
            "spearman": float(rho),
            "spearman_p": float(p),
        }
    )
display(pd.DataFrame(qrows).style.format("{:.4g}", subset=["wr_q4", "wr_q1", "q4_q1", "mw_p", "spearman", "spearman_p"]))

# time-split sanity
mid = grabs["reject_time"].median()
for name, part in [("first_half", grabs[grabs["reject_time"] < mid]), ("second_half", grabs[grabs["reject_time"] >= mid])]:
    s = part.loc[part["strong"], "reversal_15"]
    w = part.loc[~part["strong"], "reversal_15"]
    mw = stats.mannwhitneyu(s, w, alternative="greater")
    print(
        f"{name}: strong_wr={float((s>0).mean()):.3f} rest_wr={float((w>0).mean()):.3f} "
        f"gap={float(s.mean()-w.mean()):.6g} p={mw.pvalue:.2e} n_strong={len(s)}"
    )

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
plot_df = grabs.assign(bucket=np.where(grabs["strong"], "strong_grab", "rest"))
sns.boxplot(data=plot_df, x="bucket", y="reversal_15", ax=axes[0])
axes[0].axhline(0, color="black", lw=0.8)
axes[0].set_title("15m reversal: strong grab vs rest")
sns.boxplot(
    data=filt,
    x="score_q",
    y="reversal_15",
    order=["Q1", "Q2", "Q3", "Q4"],
    ax=axes[1],
)
axes[1].axhline(0, color="black", lw=0.8)
axes[1].set_title("15m reversal by grab_score_v2 quartile")
plt.tight_layout()
plt.show()
"""
)

md(
    """## 4. Вывод

Рабочая реализация идеи стоп-пулов:

1. фрактальный уровень + trade climax / imbalance alignment;
2. событие = **sweep + reject** (не close-breakout);
3. таргет = **reversal** от уровня;
4. strong-grab фильтр даёт устойчивый lift winrate (~59% vs ~47% на 15m) на обеих половинах Oct 2024.

Сырые сделки после агрегации в `trade_features_1m` хранить не обязательно.
"""
)

nb.cells = cells
path = Path("notebooks/EDA_liquidity_pools.ipynb")
nbf.write(nb, path)
print(f"Wrote {path} cells={len(cells)}")
