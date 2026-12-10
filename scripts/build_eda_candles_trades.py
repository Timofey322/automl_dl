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
    """# Подробный EDA: свечи и сделки BTC/USDT

**Период:** октябрь 2024  
**Свечи:** `1m.parquet`  
**Сделки:** Binance Vision `aggTrades` → `aggtrades/2024-10.parquet`

Разбираем качество данных, микроструктуру, связь trade-фич с движением цены, triple-barrier таргет и практические рекомендации по архитектуре модели.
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
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    r2_score,
)
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.tsa.stattools import adfuller, kpss

from automl_dl.data.binance_vision import aggtrades_to_ohlcv
from automl_dl.features import add_market_features
from automl_dl.labels import triple_barrier_labels

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.figsize"] = (14, 5)
plt.rcParams["figure.dpi"] = 110

PROJECT_ROOT = Path.cwd()
if not (PROJECT_ROOT / "data").exists():
    PROJECT_ROOT = PROJECT_ROOT.parent
DATA_ROOT = PROJECT_ROOT / "data" / "raw" / "BTC-USDT"
MONTH = "2024-10"
START = pd.Timestamp(f"{MONTH}-01", tz="UTC")
END = START + pd.offsets.MonthEnd(0) + pd.Timedelta(days=1)
LABEL_NAMES = {-1: "SHORT", 0: "NO TRADE", 1: "LONG"}
print(PROJECT_ROOT)
"""
)

md("## 1. Свечи 1m: качество, распределение, стационарность")

code(
    """
candles_all = pd.read_parquet(DATA_ROOT / "1m.parquet").sort_index()
candles_all.index = pd.to_datetime(candles_all.index, utc=True)
candles = candles_all.loc[(candles_all.index >= START) & (candles_all.index < END)].copy()

expected = pd.date_range(START, END, freq="1min", inclusive="left", tz="UTC")
missing_ts = expected.difference(candles.index)
candles["log_return"] = np.log(candles["close"]).diff()
candles["range_pct"] = (candles["high"] - candles["low"]) / candles["close"].shift(1)
candles["log_volume"] = np.log1p(candles["volume"])
candles["abs_return"] = candles["log_return"].abs()
candles["hour_utc"] = candles.index.hour
candles["weekday"] = candles.index.dayofweek

candle_summary = pd.Series(
    {
        "bars": len(candles),
        "missing_minutes": len(missing_ts),
        "zero_volume": int((candles["volume"] <= 0).sum()),
        "ohlc_violations": int(
            (
                (candles["high"] < candles[["open", "close"]].max(axis=1))
                | (candles["low"] > candles[["open", "close"]].min(axis=1))
                | (candles["high"] < candles["low"])
            ).sum()
        ),
        "mean_abs_return": float(candles["abs_return"].mean()),
        "return_std": float(candles["log_return"].std()),
        "return_skew": float(candles["log_return"].skew()),
        "return_kurt": float(candles["log_return"].kurt()),
    },
    name="candles",
)
display(candle_summary.to_frame())
display(candles[["open", "high", "low", "close", "volume", "log_return", "range_pct"]].describe(
    percentiles=[0.01, 0.5, 0.99]
).T)

# Stationarity on October subsample
ret = candles["log_return"].dropna()
logp = np.log(candles["close"])
adf_p = adfuller(ret, maxlag=20, regression="c", autolag=None)[1]
kpss_p = kpss(ret, regression="c", nlags="auto")[1]
adf_p_price = adfuller(logp, maxlag=20, regression="c", autolag=None)[1]
kpss_p_price = kpss(logp, regression="c", nlags="auto")[1]
display(
    pd.DataFrame(
        [
            {"ряд": "log(price)", "ADF p": adf_p_price, "KPSS p": kpss_p_price},
            {"ряд": "log-return", "ADF p": adf_p, "KPSS p": kpss_p},
        ]
    ).set_index("ряд").style.format("{:.4g}")
)

fig, axes = plt.subplots(2, 2, figsize=(14, 8))
axes[0, 0].plot(candles.index, candles["close"], lw=0.7)
axes[0, 0].set_title("BTC close 1m")
axes[0, 1].plot(candles.index, candles["log_return"], lw=0.35, alpha=0.75)
axes[0, 1].set_title("log-return")
axes[1, 0].hist(ret, bins=120, color="#1d3557")
axes[1, 0].set_title("return histogram")
plot_acf(candles["abs_return"].dropna(), lags=60, ax=axes[1, 1], zero=False)
axes[1, 1].set_title("ACF |return|")
plt.tight_layout()
plt.show()
"""
)

md("## 2. Внутридневная сезонность и режимы волатильности")

code(
    """
by_hour = candles.groupby("hour_utc").agg(
    mean_abs_return=("abs_return", "mean"),
    mean_volume=("volume", "mean"),
    mean_range=("range_pct", "mean"),
)
by_weekday = candles.groupby("weekday").agg(
    mean_abs_return=("abs_return", "mean"),
    mean_volume=("volume", "mean"),
)

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
by_hour["mean_abs_return"].plot(kind="bar", ax=axes[0], color="#1d3557")
axes[0].set_title("|return| by hour UTC")
by_hour["mean_volume"].plot(kind="bar", ax=axes[1], color="#457b9d")
axes[1].set_title("volume by hour UTC")
by_weekday["mean_abs_return"].plot(kind="bar", ax=axes[2], color="#2a9d8f")
axes[2].set_title("|return| by weekday")
plt.tight_layout()
plt.show()

vol_1h = candles["log_return"].rolling(60).std()
candles["vol_regime"] = pd.qcut(vol_1h, q=3, labels=["low", "mid", "high"])
regime_stats = candles.groupby("vol_regime", observed=True).agg(
    n=("close", "size"),
    mean_abs_return=("abs_return", "mean"),
    mean_volume=("volume", "mean"),
    mean_range=("range_pct", "mean"),
)
display(regime_stats.style.format("{:.4g}"))
"""
)

md(
    """## 3. Сделки: микроструктура

`is_buyer_maker=True` ⇒ buyer был maker ⇒ агрессор **продавец**.  
Buy-aggressor: `is_buyer_maker=False`.
"""
)

code(
    """
trades = pd.read_parquet(DATA_ROOT / "aggtrades" / f"{MONTH}.parquet").sort_index()
trades.index = pd.to_datetime(trades.index, utc=True)
trades["notional"] = trades["price"] * trades["quantity"]
trades["is_buy_aggressor"] = ~trades["is_buyer_maker"]
trades["minute"] = trades.index.floor("min")
trades["dt_sec"] = pd.Series(trades.index, index=trades.index).diff().dt.total_seconds()

trade_summary = pd.Series(
    {
        "n_agg_trades": len(trades),
        "median_qty": float(trades["quantity"].median()),
        "p99_qty": float(trades["quantity"].quantile(0.99)),
        "buy_aggressor_share": float(trades["is_buy_aggressor"].mean()),
        "buy_volume_share": float(
            trades.loc[trades["is_buy_aggressor"], "quantity"].sum() / trades["quantity"].sum()
        ),
        "median_interarrival_sec": float(trades["dt_sec"].median()),
        "p99_interarrival_sec": float(trades["dt_sec"].quantile(0.99)),
        "mean_trades_per_minute": float(len(trades) / max(len(candles), 1)),
        "notional_total_usdt": float(trades["notional"].sum()),
    },
    name="aggtrades",
)
display(trade_summary.to_frame())
display(trades[["price", "quantity", "notional", "dt_sec"]].describe(percentiles=[0.5, 0.9, 0.99]).T)

grouped = trades.groupby("minute", sort=True)
buy = trades.loc[trades["is_buy_aggressor"]].groupby("minute")["quantity"].sum()
sell = trades.loc[~trades["is_buy_aggressor"]].groupby("minute")["quantity"].sum()
per_min = pd.DataFrame(
    {
        "trade_count": grouped.size(),
        "trade_volume": grouped["quantity"].sum(),
        "buy_volume": buy,
        "sell_volume": sell,
        "avg_trade_size": grouped["quantity"].mean(),
        "max_trade_size": grouped["quantity"].max(),
        "notional": grouped["notional"].sum(),
    }
).fillna(0.0)
per_min["vwap"] = per_min["notional"] / per_min["trade_volume"].replace(0.0, np.nan)
per_min["buy_volume_ratio"] = per_min["buy_volume"] / per_min["trade_volume"].replace(0.0, np.nan)
per_min["imbalance"] = (per_min["buy_volume"] - per_min["sell_volume"]) / per_min["trade_volume"].replace(
    0.0, np.nan
)

fig, axes = plt.subplots(2, 2, figsize=(14, 8))
axes[0, 0].plot(per_min.index, per_min["trade_count"], lw=0.45)
axes[0, 0].set_title("Trades per minute")
axes[0, 1].hist(np.log1p(trades["quantity"]), bins=120, color="#457b9d")
axes[0, 1].set_title("log1p(trade size)")
axes[1, 0].hist(
    trades["dt_sec"].clip(upper=trades["dt_sec"].quantile(0.99)).dropna(),
    bins=100,
    color="#2a9d8f",
)
axes[1, 0].set_title("Inter-arrival sec (p99 clip)")
axes[1, 1].plot(per_min.index, per_min["imbalance"].rolling(60, min_periods=10).mean(), lw=0.8)
axes[1, 1].set_title("60m rolling signed imbalance")
plt.tight_layout()
plt.show()

# Trade intensity by hour
trade_hour = per_min.copy()
trade_hour["hour_utc"] = trade_hour.index.hour
hour_trade = trade_hour.groupby("hour_utc").agg(
    mean_trade_count=("trade_count", "mean"),
    mean_imbalance=("imbalance", "mean"),
    mean_avg_size=("avg_trade_size", "mean"),
)
display(hour_trade.style.format("{:.4g}"))
hour_trade["mean_trade_count"].plot(kind="bar", figsize=(12, 3), color="#1d3557")
plt.title("Mean trade count by hour UTC")
plt.tight_layout()
plt.show()
"""
)

md("## 4. Сверка OHLCV: сделки → свечи")

code(
    """
rebuilt = aggtrades_to_ohlcv(trades, rule="1min")
common = candles[["open", "high", "low", "close", "volume"]].add_suffix("_candle").join(
    rebuilt.add_suffix("_trade"),
    how="inner",
)
cmp = pd.DataFrame(
    {
        "close_diff": (common["close_trade"] - common["close_candle"]).abs(),
        "close_rel": (common["close_trade"] - common["close_candle"]).abs() / common["close_candle"],
        "volume_rel": (common["volume_trade"] - common["volume_candle"]).abs()
        / common["volume_candle"].replace(0.0, np.nan),
        "high_diff": (common["high_trade"] - common["high_candle"]).abs(),
        "low_diff": (common["low_trade"] - common["low_candle"]).abs(),
    }
)
recon = pd.Series(
    {
        "common_bars": len(common),
        "share_exact_close": float((cmp["close_diff"] < 1e-8).mean()),
        "share_close_within_1bp": float((cmp["close_rel"] < 1e-4).mean()),
        "median_rel_volume_diff": float(cmp["volume_rel"].median()),
        "p99_rel_volume_diff": float(cmp["volume_rel"].quantile(0.99)),
        "share_exact_high": float((cmp["high_diff"] < 1e-8).mean()),
        "share_exact_low": float((cmp["low_diff"] < 1e-8).mean()),
    },
    name="reconstruction",
)
display(recon.to_frame())
"""
)

md("## 5. Lead–lag: imbalance и будущий return")

code(
    """
panel = candles[["close", "log_return", "abs_return", "range_pct", "log_volume", "hour_utc", "weekday"]].join(
    per_min, how="inner"
)
panel = panel.replace([np.inf, -np.inf], np.nan)

lags = list(range(0, 11))
leadlag = []
for lag in lags:
    # imbalance at t vs return at t+lag
    c = panel["imbalance"].corr(panel["log_return"].shift(-lag))
    c_abs = panel["imbalance"].abs().corr(panel["abs_return"].shift(-lag))
    c_count = panel["trade_count"].corr(panel["abs_return"].shift(-lag))
    leadlag.append(
        {
            "lag_minutes": lag,
            "corr(imb, future_return)": c,
            "corr(|imb|, future_|return|)": c_abs,
            "corr(trade_count, future_|return|)": c_count,
        }
    )
leadlag_df = pd.DataFrame(leadlag).set_index("lag_minutes")
display(leadlag_df.style.format("{:+.4f}"))

leadlag_df.plot(figsize=(12, 4), marker="o")
plt.axhline(0, color="black", lw=0.8)
plt.title("Lead-lag correlations (positive lag = future)")
plt.tight_layout()
plt.show()
"""
)

md("## 6. Triple-barrier таргет на часовых барах + trade-контекст")

code(
    """
# Aggregate to 1h for stable barrier labeling (same setup as main project)
hour_ohlcv = candles[["open", "high", "low", "close", "volume"]].resample("1h").agg(
    {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
).dropna()
hour_feat = add_market_features(hour_ohlcv, volatility_window=24)
labels = triple_barrier_labels(hour_feat, horizon=24, take_profit_atr=2.0, stop_loss_atr=1.0)
hour = pd.concat([hour_feat, labels], axis=1).dropna(subset=["label"])
hour["label"] = hour["label"].astype(int)
hour["target_name"] = hour["label"].map(LABEL_NAMES)

# Hourly trade aggregates from per-minute
trade_1h = per_min.resample("1h").agg(
    {
        "trade_count": "sum",
        "trade_volume": "sum",
        "buy_volume": "sum",
        "sell_volume": "sum",
        "notional": "sum",
        "avg_trade_size": "mean",
        "max_trade_size": "max",
        "imbalance": "mean",
        "buy_volume_ratio": "mean",
    }
)
trade_1h["imbalance_1h"] = (trade_1h["buy_volume"] - trade_1h["sell_volume"]) / trade_1h[
    "trade_volume"
].replace(0.0, np.nan)

model_df = hour.join(trade_1h, how="inner").dropna()
display(model_df["target_name"].value_counts(normalize=True).rename("class_share").to_frame().style.format("{:.2%}"))
display(
    model_df.groupby("target_name")[
        ["log_return", "volatility", "atr_pct", "trade_count", "imbalance_1h", "avg_trade_size"]
    ]
    .mean()
    .style.format("{:.4g}")
)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
model_df["target_name"].value_counts().reindex(["SHORT", "NO TRADE", "LONG"]).plot(
    kind="bar", ax=axes[0], color="#1d3557"
)
axes[0].set_title("Triple-barrier class counts")
sns.boxplot(data=model_df, x="target_name", y="imbalance_1h", ax=axes[1], order=["SHORT", "NO TRADE", "LONG"])
axes[1].set_title("Hourly imbalance by target")
plt.tight_layout()
plt.show()
"""
)

md("## 7. Baseline: candle vs trade vs both")

code(
    """
candle_cols = ["log_return", "range_pct", "log_volume", "volume_change", "volatility", "atr_pct"]
trade_cols = ["trade_count", "trade_volume", "avg_trade_size", "max_trade_size", "imbalance_1h", "buy_volume_ratio", "notional"]
candle_cols = [c for c in candle_cols if c in model_df.columns]
trade_cols = [c for c in trade_cols if c in model_df.columns]

X_sets = {
    "candle": model_df[candle_cols],
    "trade": model_df[trade_cols],
    "both": model_df[candle_cols + trade_cols],
}
y = model_df["label"]
split = int(len(model_df) * 0.8)
majority = float(y.iloc[split:].value_counts(normalize=True).max())

rows = []
reports = {}
for name, X in X_sets.items():
    clf = HistGradientBoostingClassifier(
        max_depth=5,
        learning_rate=0.05,
        max_iter=250,
        random_state=42,
    )
    clf.fit(X.iloc[:split], y.iloc[:split])
    pred = clf.predict(X.iloc[split:])
    yt = y.iloc[split:]
    rows.append(
        {
            "набор": name,
            "n_features": X.shape[1],
            "accuracy": float((pred == yt).mean()),
            "balanced_accuracy": float(balanced_accuracy_score(yt, pred)),
            "share_pred_SHORT": float((pred == -1).mean()),
            "share_pred_FLAT": float((pred == 0).mean()),
            "share_pred_LONG": float((pred == 1).mean()),
        }
    )
    reports[name] = classification_report(
        yt, pred, target_names=["SHORT", "NO TRADE", "LONG"], digits=3
    )

cls_cmp = pd.DataFrame(rows).set_index("набор")
cls_cmp["majority_accuracy"] = majority
display(cls_cmp.style.format("{:.4f}", subset=[c for c in cls_cmp.columns if c != "n_features"]))
print("=== both ===")
print(reports["both"])

# Magnitude model: next-hour abs return from minute panel end-of-hour features
mag = panel[["abs_return", "trade_count", "imbalance", "avg_trade_size", "log_volume", "range_pct"]].dropna()
y_mag = mag["abs_return"].shift(-1)
X_mag_trade = mag[["trade_count", "imbalance", "avg_trade_size"]]
X_mag_candle = mag[["log_volume", "range_pct"]]
valid = y_mag.notna()
X_mag_trade, X_mag_candle, y_mag = X_mag_trade.loc[valid], X_mag_candle.loc[valid], y_mag.loc[valid]
split_m = int(len(y_mag) * 0.8)
mag_rows = []
for name, X in {
    "trade": X_mag_trade,
    "candle": X_mag_candle,
    "both": pd.concat([X_mag_trade, X_mag_candle], axis=1),
}.items():
    reg = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=200, random_state=42)
    reg.fit(X.iloc[:split_m], y_mag.iloc[:split_m])
    pred = reg.predict(X.iloc[split_m:])
    mag_rows.append(
        {
            "набор": name,
            "r2": float(r2_score(y_mag.iloc[split_m:], pred)),
            "corr": float(np.corrcoef(y_mag.iloc[split_m:], pred)[0, 1]),
        }
    )
mag_cmp = pd.DataFrame(mag_rows).set_index("набор")
display(mag_cmp.style.format("{:.4f}"))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
cls_cmp[["accuracy", "balanced_accuracy"]].plot(kind="bar", ax=axes[0])
axes[0].axhline(majority, color="black", ls="--", label="majority")
axes[0].set_title("Direction/triple-barrier HGB")
axes[0].legend()
mag_cmp.plot(kind="bar", ax=axes[1])
axes[1].set_title("Next-minute |return| regression")
plt.tight_layout()
plt.show()
"""
)

md(
    """## 8. Какую модель лучше использовать и рекомендации

### Что показал этот EDA
1. Свечи и aggTrades **согласованы** (OHLCV из сделок совпадает с архивом).
2. Сделки несут полезный сигнал в основном про **интенсивность/волатильность**, а не про лёгкий sign-of-return.
3. Triple-barrier на часах остаётся сложной 3-классовой задачей; табличный HGB склонен к majority.
4. Комбинация candle+trade чуть лучше, чем каждый канал по отдельности, особенно для `|return|`.

### Какую модель выбрать
**Основной кандидат для годового проекта:** мультитаймфреймный **PatchTST / patch-transformer** (или близкий TS-transformer) с двумя входами:
- **candle encoder** на 1m/5m/1h OHLCV+returns+vol;
- **trade encoder** на минутных агрегатах (`trade_count`, imbalance, avg/max size, notional), а не на сыром потоке 40M событий.

Почему не другие как primary:
- **чистый tabular HGB/LightGBM** — хороший baseline и AutoML-поиск фич, но здесь уже видно majority-collapse;
- **сырой tick Transformer end-to-end** — слишком дорого и шумно на старте;
- **foundation zero-shot (Chronos и т.п.)** — полезны как сравнение, не как основная торговая голова под TP/SL;
- **LSTM/GRU** — допустимый простой DL-baseline, но PatchTST обычно лучше для длинных окон и multi-TF.

Рекомендуемый стек моделей по этапам:
1. HGB/LightGBM на candle+trade aggregates (контроль утечек, скорость AutoML)
2. LSTM/Temporal CNN baseline
3. **PatchTST multi-TF + trade aggregates** — главный подход
4. Risk Engine / quantile head для TP/SL и калибровка `NO TRADE`

### Практические рекомендации
- Таргет оставить **triple-barrier** (`LONG/SHORT/NO TRADE`) + отдельно моделировать величину риска (`|return|` / MFE/MAE).
- Сделки использовать как **барные микроструктурные каналы**, optionally short intra-minute windows (например 12×5s) внутри часа.
- Валидация: purged walk-forward, окна рвать на exchange gaps.
- Метрики: не accuracy alone, а balanced accuracy / utility after fees / доля `NO TRADE` / drawdown.
- АвтоML: искать horizon, ATR multipliers, какие trade-агрегаты включать, длины patch/окон.
- Начинать с BTC, затем перенос на ETH/BNB/SOL через shared encoder + symbol embedding.
"""
)

nb.cells = cells
path = Path("notebooks/EDA_candles_trades.ipynb")
path.parent.mkdir(exist_ok=True)
nbf.write(nb, path)
print(f"Wrote {path} cells={len(cells)}")
