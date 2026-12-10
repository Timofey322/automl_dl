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
    """# EDA сделок BTC: как использовать в системе

**Данные:** Binance Vision `aggTrades`, BTC/USDT, октябрь 2024  
**Цель:** понять, какие trade-признаки информативны и в каком виде их подавать в AutoML/DL (а не сырым потоком).

Ключевой вопрос: сделки — это отдельный вход модели, сжатый feature-канал, или pretrained score/embedding?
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
from sklearn.inspection import permutation_importance
from sklearn.metrics import balanced_accuracy_score, r2_score

from automl_dl.data.binance_vision import aggtrades_to_ohlcv
from automl_dl.features import add_market_features
from automl_dl.labels import triple_barrier_labels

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

md("## 1. Загрузка и минутная агрегация сделок")

code(
    """
trades = pd.read_parquet(DATA_ROOT / "aggtrades" / f"{MONTH}.parquet").sort_index()
trades.index = pd.to_datetime(trades.index, utc=True)
trades = trades.loc[(trades.index >= START) & (trades.index < END)].copy()
trades["notional"] = trades["price"] * trades["quantity"]
trades["buy"] = (~trades["is_buyer_maker"]).astype(float)
trades["sell"] = trades["is_buyer_maker"].astype(float)
trades["minute"] = trades.index.floor("min")

g = trades.groupby("minute", sort=True)
buy_vol = trades.loc[trades["buy"] > 0].groupby("minute")["quantity"].sum()
sell_vol = trades.loc[trades["sell"] > 0].groupby("minute")["quantity"].sum()
trade_1m = pd.DataFrame(
    {
        "trade_count": g.size(),
        "trade_volume": g["quantity"].sum(),
        "notional": g["notional"].sum(),
        "avg_trade_size": g["quantity"].mean(),
        "max_trade_size": g["quantity"].max(),
        "buy_count": g["buy"].sum(),
        "sell_count": g["sell"].sum(),
        "buy_volume": buy_vol,
        "sell_volume": sell_vol,
    }
).fillna(0.0)
trade_1m["buy_volume_ratio"] = trade_1m["buy_volume"] / trade_1m["trade_volume"].replace(0.0, np.nan)
trade_1m["imbalance"] = (trade_1m["buy_volume"] - trade_1m["sell_volume"]) / trade_1m[
    "trade_volume"
].replace(0.0, np.nan)
trade_1m["count_imbalance"] = (trade_1m["buy_count"] - trade_1m["sell_count"]) / trade_1m[
    "trade_count"
].replace(0.0, np.nan)
trade_1m["vwap"] = trade_1m["notional"] / trade_1m["trade_volume"].replace(0.0, np.nan)
trade_1m["log_trade_count"] = np.log1p(trade_1m["trade_count"])
trade_1m["log_notional"] = np.log1p(trade_1m["notional"])

# short rolling microstructure context (causal)
for w in (5, 15, 60):
    trade_1m[f"imbalance_ma_{w}"] = trade_1m["imbalance"].rolling(w, min_periods=max(2, w // 3)).mean()
    trade_1m[f"trade_count_z_{w}"] = (
        trade_1m["trade_count"] - trade_1m["trade_count"].rolling(w, min_periods=max(2, w // 3)).mean()
    ) / trade_1m["trade_count"].rolling(w, min_periods=max(2, w // 3)).std()

candles = pd.read_parquet(DATA_ROOT / "1m.parquet").sort_index()
candles.index = pd.to_datetime(candles.index, utc=True)
candles = candles.loc[(candles.index >= START) & (candles.index < END)].copy()
candles["log_return"] = np.log(candles["close"]).diff()
candles["abs_return"] = candles["log_return"].abs()
candles["range_pct"] = (candles["high"] - candles["low"]) / candles["close"].shift(1)
candles["log_volume"] = np.log1p(candles["volume"])

panel = candles.join(trade_1m, how="inner").replace([np.inf, -np.inf], np.nan)
print("trades", f"{len(trades):,}", "| minutes", len(panel))
display(trade_1m.describe(percentiles=[0.5, 0.9, 0.99]).T.head(16))
"""
)

md("## 2. На каких горизонтах сделки полезны?")

code(
    """
trade_feats = [
    "trade_count",
    "log_trade_count",
    "avg_trade_size",
    "max_trade_size",
    "imbalance",
    "count_imbalance",
    "buy_volume_ratio",
    "log_notional",
    "imbalance_ma_5",
    "imbalance_ma_15",
    "imbalance_ma_60",
    "trade_count_z_15",
    "trade_count_z_60",
]
horizons = [1, 5, 15, 30, 60]
rows = []
for h in horizons:
    future_ret = panel["log_return"].rolling(h).sum().shift(-h)
    future_abs = future_ret.abs()
    for feat in trade_feats:
        rows.append(
            {
                "horizon_min": h,
                "feature": feat,
                "corr_signed": float(panel[feat].corr(future_ret)),
                "corr_abs": float(panel[feat].corr(future_abs)),
            }
        )
corr_h = pd.DataFrame(rows)
best_abs = (
    corr_h.sort_values("corr_abs", key=np.abs, ascending=False)
    .groupby("horizon_min", sort=True)
    .head(5)
)
display(best_abs.style.format({"corr_signed": "{:+.3f}", "corr_abs": "{:+.3f}"}))

pivot_abs = corr_h.pivot(index="feature", columns="horizon_min", values="corr_abs")
sns.heatmap(pivot_abs, cmap="vlag", center=0, annot=True, fmt=".2f")
plt.title("corr(trade feature, future |return|)")
plt.tight_layout()
plt.show()

pivot_signed = corr_h.pivot(index="feature", columns="horizon_min", values="corr_signed")
sns.heatmap(pivot_signed, cmap="vlag", center=0, annot=True, fmt=".2f")
plt.title("corr(trade feature, future signed return)")
plt.tight_layout()
plt.show()
"""
)

md("## 3. Сделки vs свечи: что предсказывает лучше")

code(
    """
candle_feats = ["log_return", "abs_return", "range_pct", "log_volume"]
split = int(len(panel) * 0.8)

def eval_reg(features: list[str], horizon: int) -> dict:
    y = panel["log_return"].rolling(horizon).sum().shift(-horizon).abs()
    X = panel[features]
    mask = y.notna() & X.notna().all(axis=1)
    X, y = X.loc[mask], y.loc[mask]
    sp = int(len(y) * 0.8)
    model = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=200, random_state=42)
    model.fit(X.iloc[:sp], y.iloc[:sp])
    pred = model.predict(X.iloc[sp:])
    return {
        "horizon_min": horizon,
        "n_features": len(features),
        "r2": float(r2_score(y.iloc[sp:], pred)),
        "corr": float(np.corrcoef(y.iloc[sp:], pred)[0, 1]),
    }

reg_rows = []
for h in [1, 5, 15, 60]:
    for name, feats in {
        "trade": trade_feats,
        "candle": candle_feats,
        "both": trade_feats + candle_feats,
    }.items():
        row = eval_reg(feats, h)
        row["набор"] = name
        reg_rows.append(row)
reg_cmp = pd.DataFrame(reg_rows).set_index(["horizon_min", "набор"])
display(reg_cmp.style.format({"r2": "{:.4f}", "corr": "{:.4f}"}))

# plot R2 by horizon
plot_df = reg_cmp.reset_index().pivot(index="horizon_min", columns="набор", values="r2")
plot_df.plot(kind="bar", figsize=(10, 4))
plt.title("Holdout R² for future |return|")
plt.ylabel("R²")
plt.tight_layout()
plt.show()
"""
)

md("## 4. Мини-модель по сделкам как признак для системы")

code(
    """
# Train a compact trade-only model that outputs risk/intensity score for each minute.
# This score can later be consumed by the main DL model as an extra channel.
score_feats = [
    "log_trade_count",
    "avg_trade_size",
    "max_trade_size",
    "imbalance",
    "imbalance_ma_15",
    "trade_count_z_15",
    "log_notional",
]
y_score = panel["abs_return"].shift(-1)
X_score = panel[score_feats]
mask = y_score.notna() & X_score.notna().all(axis=1)
X_score, y_score = X_score.loc[mask], y_score.loc[mask]
sp = int(len(y_score) * 0.8)

trade_scorer = HistGradientBoostingRegressor(
    max_depth=4,
    learning_rate=0.05,
    max_iter=250,
    random_state=42,
)
trade_scorer.fit(X_score.iloc[:sp], y_score.iloc[:sp])
score_hat = pd.Series(trade_scorer.predict(X_score), index=X_score.index, name="trade_risk_score")

hold_r2 = float(r2_score(y_score.iloc[sp:], score_hat.iloc[sp:]))
hold_corr = float(np.corrcoef(y_score.iloc[sp:], score_hat.iloc[sp:])[0, 1])
print(f"trade_risk_score holdout R²={hold_r2:.4f}, corr={hold_corr:.4f}")

# Does adding this score help a candle-only model?
candle_only = panel.loc[score_hat.index, candle_feats]
y_next = panel.loc[score_hat.index, "abs_return"].shift(-1)
mask2 = y_next.notna() & candle_only.notna().all(axis=1)
candle_only, y_next, score_aligned = candle_only.loc[mask2], y_next.loc[mask2], score_hat.loc[mask2]
sp2 = int(len(y_next) * 0.8)

rows = []
for name, X in {
    "candle": candle_only,
    "candle+trade_score": candle_only.assign(trade_risk_score=score_aligned),
    "trade_raw": panel.loc[y_next.index, score_feats],
}.items():
    m = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=200, random_state=42)
    m.fit(X.iloc[:sp2], y_next.iloc[:sp2])
    pred = m.predict(X.iloc[sp2:])
    rows.append(
        {
            "набор": name,
            "r2": float(r2_score(y_next.iloc[sp2:], pred)),
            "corr": float(np.corrcoef(y_next.iloc[sp2:], pred)[0, 1]),
        }
    )
score_cmp = pd.DataFrame(rows).set_index("набор")
display(score_cmp.style.format("{:.4f}"))

# Permutation importance of trade scorer inputs
idx = np.random.default_rng(42).choice(len(X_score.iloc[sp:]), size=min(8000, len(X_score.iloc[sp:])), replace=False)
imp = permutation_importance(
    trade_scorer,
    X_score.iloc[sp:].iloc[idx],
    y_score.iloc[sp:].iloc[idx],
    n_repeats=4,
    random_state=42,
    scoring="r2",
)
imp_s = pd.Series(imp.importances_mean, index=score_feats).sort_values(ascending=False)
display(imp_s.rename("permutation_importance").to_frame().style.format("{:.4f}"))
imp_s.sort_values().plot(kind="barh", figsize=(9, 4), color="#1d3557")
plt.title("What drives trade_risk_score")
plt.tight_layout()
plt.show()
"""
)

md("## 5. Сделки в triple-barrier постановке системы")

code(
    """
hour = candles[["open", "high", "low", "close", "volume"]].resample("1h").agg(
    {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
).dropna()
hour = add_market_features(hour, volatility_window=24)
labels = triple_barrier_labels(hour, horizon=24, take_profit_atr=2.0, stop_loss_atr=1.0)
hour = pd.concat([hour, labels], axis=1).dropna(subset=["label"])
hour["label"] = hour["label"].astype(int)

trade_1h = trade_1m.resample("1h").agg(
    {
        "trade_count": "sum",
        "trade_volume": "sum",
        "notional": "sum",
        "avg_trade_size": "mean",
        "max_trade_size": "max",
        "imbalance": "mean",
        "buy_volume_ratio": "mean",
        "log_trade_count": "mean",
    }
)
# hourly score from minute trade_risk_score
score_1h = score_hat.resample("1h").mean().rename("trade_risk_score_1h")
df = hour.join(trade_1h, how="inner").join(score_1h, how="left").dropna()

candle_cols = ["log_return", "range_pct", "log_volume", "volume_change", "volatility", "atr_pct"]
trade_cols = [
    "trade_count",
    "trade_volume",
    "avg_trade_size",
    "max_trade_size",
    "imbalance",
    "buy_volume_ratio",
    "trade_risk_score_1h",
]
candle_cols = [c for c in candle_cols if c in df.columns]
trade_cols = [c for c in trade_cols if c in df.columns]

y = df["label"]
sp = int(len(df) * 0.8)
majority = float(y.iloc[sp:].value_counts(normalize=True).max())
rows = []
for name, cols in {
    "candle": candle_cols,
    "trade": trade_cols,
    "both": candle_cols + trade_cols,
}.items():
    clf = HistGradientBoostingClassifier(max_depth=5, learning_rate=0.05, max_iter=250, random_state=42)
    clf.fit(df[cols].iloc[:sp], y.iloc[:sp])
    pred = clf.predict(df[cols].iloc[sp:])
    yt = y.iloc[sp:]
    rows.append(
        {
            "набор": name,
            "accuracy": float((pred == yt).mean()),
            "balanced_accuracy": float(balanced_accuracy_score(yt, pred)),
            "majority": majority,
            "share_pred_SHORT": float((pred == -1).mean()),
        }
    )
cls_cmp = pd.DataFrame(rows).set_index("набор")
display(cls_cmp.style.format("{:.4f}"))
display(df.groupby(df["label"].map({-1: "SHORT", 0: "NO TRADE", 1: "LONG"}))[trade_cols].mean().style.format("{:.4g}"))
"""
)

md(
    """## 6. Как лучше использовать сделки в системе

### Практический вывод EDA
1. Сырой поток `aggTrades` нужен для **офлайн-препроцессинга**, не как прямой вход DL.
2. Самое полезное из сделок — признаки **интенсивности и дисбаланса** на горизонте 1–15 минут (иногда до 60).
3. Сделки лучше помогают оценивать **риск/амплитуду** (`|return|`), чем знак `LONG/SHORT`.
4. Компактный `trade_risk_score` (маленькая модель только на trade-фичах) можно подавать в основную модель как готовый канал.
5. Для triple-barrier trade-канал полезен как дополнение к свечам, но один не решает задачу направления.

### Рекомендуемая схема в архитектуре
1. **Offline:** `aggTrades` → минутные агрегаты (+ опционально 5s/10s внутри минуты) → parquet feature store.
2. **Optional distill:** обучить `trade_risk_score` / trade-embedding на агрегатах.
3. **Online/DL input:**
   - candle tensors multi-TF;
   - trade aggregate tensors;
   - optional `trade_risk_score` channel.
4. **Heads:** direction (triple-barrier) + risk/quantile head (здесь trade особенно полезен) + Risk Engine.

### Что НЕ делать
- Не хранить 5 лет сырых тиков в training loop.
- Не ждать, что imbalance стабильно предскажет знак на часах.
- Не смешивать future barriers в trade-препроцессинг.

### Минимальный набор trade-фич для production v1
`log_trade_count`, `avg_trade_size`, `max_trade_size`, `imbalance`, `imbalance_ma_15`, `trade_count_z_15`, `log_notional`, `trade_risk_score`.
"""
)

nb.cells = cells
path = Path("notebooks/EDA_trades_usage.ipynb")
nbf.write(nb, path)
print(f"Wrote {path} cells={len(cells)}")
