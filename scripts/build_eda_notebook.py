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
    """# Чекпойнт 2. Разведочный анализ данных (EDA)

**Проект:** AutoML для временных рядов с использованием глубокого обучения  
**Домен:** финансовые временные ряды / прогнозирование криптовалют  
**Автор:** Курлянд Тимофей Александрович  
**Куратор:** Дмитрий Янышев

## Постановка задачи

Система должна на основе истории OHLCV прогнозировать поведение цены и формировать торговое решение:
`LONG` / `SHORT` / `NO TRADE`, а также уровни `TP`/`SL`.

Поэтому в EDA изучаются не только сырые свечи, но и:
- инженерные признаки без утечки будущего;
- целевая переменная triple-barrier;
- практическая применимость: комиссии, дисбаланс классов, разрывы биржи, аугментации.

Анализ выполнен одновременно по требованиям **ML-трека** и **DL-трека**.
"""
)

code(
    """
from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import display
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import classification_report, confusion_matrix
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.stattools import acf, adfuller, kpss

from automl_dl.features import add_market_features
from automl_dl.labels import triple_barrier_labels

warnings.simplefilter("ignore", InterpolationWarning)
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.figsize"] = (14, 6)
plt.rcParams["figure.dpi"] = 110
plt.rcParams["axes.titlesize"] = 13

PROJECT_ROOT = Path.cwd()
if not (PROJECT_ROOT / "data").exists():
    PROJECT_ROOT = PROJECT_ROOT.parent
DATA_ROOT = PROJECT_ROOT / "data" / "raw"
SYMBOLS = ["BTC-USDT", "ETH-USDT", "BNB-USDT", "SOL-USDT"]
DISPLAY = {symbol: symbol.replace("-", "/") for symbol in SYMBOLS}
LABEL_NAMES = {-1: "SHORT", 0: "NO TRADE", 1: "LONG"}
print(PROJECT_ROOT)
print(DATA_ROOT)
"""
)

md(
    """## 1. Загрузка данных и формирование рабочего датасета

Минутные свечи слишком детальны для всех графиков сразу, поэтому:
1. качество и стационарность проверяются на полном минутном ряде;
2. связи признаков с таргетом изучаются на `1h`-датасете с causal-признаками и triple-barrier разметкой;
3. для `pairplot` используется стратифицированная выборка, иначе диаграмма нечитаема.
"""
)

code(
    """
raw = {}
for symbol in SYMBOLS:
    frame = pd.read_parquet(DATA_ROOT / symbol / "1m.parquet").sort_index()
    frame.index = pd.to_datetime(frame.index, utc=True)
    frame["symbol"] = DISPLAY[symbol]
    raw[symbol] = frame

hourly = {}
datasets = []
for symbol, minute in raw.items():
    hour = pd.read_parquet(DATA_ROOT / symbol / "1h.parquet").sort_index()
    hour.index = pd.to_datetime(hour.index, utc=True)
    featured = add_market_features(hour, volatility_window=24)
    labels = triple_barrier_labels(
        featured,
        horizon=24,
        take_profit_atr=2.0,
        stop_loss_atr=1.0,
    )
    table = pd.concat([featured, labels], axis=1)
    table["symbol"] = DISPLAY[symbol]
    table["hour_utc"] = table.index.hour
    table["weekday"] = table.index.dayofweek
    table["month"] = table.index.month
    table["abs_return"] = table["log_return"].abs()
    table["target_name"] = table["label"].map(LABEL_NAMES)
    hourly[symbol] = hour
    datasets.append(table)

dataset = pd.concat(datasets).sort_index()
model_frame = dataset.dropna(
    subset=[
        "log_return",
        "range_pct",
        "body_pct",
        "log_volume",
        "volume_change",
        "volatility",
        "atr_pct",
        "label",
        "mfe",
        "mae",
    ]
).copy()
model_frame["label"] = model_frame["label"].astype(int)

print("Минутные ряды:")
for symbol, frame in raw.items():
    print(f"  {DISPLAY[symbol]}: {len(frame):,} | {frame.index.min()} → {frame.index.max()}")
print(f"\\nЧасовой размеченный датасет: {len(model_frame):,} строк")
display(model_frame["symbol"].value_counts().rename("rows").to_frame())
"""
)

md(
    """## 2. Основные статистики

Ниже `describe(include="all")` для рабочего ML-датасета. Категориальные признаки: `symbol`, `target_name`, календарные дискретизации. Вещественные: доходности, диапазон, объём, волатильность, экстремумы движения.
"""
)

code(
    """
feature_view = model_frame[
    [
        "symbol",
        "target_name",
        "hour_utc",
        "weekday",
        "month",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "log_return",
        "range_pct",
        "body_pct",
        "log_volume",
        "volume_change",
        "volatility",
        "atr_pct",
        "mfe",
        "mae",
        "exit_offset",
        "label",
    ]
].copy()

display(feature_view.describe(include="all").T)
print("\\nТипы признаков:")
display(feature_view.dtypes.rename("dtype").to_frame())
print("\\nЧисло уникальных значений категориальных признаков:")
display(
    feature_view[["symbol", "target_name", "hour_utc", "weekday", "month"]]
    .nunique()
    .rename("nunique")
    .to_frame()
)
"""
)

md("""## 3. Пропущенные значения

### 3.1. Сырые OHLCV
""")

code(
    """
missing_rows = []
for symbol, frame in raw.items():
    n = len(frame)
    for column in ["open", "high", "low", "close", "volume"]:
        n_missing = int(frame[column].isna().sum())
        missing_rows.append(
            {
                "пара": DISPLAY[symbol],
                "признак": column,
                "пропусков": n_missing,
                "доля": n_missing / n,
                "всего строк": n,
            }
        )
missing_raw = pd.DataFrame(missing_rows)
display(missing_raw.pivot(index="пара", columns="признак", values="пропусков"))
print("Максимальная доля пропусков в сырых OHLCV:", float(missing_raw["доля"].max()))
"""
)

md(
    """### 3.2. Инженерные признаки и таргет

Пропуски на старте ряда возникают из-за `diff()` и `rolling()` — это не ошибки источника, а следствие причинной инженерии признаков.
"""
)

code(
    """
engineered_columns = [
    "log_return",
    "range_pct",
    "body_pct",
    "log_volume",
    "volume_change",
    "volatility",
    "atr",
    "atr_pct",
    "label",
    "exit_offset",
    "mfe",
    "mae",
]
missing_engineered = []
for symbol in SYMBOLS:
    table = dataset.loc[dataset["symbol"] == DISPLAY[symbol]]
    n = len(table)
    for column in engineered_columns:
        n_missing = int(table[column].isna().sum())
        missing_engineered.append(
            {
                "пара": DISPLAY[symbol],
                "признак": column,
                "пропусков": n_missing,
                "доля": n_missing / n,
            }
        )
missing_eng = pd.DataFrame(missing_engineered)
display(missing_eng.pivot(index="признак", columns="пара", values="доля").style.format("{:.2%}"))

sparsity = model_frame.isna().mean().sort_values(ascending=False)
print("\\nРазреженность рабочего датасета после удаления warmup-пропусков:")
display(sparsity.rename("доля NaN").to_frame().style.format("{:.2%}"))
print("Средняя доля NaN по признакам рабочего датасета:", f"{sparsity.mean():.4%}")
"""
)

md(
    """**Гипотеза о пропусках.**

1. В сырых Binance OHLCV пропусков значений нет: биржа отдаёт заполненные свечи.
2. Разрывы временной сетки — это не `NaN`, а отсутствующие timestamps во время технических остановок.
3. `NaN` в признаках появляются только в начале ряда из-за лагов и rolling-окон.
4. `NaN` в `label/mfe/mae` появляются в хвосте ряда, где горизонт triple-barrier ещё не завершён.

**Обработка.**  
Warmup- и unfinished-horizon строки удаляются перед обучением. Биржевые разрывы не импутируются нулями или forward-fill цены: это исказило бы доходности. Вместо этого окна модели не должны пересекать разрыв.
"""
)

code(
    """
gap_rows = []
for symbol, frame in raw.items():
    diffs = frame.index.to_series().diff()
    missing = diffs.div(pd.Timedelta(minutes=1)).sub(1).clip(lower=0).fillna(0)
    gap_rows.append(
        {
            "пара": DISPLAY[symbol],
            "разрывов": int((missing > 0).sum()),
            "пропущено минут": int(missing.sum()),
            "макс. разрыв, мин": int(missing.max()),
            "доля пропущенного времени": float(missing.sum() / (len(frame) + missing.sum())),
        }
    )
gaps = pd.DataFrame(gap_rows).set_index("пара")
display(gaps.style.format({"доля пропущенного времени": "{:.4%}"}))
"""
)

md(
    """## 4. Ошибочные значения и логические инварианты

Для OHLCV проверяются инварианты свечи и допустимость цен/объёмов.
"""
)

code(
    """
error_rows = []
for symbol, frame in raw.items():
    bad_price = (frame[["open", "high", "low", "close"]] <= 0).any(axis=1)
    bad_ohlc = (
        (frame["high"] < frame[["open", "close", "low"]].max(axis=1))
        | (frame["low"] > frame[["open", "close", "high"]].min(axis=1))
        | (frame["high"] < frame["low"])
    )
    bad_volume = frame["volume"] < 0
    error_rows.append(
        {
            "пара": DISPLAY[symbol],
            "неположительные цены": int(bad_price.sum()),
            "нарушения OHLC": int(bad_ohlc.sum()),
            "отрицательный объём": int(bad_volume.sum()),
            "нулевой объём": int((frame["volume"] == 0).sum()),
        }
    )
errors = pd.DataFrame(error_rows).set_index("пара")
display(errors)

invalid_labels = sorted(set(model_frame["label"].unique()) - {-1, 0, 1})
print("Недопустимые классы таргета:", invalid_labels if invalid_labels else "нет")
assert errors[["неположительные цены", "нарушения OHLC", "отрицательный объём"]].to_numpy().sum() == 0
assert not invalid_labels
print("Критические логические ошибки не обнаружены.")
"""
)

md(
    """**Обработка ошибочных значений.**  
Критических ошибок нет. Нулевой объём оставляем: это осмысленное состояние «сделок не было». Недопустимых классов triple-barrier нет — целевая переменная строго трёхклассовая.
"""
)

md(
    """## 5. Выбросы

В финансовых рядах «выброс» часто является информативным событием: ликвидация, новость, каскад стопов. Поэтому цель не удалить все экстремумы, а понять их природу.
"""
)

code(
    """
def iqr_bounds(series: pd.Series, factor: float = 5.0):
    q1, q3 = series.quantile([0.25, 0.75])
    iqr = q3 - q1
    return q1 - factor * iqr, q3 + factor * iqr

outlier_rows = []
for column in ["log_return", "range_pct", "volume", "volatility", "mfe", "mae"]:
    series = model_frame[column].dropna()
    low, high = iqr_bounds(series)
    mask = (series < low) | (series > high)
    outlier_rows.append(
        {
            "признак": column,
            "нижняя граница": low,
            "верхняя граница": high,
            "число выбросов": int(mask.sum()),
            "доля": float(mask.mean()),
            "min": float(series.min()),
            "max": float(series.max()),
        }
    )
outliers = pd.DataFrame(outlier_rows).set_index("признак")
display(
    outliers.style.format(
        {
            "нижняя граница": "{:.6f}",
            "верхняя граница": "{:.6f}",
            "доля": "{:.2%}",
            "min": "{:.6f}",
            "max": "{:.6f}",
        }
    )
)

fig, axes = plt.subplots(2, 3, figsize=(16, 8))
for axis, column in zip(
    axes.flat,
    ["log_return", "range_pct", "volume", "volatility", "mfe", "mae"],
    strict=True,
):
    sns.boxplot(data=model_frame, x="symbol", y=column, ax=axis, showfliers=False)
    axis.set_title(column)
    axis.tick_params(axis="x", rotation=20)
plt.tight_layout()
plt.show()

extreme = model_frame.loc[
    model_frame["log_return"].abs() > model_frame["log_return"].abs().quantile(0.999),
    ["symbol", "close", "log_return", "volume", "volatility", "target_name"],
].sort_values("log_return")
print("Примеры 0.1% самых экстремальных часовых доходностей:")
display(extreme.head(10))
display(extreme.tail(10))
"""
)

md(
    """**Обработка выбросов.**  
Удалять хвостовые доходности нельзя: именно они определяют риск стратегии и калибровку `TP/SL`. Практическая обработка:
- для обучения использовать robust/quantile loss;
- клиппинг признаков объёма/диапазона допустим только во входных фичах, не в таргете;
- экстремальные эпизоды сохраняются в отдельном stress-test наборе.
"""
)

md("""## 6. Поведение признаков по отдельности""")

code(
    """
numeric_features = [
    "log_return",
    "range_pct",
    "body_pct",
    "log_volume",
    "volume_change",
    "volatility",
    "atr_pct",
]
fig, axes = plt.subplots(3, 3, figsize=(16, 12))
plot_columns = numeric_features + ["mfe", "mae"]
for axis, column in zip(axes.flat, plot_columns, strict=False):
    for symbol, color in zip(SYMBOLS, sns.color_palette("tab10", len(SYMBOLS)), strict=True):
        series = model_frame.loc[model_frame["symbol"] == DISPLAY[symbol], column].dropna()
        lower, upper = series.quantile([0.005, 0.995])
        sns.kdeplot(series.clip(lower, upper), ax=axis, label=DISPLAY[symbol], color=color)
    axis.set_title(column)
axes.flat[-1].axis("off")
axes.flat[0].legend(fontsize=8)
plt.tight_layout()
plt.show()
"""
)

code(
    """
daily_close = pd.concat(
    {DISPLAY[symbol]: hourly[symbol]["close"].resample("1D").last() for symbol in SYMBOLS},
    axis=1,
).dropna()
normalized = daily_close / daily_close.iloc[0]
normalized.plot(figsize=(15, 6), linewidth=1.5)
plt.title("Нормированная дневная цена закрытия")
plt.ylabel("Индекс цены")
plt.xlabel("Дата")
plt.tight_layout()
plt.show()
display(
    (daily_close.iloc[-1] / daily_close.iloc[0] - 1)
    .rename("изменение за период")
    .to_frame()
    .style.format("{:.2%}")
)
"""
)

md("""## 7. Целевая переменная, баланс классов и связь признаков с таргетом""")

code(
    """
balance = (
    model_frame.groupby(["symbol", "target_name"]).size().rename("count").reset_index()
)
balance["share"] = balance.groupby("symbol")["count"].transform(lambda values: values / values.sum())
display(balance.pivot(index="symbol", columns="target_name", values="share").style.format("{:.2%}"))

fig, axes = plt.subplots(1, 2, figsize=(16, 5))
sns.countplot(
    data=model_frame,
    x="target_name",
    hue="symbol",
    ax=axes[0],
    order=["SHORT", "NO TRADE", "LONG"],
)
axes[0].set_title("Баланс классов triple-barrier")
sns.heatmap(
    balance.pivot(index="symbol", columns="target_name", values="share")[
        ["SHORT", "NO TRADE", "LONG"]
    ],
    annot=True,
    fmt=".2%",
    cmap="Blues",
    ax=axes[1],
)
axes[1].set_title("Доля классов по активам")
plt.tight_layout()
plt.show()
"""
)

code(
    """
target_means = model_frame.groupby("target_name")[numeric_features + ["mfe", "mae", "exit_offset"]].mean()
display(target_means.style.background_gradient(cmap="vlag", axis=0).format("{:.5f}"))

fig, axes = plt.subplots(2, 3, figsize=(16, 8))
for axis, column in zip(
    axes.flat,
    ["log_return", "volatility", "range_pct", "log_volume", "mfe", "mae"],
    strict=True,
):
    sns.boxplot(
        data=model_frame,
        x="target_name",
        y=column,
        order=["SHORT", "NO TRADE", "LONG"],
        showfliers=False,
        ax=axis,
    )
    axis.set_title(f"{column} vs target")
plt.tight_layout()
plt.show()
"""
)

md("""## 8. Попарные корреляции и pairplot""")

code(
    """
corr_features = numeric_features + ["mfe", "mae", "label"]
corr = model_frame[corr_features].corr()
plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", center=0, vmin=-1, vmax=1)
plt.title("Корреляции признаков и таргета (label: -1/0/1)")
plt.tight_layout()
plt.show()

target_corr = corr["label"].drop("label").sort_values(key=np.abs, ascending=False)
display(target_corr.rename("corr_with_label").to_frame().style.format("{:+.4f}"))
"""
)

code(
    """
pair_cols = ["log_return", "range_pct", "log_volume", "volatility", "atr_pct", "label"]
pair_sample = (
    model_frame[pair_cols + ["target_name"]]
    .groupby("label", group_keys=False)
    .apply(lambda group: group.sample(n=min(len(group), 800), random_state=42))
)
sns.pairplot(
    pair_sample,
    vars=["log_return", "range_pct", "log_volume", "volatility", "atr_pct"],
    hue="target_name",
    corner=True,
    plot_kws={"alpha": 0.35, "s": 12},
    diag_kind="kde",
)
plt.suptitle("Pairplot ключевых признаков (стратифицированная выборка)", y=1.02)
plt.show()
"""
)

md("""## 9. Сводные таблицы и доменные визуализации""")

code(
    """
hour_pivot = model_frame.pivot_table(
    index="hour_utc",
    columns="target_name",
    values="label",
    aggfunc="count",
    fill_value=0,
)
hour_share = hour_pivot.div(hour_pivot.sum(axis=1), axis=0)
display(hour_share.style.format("{:.2%}"))
hour_share[["SHORT", "NO TRADE", "LONG"]].plot(kind="bar", stacked=True, figsize=(15, 5))
plt.title("Распределение классов по часу UTC")
plt.ylabel("Доля")
plt.xlabel("Час UTC")
plt.tight_layout()
plt.show()
"""
)

code(
    """
vol_bins = pd.qcut(model_frame["volatility"], q=5, duplicates="drop")
vol_pivot = model_frame.assign(vol_bin=vol_bins).pivot_table(
    index="vol_bin",
    columns="target_name",
    values="mfe",
    aggfunc="mean",
)
display(vol_pivot.style.format("{:.4f}"))

symbol_corr = model_frame.pivot_table(
    index=model_frame.index, columns="symbol", values="log_return"
).corr()
plt.figure(figsize=(7, 5))
sns.heatmap(symbol_corr, annot=True, fmt=".3f", cmap="vlag", center=0, vmin=-1, vmax=1)
plt.title("Корреляция часовых log-return между активами")
plt.tight_layout()
plt.show()
"""
)

code(
    """
btc = raw["BTC-USDT"].copy()
btc["log_return"] = np.log(btc["close"]).diff()
sample = btc["log_return"].dropna().iloc[-500_000:]
fig, axes = plt.subplots(1, 2, figsize=(16, 4))
plot_acf(sample, lags=120, zero=False, fft=True, ax=axes[0])
axes[0].set_title("BTC 1m ACF log-return")
plot_acf(sample.abs(), lags=120, zero=False, fft=True, ax=axes[1])
axes[1].set_title("BTC 1m ACF |log-return|")
plt.tight_layout()
plt.show()
values = acf(sample.abs(), nlags=20, fft=True)[1:]
print("ACF |return| на лагах 1..5:", np.round(values[:5], 3))
"""
)

md("""## 10. Стационарность: log(price) vs log-return""")

code(
    """
def stationarity_tests(series: pd.Series, max_observations: int = 400_000) -> dict:
    clean = series.dropna()
    step = max(1, int(np.ceil(len(clean) / max_observations)))
    sample = clean.iloc[::step]
    adf_result = adfuller(sample, maxlag=30, regression="c", autolag=None, result_object=False)
    kpss_result = kpss(sample, regression="c", nlags="auto", result_object=False)
    adf_stat = adf_result[1] < 0.05
    kpss_stat = kpss_result[1] >= 0.05
    if adf_stat and kpss_stat:
        conclusion = "стационарен"
    elif not adf_stat and not kpss_stat:
        conclusion = "нестационарен"
    else:
        conclusion = "тесты расходятся"
    return {
        "n": len(sample),
        "шаг": step,
        "ADF p": adf_result[1],
        "KPSS p": kpss_result[1],
        "вывод": conclusion,
    }

rows = []
for symbol, frame in raw.items():
    log_price = np.log(frame["close"])
    log_ret = log_price.diff()
    for name, series in {"log(price)": log_price, "log-return": log_ret}.items():
        rows.append({"пара": DISPLAY[symbol], "ряд": name, **stationarity_tests(series)})
stationarity = pd.DataFrame(rows).set_index(["пара", "ряд"])
display(stationarity.style.format({"ADF p": "{:.4g}", "KPSS p": "{:.4g}"}))
"""
)

md(
    """## 11. Baseline-модель и интерпретация признаков

Берём простую модель: `HistGradientBoostingClassifier` на часовых признаках. Это бейзлайн для сравнения в течение года, а не финальная DL-архитектура.
"""
)

code(
    """
feature_cols = [
    "log_return",
    "range_pct",
    "body_pct",
    "log_volume",
    "volume_change",
    "volatility",
    "atr_pct",
    "hour_utc",
    "weekday",
]
X = model_frame[feature_cols]
y = model_frame["label"]

# Temporal split: no shuffle, last 20% as holdout
split = int(len(model_frame) * 0.8)
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

baseline = HistGradientBoostingClassifier(
    max_depth=6,
    learning_rate=0.05,
    max_iter=200,
    random_state=42,
)
baseline.fit(X_train, y_train)
pred = baseline.predict(X_test)

print("Размер train/test:", len(X_train), len(X_test))
print(
    classification_report(
        y_test,
        pred,
        target_names=["SHORT", "NO TRADE", "LONG"],
        digits=3,
    )
)
cm = confusion_matrix(y_test, pred, labels=[-1, 0, 1])
cm_df = pd.DataFrame(
    cm,
    index=["true_SHORT", "true_FLAT", "true_LONG"],
    columns=["pred_SHORT", "pred_FLAT", "pred_LONG"],
)
display(cm_df)

baseline_accuracy = float((pred == y_test).mean())
majority = float(y_test.value_counts(normalize=True).max())
print(f"Baseline accuracy: {baseline_accuracy:.4f}")
print(f"Majority-class accuracy: {majority:.4f}")
"""
)

code(
    """
rng = np.random.default_rng(42)
idx = rng.choice(len(X_test), size=min(5000, len(X_test)), replace=False)
result = permutation_importance(
    baseline,
    X_test.iloc[idx],
    y_test.iloc[idx],
    n_repeats=5,
    random_state=42,
    scoring="balanced_accuracy",
)
importance = pd.Series(result.importances_mean, index=feature_cols).sort_values(ascending=False)
display(importance.rename("permutation_importance").to_frame().style.format("{:.4f}"))
importance.sort_values().plot(kind="barh", figsize=(10, 5))
plt.title("Permutation importance baseline-модели")
plt.tight_layout()
plt.show()
"""
)

md("""## 12. Аугментации данных для временных рядов""")

code(
    """
augmentation_review = pd.DataFrame(
    [
        {
            "метод": "Jitter / Gaussian noise",
            "описание": "Добавление шума к цене или доходности",
            "подходит?": "Осторожно",
            "комментарий": "Можно для признаков, но легко искажает микроструктуру и ATR-барьеры",
        },
        {
            "метод": "Window slicing",
            "описание": "Сдвиг начала/конца окна истории",
            "подходит?": "Да",
            "комментарий": "Естественная аугментация для sequence-моделей без утечки будущего",
        },
        {
            "метод": "Magnitude scaling",
            "описание": "Масштабирование амплитуды ряда",
            "подходит?": "Частично",
            "комментарий": "Полезно для устойчивости к режимам волатильности; лучше применять к доходностям",
        },
        {
            "метод": "Time warping",
            "описание": "Нелинейное растяжение времени",
            "подходит?": "Скорее нет",
            "комментарий": "Ломает календарные эффекты, время удержания и интерпретацию TP/SL",
        },
        {
            "метод": "Mixup между активами",
            "описание": "Линейная смесь окон BTC/ETH/...",
            "подходит?": "Скорее нет",
            "комментарий": "Создаёт несуществующие рыночные траектории и ломает кросс-активную интерпретацию",
        },
        {
            "метод": "Bootstrap рыночных режимов",
            "описание": "Оверсэмплинг кризисных/трендовых эпизодов",
            "подходит?": "Да",
            "комментарий": "Помогает бороться с дисбалансом классов и редкостью экстремумов",
        },
        {
            "метод": "Random crop мультитаймфрейма",
            "описание": "Случайный выбор длины контекста на каждом TF",
            "подходит?": "Да",
            "комментарий": "Хорошо стыкуется с AutoML-поиском длины окна",
        },
    ]
).set_index("метод")
display(augmentation_review)
"""
)

md("""## 13. Практическая применимость задачи""")

code(
    """
fee = 0.001
slippage = 0.0002
round_trip = 2 * (fee + slippage)
print(f"Оценка круглых издержек: {round_trip:.2%}")

median_abs = model_frame["log_return"].abs().median()
p90_abs = model_frame["log_return"].abs().quantile(0.90)
print(f"Median |hourly return|: {median_abs:.4%}")
print(f"P90 |hourly return|: {p90_abs:.4%}")
print(
    "Вывод: стратегия обязана отбирать только sufficiently large expected moves; "
    "иначе комиссии съедают edge."
)

holdout = model_frame.iloc[split:].copy()
holdout["pred"] = pred
print("Доля торговых сигналов baseline на holdout:", float((holdout["pred"] != 0).mean()))
print("Доля NO TRADE у baseline на holdout:", float((holdout["pred"] == 0).mean()))
"""
)

md(
    """## 14. Развёрнутые выводы и план использования результатов EDA

### Качество данных
1. Сырой минутный датасет с 2021-01-01 содержит более 3 млн свечей на каждую пару.
2. Значений `NaN` в OHLCV нет; «разреженность» проявляется как редкие разрывы timestamps во время остановок Binance.
3. Эти разрывы нельзя заполнять искусственно: они должны разрывать обучающие окна.
4. Логические инварианты OHLC соблюдены, недопустимых классов таргета нет.

### Распределения и стационарность
5. Цены и `log(price)` нестационарны / содержат структурные сдвиги; моделировать нужно `log-return` и производные.
6. Доходности имеют тяжёлые хвосты и кластеризацию волатильности: MSE как единственная метрика неадекватна.
7. Выбросы — часть рыночного риска, а не мусор для удаления.

### Таргет и практическая постановка
8. Triple-barrier даёт осмысленную трёхклассовую задачу `SHORT/NO TRADE/LONG`, где `NO TRADE` — полноценный класс.
9. Баланс классов зависит от барьеров ATR; это гиперпараметр AutoML, а не фиксированная константа.
10. Из-за комиссий модель должна чаще выбирать `NO TRADE`, чем пытаться торговать каждый час.

### Признаки и взаимосвязи
11. `range_pct`, `volatility`, `atr_pct` и частично объём описывают близкий риск-фактор и избыточны.
12. Линейная корреляция признаков с самим `label` умеренная: задача нелинейная.
13. Между активами есть общий рыночный фактор; глобальная модель на всех тикерах оправдана.
14. Час UTC связан с активностью рынка и должен входить в признаки.

### Baseline
15. Простой `HistGradientBoosting` фиксирует стартовое качество на временном holdout.
16. Permutation importance показывает, какие признаки реально используются моделью; это ориентир для AutoML feature selection.
17. Все последующие DL/foundation-модели будут сравниваться с этим бейзлайном на той же walk-forward схеме.

### Аугментации
18. Подходят window slicing, regime bootstrap и вариация длины контекста.
19. Не подходят time warping и mixup между активами.
20. Аугментации нельзя применять так, чтобы будущие барьеры `TP/SL` протекали в прошлое.

### Как это будет использовано дальше
- Target: стационарные доходности + triple-barrier + квантили/`MFE`/`MAE` для `TP/SL`.
- Features: доходности, диапазон, объём, ATR/волатильность, час/день недели, рыночный контекст BTC.
- Validation: purged walk-forward с разрывом окон на exchange downtime.
- Models: LightGBM/HGB baseline → PatchTST/мультитаймфреймная DL → сравнение с Chronos/Kronos/TTM.
- Objective: не только accuracy, а economically adjusted metrics после комиссий и просадки.
"""
)

nb.cells = cells
path = Path("notebooks/EDA.ipynb")
path.parent.mkdir(exist_ok=True)
nbf.write(nb, path)
print(f"Wrote {path} cells={len(cells)}")
