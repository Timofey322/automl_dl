"""Assemble notebooks/PatchTST.ipynb from reports/patchtst."""

from __future__ import annotations

import json
from pathlib import Path


def md(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "source": source.splitlines(keepends=True),
        "outputs": [],
    }


cells: list[dict] = []

cells.append(
    md("""# PatchTST: отдельный подбор и проверка на тесте

В общем сравнении архитектур PatchTST был лучшим на валидации и нулевым на тесте.
Здесь я подбирал уже только его. Окно доходит до 336 часов. Кроме длины патча и числа
голов поиск двигает перекрытие патчей, RevIN, независимые каналы, ширину блока,
тип головы и функцию активации.

Попыток 48. Первая повторяет PatchTST из общего сравнения. Критерий прежний:
R² против прогноза «цена не изменится» на валидационных 180 днях. Тестовый год
в выборе не участвует. Выбранную схему я обучил заново с тремя сидами и усреднил прогнозы.

Задача та же, что в `notebooks/DL_next3.ipynb`: часовые BTC, ETH, BNB и SOL, одна модель,
доходность до t+1, t+2 и t+3, делённая на текущую волатильность. Код прогона:
`scripts/patchtst_tune.py`. Цифры лежат в `reports/patchtst/`, ноутбук считается без GPU.
""")
)

cells.append(
    code("""from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ROOT = Path.cwd() if (Path.cwd() / "reports").exists() else Path.cwd().parent
R = ROOT / "reports" / "patchtst"
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3

frame = pd.read_parquet(R / "test_frame.parquet")
frame["time"] = pd.to_datetime(frame["time"], utc=True).dt.tz_convert("UTC").dt.tz_localize(None)
trials = pd.read_csv(R / "trials.csv")
history = pd.read_csv(R / "history.csv")
metrics = pd.read_csv(R / "metrics.csv")
config = json.loads((R / "config.json").read_text(encoding="utf-8"))["config"]
boot = json.loads((R / "bootstrap.json").read_text(encoding="utf-8"))

def r2(pred, actual):
    return 1 - ((pred - actual) ** 2).sum() / (actual ** 2).sum()

def pct(series):
    return (series * 100).round(3)
""")
)

cells.append(md("""## Что выбрал поиск
"""))

cells.append(
    code("""fig, ax = plt.subplots(figsize=(10, 3.6))
ax.plot(trials["trial"], trials["val_r2_rw"] * 100, ".", color="0.65", label="попытка")
ax.plot(trials["trial"], trials["val_r2_rw"].cummax() * 100, color="C0",
        label="лучший на этот момент")
best_i = trials["val_r2_rw"].idxmax()
ax.scatter(trials.loc[best_i, "trial"], trials.loc[best_i, "val_r2_rw"] * 100,
           color="C3", zorder=3, label="выбранная")
ax.axhline(0, color="k", lw=0.8)
ax.set(xlabel="попытка", ylabel="R² на валидации, %", title="Подбор PatchTST, 48 попыток")
ax.legend()
plt.tight_layout()
plt.show()
print(f"попыток {len(trials)}, минуты {trials['seconds'].sum() / 60:.0f}, "
      f"доля с R² > 0: {(trials['val_r2_rw'] > 0).mean():.0%}")
print(f"медиана {trials['val_r2_rw'].median() * 100:+.3f}%, "
      f"лучший {trials['val_r2_rw'].max() * 100:+.3f}%")
""")
)

cells.append(
    code("""keys = ["window", "patch", "stride", "inputs", "revin", "channel_independent",
        "layers", "hidden", "heads", "ff_mult", "head", "activation", "loss",
        "dropout", "lr", "batch"]
show = trials.nlargest(5, "val_r2_rw")[["trial", "val_r2_rw", "epoch", "n_params", *keys]]
show = show.copy()
show["val_r2_rw"] = pct(show["val_r2_rw"])
show.round(4)
""")
)

cells.append(
    code("""knobs = ["inputs", "channel_independent", "revin", "head",
        "window", "activation", "loss"]
for knob in knobs:
    med = (trials.groupby(knob)["val_r2_rw"].median() * 100).round(3)
    print(knob)
    print(med.to_string())
    print()
""")
)

cells.append(
    md("""Лучшая попытка набрала на валидации +0.088%. Это один сид, тот же протокол,
что и в общем поиске. Там лучшая одиночная попытка PatchTST была +0.091%. Новый поиск
этот уровень не поднял.

Схема победителя: окно 336 часов, патч 16 часов с шагом 8, на входе своя доходность,
уровень волатильности и час суток. Два слоя шириной 128, 8 голов, токены усредняются.
Функция потерь Huber, dropout 0.16, 411 тысяч параметров. RevIN выключен, каналы
смешаны в одном токене.

Пять лучших попыток попали в эту же схему. У них одно окно, один патч и одни входы.
Отличаются скорость обучения, dropout и число слоёв (1 или 2). Поиск перестал ходить
по архитектурам и крутился вокруг одного угла.

По медиане попыток видно, чему поиск не доверял. Развёрнутая голова хуже усреднения
токенов (медиана −0.79% против −0.03%). RevIN хуже входа без него (−0.41% против −0.04%).
Независимые каналы хуже смешанных. Окно в 48 часов хуже окна в 336. Это описание поиска.
Отдельным экспериментом я эти факторы не проверял. Проверка ниже одна: тест победителя.
""")
)

cells.append(md("""## Обучение, валидация и тест
"""))

cells.append(
    code("""cols = ["split", "seed", "r2_rw_mean", "r2_rw_t1", "r2_rw_t2", "r2_rw_t3",
        "dir_acc_t1", "dir_acc_t3", "dm_p_t1", "dm_p_t3"]
view = metrics[cols].copy()
for c in cols[2:8]:
    view[c] = pct(view[c])
view.round(3)
""")
)

cells.append(
    code("""fig, ax = plt.subplots(figsize=(8, 3.6))
for seed, g in history.groupby("seed"):
    ax.plot(g["epoch"], g["train_r2"] * 100, ls="--", label=f"обучение, сид {seed}")
    ax.plot(g["epoch"], g["val_r2"] * 100, label=f"валидация, сид {seed}")
ax.axhline(0, color="k", lw=0.8)
ax.set(xlabel="эпоха", ylabel="R², %", title="Кривые трёх финальных сидов")
ax.legend(ncol=2, fontsize=8)
plt.tight_layout()
plt.show()
""")
)

cells.append(
    code("""old = pd.read_csv(ROOT / "reports" / "next3_dl" / "tuned_models.csv")
old = old[old["arch"] == "patchtst"].iloc[0]
old_ci = pd.read_csv(ROOT / "reports" / "next3_dl" / "bootstrap_ci.csv")
old_ci = old_ci[old_ci["arch"] == "patchtst"].iloc[0]
new = metrics[(metrics["split"] == "test") & (metrics["seed"] == "mean")].iloc[0]
rows = pd.DataFrame([
    {"модель": "прошлый PatchTST, 3 сида",
     "валидация %": old["val_r2_rw"] * 100,
     "тест %": old["test_r2_rw_mean"] * 100,
     "интервал теста %": f"{old_ci['ci_low'] * 100:+.2f} … {old_ci['ci_high'] * 100:+.2f}"},
    {"модель": "этот подбор, 3 сида",
     "валидация %": metrics[(metrics.split == "val") & (metrics.seed == "mean")]
         .iloc[0].r2_rw_mean * 100,
     "тест %": new["r2_rw_mean"] * 100,
     "интервал теста %": f"{boot['ci_low'] * 100:+.2f} … {boot['ci_high'] * 100:+.2f}"},
])
rows.round(3)
""")
)

cells.append(
    md("""Среднее трёх сидов: на обучении R² +0.081%, на валидации +0.066%, на тесте −0.089%.
По шагам на тесте это −0.045%, −0.134% и −0.088%. Направление 50.0% на первом часе
и 50.2% на третьем.

Каждый сид на тесте ниже нуля: −0.165%, −0.087%, −0.119%. Усреднение сидов минус не убрало.

Тест Диболда–Мариано сравнивает квадратичную ошибку с наивным прогнозом.
p = 0.016 на первом часе и p = 0.0001 на третьем. Ошибка больше, чем у «цена не изменится».
Бутстреп по неделям для общего R² даёт интервал от −0.19% до +0.000%.
Верхняя граница этого интервала равна нулю.

Кривые короткие. Лучшая эпоха у сидов 5, 3 и 3. Если учить дальше, R² на пробных
часах обучения доходит до +0.47%, а валидация уходит ниже нуля. Ранняя остановка
оставляет эпоху, где валидация ещё около нуля. На полной обучающей выборке в этой
точке R² равен +0.08%. Крупной закономерности сеть не нашла.

Прошлый PatchTST после общего подбора имел на тесте −0.004% и интервал от −0.10% до +0.10%.
Отдельный подбор его не улучшил. На валидации среднее трёх сидов даже ниже, чем было:
+0.066% против +0.165%.
""")
)

cells.append(md("""## Как выглядит прогноз

Беру BTC за последние 21 день теста. Верхняя панель: цена и прогноз цены на следующий час.
Средняя панель: фактическая доходность этого часа. Нижняя: прогноз той же доходности
на своей шкале.
"""))

cells.append(
    code("""btc = frame[frame["asset"] == "BTC"].sort_values("time")
win = btc.tail(24 * 21)
pred_price = win["close"] * np.exp(win["p1"] * win["vol"])
actual_ret = win["y1"] * win["vol"] * 100
pred_ret = win["p1"] * win["vol"] * 100
gap = (np.exp(btc["p1"] * btc["vol"]) - 1).abs() * 100

fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
axes[0].plot(win["time"], win["close"], label="цена", color="C0")
axes[0].plot(win["time"] + pd.Timedelta(hours=1), pred_price,
             ls="--", color="C3", label="прогноз на следующий час")
axes[0].set_ylabel("USDT")
axes[0].legend(loc="upper right")
axes[0].set_title("BTC, последние 21 день теста")
axes[1].plot(win["time"], actual_ret, color="C0", lw=0.8)
axes[1].axhline(0, color="k", lw=0.6)
axes[1].set_ylabel("факт, % за час")
axes[2].plot(win["time"], pred_ret, color="C3", lw=0.8)
axes[2].axhline(0, color="k", lw=0.6)
axes[2].set_ylabel("прогноз, % за час")
axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
plt.tight_layout()
plt.show()
print(f"макс. зазор прогноза с последней ценой за весь тест: {gap.max():.3f}%")
print(f"ст. откл. факта {actual_ret.std():.3f}%, прогноза {pred_ret.std():.4f}%")
print(f"по всему тесту, в единицах волатильности: "
      f"факт {frame['y1'].std():.3f}, прогноз {frame['p1'].std():.4f}, "
      f"отношение {frame['y1'].std() / frame['p1'].std():.0f}")
""")
)

cells.append(
    code("""origins = btc.reset_index(drop=True)
picks = [int(x) for x in np.linspace(300, len(origins) - 300, 6)]
fig, axes = plt.subplots(2, 3, figsize=(11, 5.5), sharex=True)
for ax, i in zip(axes.ravel(), picks):
    row = origins.iloc[i]
    vol = row["vol"] * 100
    hours = [0, 1, 2, 3]
    actual = [0, row["y1"] * vol, row["y2"] * vol, row["y3"] * vol]
    pred = [0, row["p1"] * vol, row["p2"] * vol, row["p3"] * vol]
    ax.plot(hours, actual, marker="o", label="факт")
    ax.plot(hours, pred, marker="s", label="прогноз")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_title(str(row["time"])[:13])
    ax.set_xticks(hours)
axes[0, 0].legend(fontsize=8)
axes[1, 0].set_xlabel("час вперёд")
fig.suptitle("Шесть дат теста, BTC: путь на три часа, %", y=1.02)
plt.tight_layout()
plt.show()
""")
)

cells.append(
    md("""На верхней панели линии цены совпадают. За весь тестовый год прогноз ни разу
не отошёл от последней цены больше чем на 0.04%. На графике цены модель выглядит так,
будто попадает в каждую точку. Это следствие того, что предсказанное изменение почти нулевое.

В единицах волатильности стандартное отклонение прогноза 0.017, а у факта 1.04.
Прогноз в 59 раз меньше движения. Средняя панель это и показывает: час за часом
цена ходит на десятые доли процента, а прогноз на нижней панели живёт в сотых и в тех же
процентах прижат к нулю.

Шесть путей на три часа вперёд устроены так же. Фактический путь уходит вверх или вниз.
Предсказанный остаётся у нуля. Модель не рисует ни продолжения, ни отката. Она рисует
«ничего не произойдёт».
""")
)

cells.append(md("""## Разрезы тестового года
"""))

cells.append(
    code("""def pooled_r2(g):
    pred = g[["p1", "p2", "p3"]].to_numpy()
    actual = g[["y1", "y2", "y3"]].to_numpy()
    return r2(pred, actual)

by_asset = frame.groupby("asset").apply(pooled_r2).rename("r2")
print((by_asset * 100).round(3).to_string())

frame = frame.copy()
frame["month"] = frame["time"].dt.to_period("M").astype(str)
by_month = frame.groupby("month").apply(pooled_r2)

order = frame.sort_values(["time", "asset"])
advantage = (order[["y1", "y2", "y3"]].to_numpy() ** 2
             - (order[["p1", "p2", "p3"]].to_numpy() - order[["y1", "y2", "y3"]].to_numpy()) ** 2)
base_err = (order[["y1", "y2", "y3"]].to_numpy() ** 2).sum(axis=1)
order = order.assign(adv=advantage.sum(axis=1), base=base_err)
daily = order.groupby(order["time"].dt.floor("D"))[["adv", "base"]].sum().cumsum()
skill = daily["adv"] / daily["base"] * 100

fig, ax = plt.subplots(figsize=(10, 3.6))
ax.plot(skill.index, skill.values, color="C0")
ax.axhline(0, color="k", lw=0.8)
ax.set(ylabel="накопленный R², %", title="Тестовый год, все активы и все три шага")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
plt.tight_layout()
plt.show()
""")
)

cells.append(
    code("""fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))

months = by_month * 100
axes[0].bar(range(len(months)), months.values, color="C0")
axes[0].axhline(0, color="k", lw=0.8)
axes[0].set_xticks(range(len(months)))
axes[0].set_xticklabels([m[2:] for m in months.index], rotation=90, fontsize=7)
axes[0].set_title("R² по месяцам, %")

hour_rows = []
for hour, g in frame.groupby(frame["time"].dt.hour):
    hour_rows.append((hour, r2(g["p1"], g["y1"]) * 100, len(g)))
hour_df = pd.DataFrame(hour_rows, columns=["hour", "r2", "n"])
se = boot["se"] * 100 * np.sqrt(len(frame) / hour_df["n"].mean())
axes[1].bar(hour_df["hour"], hour_df["r2"], color="C0")
axes[1].axhline(0, color="k", lw=0.8)
axes[1].axhline(2 * se, color="0.4", ls="--", lw=0.8)
axes[1].axhline(-2 * se, color="0.4", ls="--", lw=0.8)
axes[1].set_title("R² первого часа по часу суток, %")
axes[1].set_xlabel("час UTC")

frame["decile"] = pd.qcut(frame["p1"], 10, labels=False, duplicates="drop")
cal = frame.groupby("decile")[["p1", "y1"]].mean()
axes[2].plot(cal["p1"], cal["y1"], marker="o")
lim = np.max(np.abs(cal.to_numpy())) * 1.2
axes[2].plot([-lim, lim], [-lim, lim], color="k", lw=0.7, ls="--")
axes[2].axhline(0, color="0.5", lw=0.5)
axes[2].axvline(0, color="0.5", lw=0.5)
axes[2].set(xlabel="средний прогноз", ylabel="средний факт", title="Децили прогноза на час")
plt.tight_layout()
plt.show()
print(f"полоса ±2 se на часовом графике: ±{2 * se:.2f}%")
print(cal.round(4).to_string())
""")
)

cells.append(
    code("""labels = ["тихий", "ниже среднего", "выше среднего", "бурный"]
frame["vol_q"] = pd.qcut(frame["vol"], 4, labels=labels)
vol_r2 = frame.groupby("vol_q", observed=True).apply(pooled_r2)
print((vol_r2 * 100).round(3).to_string())
signed = np.sign(frame["p1"]) * frame["y1"] * frame["vol"] * 1e4
print(f"покупка по знаку прогноза: {signed.mean():+.3f} bp/час, "
      f"погрешность {signed.std() / np.sqrt(len(signed)):.3f} bp")
""")
)

cells.append(
    md("""По активам разницы нет. R² от −0.081% у ETH до −0.105% у BNB.
В первые дни накопленный R² прыгает: точек ещё мало. Дальше линия лежит около −0.1%
и к концу года там и остаётся. Отрезка, где модель стабильно в плюсе, нет.

По месяцам значения лежат от −0.47% до +0.21%. В месяце примерно в двенадцать раз
меньше точек, чем в годе, и такой разброс для шума нормален. По часу суток пунктир
это грубая полоса ±2 стандартные ошибки, около ±0.48%. Час 9 UTC самый высокий,
+0.46% на первом шаге, и он всё равно внутри этой полосы.

Децили не ложатся на диагональ. Крайний положительный дециль имеет средний прогноз
+0.033 и средний факт −0.044. Калибровать почти нечего: весь прогноз сжат у нуля.

Если покупать при положительном прогнозе и продавать при отрицательном, средняя
доходность −0.13 bp в час. Погрешность этой средней 0.30 bp. Это ноль ещё до комиссии.
По квартилям волатильности самый тихий даёт +0.03%, остальные от −0.13% до −0.17%.
И это внутри того же шума.
""")
)

cells.append(
    md("""## Вывод

Отдельный подбор PatchTST не улучшил прогноз следующих трёх часов. Схема, которую
поиск счёл лучшей, на тестовом годе даёт R² −0.089%. Интервал доходит до нуля и в плюс
не заходит. Направление угадывается в 50% случаев.

Пять лучших попыток сошлись в одну схему: две недели истории, перекрывающиеся патчи,
своя доходность вместе с волатильностью. Согласие поиска само по себе ничего не переносит
на следующий год. Валидация этой схемы +0.07%, тест −0.09%.

Шире модель я делать не буду. На обучающей выборке R² всего +0.08%. Сети нечего учить
в средней доходности следующих трёх часов, и лишняя ширина это не меняет. График цены
при этом выглядит исправным, потому что прогноз почти повторяет последнюю цену.
Зазор меньше 0.05%.

Имеет смысл менять цель, а не крутить этот поиск ещё раз. В прошлом прогоне та же семья
моделей объясняла около 5% дисперсии размера движения. Направление по одной цене она
не находит.
""")
)

notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    },
    "cells": cells,
}

path = Path("notebooks/PatchTST.ipynb")
path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(path, "cells", len(cells))
