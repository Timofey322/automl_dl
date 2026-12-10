"""Assemble notebooks/ATR_CatBoost.ipynb from reports/atr_catboost."""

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
    md("""# CatBoost и прогноз трёх точек

PatchTST предсказывает доходность на час, на два и на три вперёд. Сам по себе этот
прогноз почти нулевой. Здесь я спрашиваю другое: пройдёт ли цена за те же три часа
не меньше одного ATR вверх или вниз, и поможет ли прогноз сети классификатору.

Барьер это ATR(14) Уайлдера, в процентах от цены. Он известен в момент входа.
Метка «вверх», если close через три часа выше хотя бы на этот ATR. «Вниз», если ниже
хотя бы на него. Иначе барьер не взят. Таких часов около 71%, вверх и вниз по 14.6%.

Данные те же: часовые BTC, ETH, BNB и SOL. Валидация 180 дней выбирает гиперпараметры
CatBoost и порог вероятности. Тестовый год считается один раз. Число деревьев в сетку
не входит: у каждой попытки потолок 800 деревьев и ранняя остановка.

Код: `scripts/atr_catboost.py`. Цифры лежат в `reports/atr_catboost/`, ноутбук
считается без GPU и без повторного обучения.
""")
)

cells.append(
    code("""from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, display

ROOT = Path.cwd() if (Path.cwd() / "reports").exists() else Path.cwd().parent
R = ROOT / "reports" / "atr_catboost"
pnl = pd.read_csv(R / "test_pnl.csv")
trees = pd.read_csv(R / "tree_budget.csv")
summary = json.loads((R / "summary.json").read_text(encoding="utf-8"))

NAMES = {
    "price": "CatBoost, только цена",
    "price_patch": "CatBoost и прогноз PatchTST",
    "agree": "знаки совпали",
    "patch_sign": "знак регрессии",
    "patch_reaches_atr": "регрессия сама ждёт ATR",
}
""")
)

cells.append(md("""## Что вышло на тесте

Основная сетка входов: раз в три часа, окна не перекрываются. Это фаза, которую я
зафиксировал до просмотра теста. Рядом та же статистика по всем часам: вход можно
сдвинуть на час или на два, и трёхчасовые окна уже пересекаются.
"""))

cells.append(
    code("""show = pnl.copy()
show["правило"] = show["model"].map(NAMES)
show["комиссия"] = show["cost"].map({"gross": "нет", "net_4bp": "4 bp"})
show["вход"] = show["sample"].map({"phase0": "раз в 3 часа", "all_phases": "каждый час"})
cols = ["правило", "комиссия", "вход", "trades", "mean_bp", "se_bp", "hit_rate"]
view = show[cols].rename(columns={
    "trades": "сделки", "mean_bp": "среднее, bp", "se_bp": "погрешность, bp",
    "hit_rate": "верный знак",
})
view.round(2)
""")
)

cells.append(
    code("""phase = pnl[(pnl["cost"] == "gross") & (pnl["sample"] == "phase0")].copy()
phase = phase[phase["trades"] > 0]
fig, ax = plt.subplots(figsize=(8, 4))
y = np.arange(len(phase))
ax.barh(y, phase["mean_bp"], xerr=phase["se_bp"], color="C0", capsize=3)
ax.set_yticks(y, [NAMES[m] for m in phase["model"]])
ax.axvline(0, color="k", lw=0.8)
ax.set(xlabel="среднее за сделку, bp", title="Тест, вход раз в 3 часа, без комиссии")
plt.tight_layout()
plt.show()
""")
)

cells.append(
    code("""display(Image(filename=str(R / "equity.png")))
""")
)

cells.append(
    md("""CatBoost вместе с прогнозом PatchTST на основной сетке даёт +8.7 bp за сделку,
201 сделка, сумма +17.5 процентного пункта. Погрешность этой средней 9.8 bp.
Плюс меньше разброса: на 201 сделке обычный шум легко даёт и +20 bp, и −10 bp.
Доля верного знака 52%.

На графике оранжевая линия это как раз эта сумма. Она заканчивается около +17%.
Шаг такой линии в ±20 процентных пунктов для этого числа сделок обычен. Зелёная
линия, знак регрессии на каждой трёхчасовке, за год уходила выше +100% и вернулась
к нулю. Сделок там 11 673, среднее −0.2 bp.

Если разрешить вход каждый час, тот же CatBoost с прогнозом даёт 659 сделок и
−5.2 bp в среднем. Плюс есть только когда трёхчасовые окна начинаются в одну
зафиксированную фазу. Сдвиг входа на час этот плюс убирает.

После комиссии 4 bp на основной сетке остаётся +4.7 bp при той же погрешности 9.8 bp.

Правило «входить, только если сам прогноз PatchTST больше одного ATR» не открыло
ни одной сделки. Медианный прогноз на три часа равен 0.012% цены. Медианный ATR
на тесте 0.69%.
""")
)

cells.append(md("""## Модели

Оба CatBoost учились с балансом классов, потому что класс «барьер не взят» занимает
около 71%. Порог это минимальная вероятность выбранного класса. Ниже порога сделки нет.
Порог подобран на валидации по средней доходности.
"""))

cells.append(
    code("""rows = []
for key, title in (("price", "только цена"), ("price_patch", "цена и прогноз")):
    item = summary[key]
    rows.append({
        "модель": title,
        "глубина": item["depth"],
        "lr": round(item["lr"], 4),
        "l2": round(item["l2"], 3),
        "деревья": item["trees"],
        "порог": round(item["tau"], 3),
        "logloss валидации": round(item["val_logloss"], 4),
    })
pd.DataFrame(rows)
""")
)

cells.append(md("""## Число деревьев

На шести одинаковых наборах параметров я сравнил раннюю остановку и фиксированные
150, 400 и 800 деревьев. Ранняя остановка смотрит на взвешенную ошибку. В таблице
ниже logloss обычный, без весов классов, поэтому более длинное обучение может
улучшать эту цифру уже после остановки.
"""))

cells.append(
    code("""order = ["early", "grid_150", "grid_400", "grid_800"]
labels = {
    "early": "ранняя остановка",
    "grid_150": "150 деревьев",
    "grid_400": "400 деревьев",
    "grid_800": "800 деревьев",
}
agg = trees.groupby("mode").agg(
    лучший_logloss=("val_logloss", "min"),
    секунды=("seconds", "sum"),
    медиана_деревьев=("trees", "median"),
).loc[order]
agg.index = [labels[i] for i in agg.index]
agg.round(4)
""")
)

cells.append(
    code("""wide = trees.pivot(index="config", columns="mode", values="val_logloss")[order]
wide.columns = [labels[c] for c in wide.columns]
wide.round(4)
""")
)

cells.append(
    md("""Ранняя остановка на шести наборах заняла 10 секунд и в среднем оставляла 88 деревьев.
Перебор трёх длин занял 106 секунд. Лучший logloss сдвинулся с 1.060 до 1.035.
Случайный прогноз трёх классов имеет logloss 1.099, так что оба числа близко к нему.

Класть число деревьев в одну сетку с learning rate я не стал. Маленький шаг просит
больше деревьев, и поиск тратит попытки на эту пару. Потолок лучше держать высоким
и останавливаться по валидации. Если есть сомнение, лучший набор один раз доучивают
дольше, а не перебирают длину на каждой попытке.
""")
)

cells.append(
    md("""## Вывод

CatBoost вместе с прогнозом PatchTST на одной сетке входов заканчивает тест в плюсе.
Этот плюс меньше погрешности и пропадает, если сдвинуть вход на час. Знак регрессии
сам по себе даёт около нуля. Прогноз сети слишком мал, чтобы сравнивать его с ATR:
типичные 0.012% против барьера 0.69%.

Стратегию я не считаю рабочей. Для неё нет отдельного правила, которое держится на
всех часах входа.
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

path = Path("notebooks/ATR_CatBoost.ipynb")
path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(path, "cells", len(cells))
