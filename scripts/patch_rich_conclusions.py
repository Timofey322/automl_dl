from __future__ import annotations

import nbformat as nbf

nb = nbf.read("notebooks/EDA.ipynb", as_version=4)
new_md = """### Выводы по большой библиотеке признаков

Результаты этой секции дополняют базовый EDA:

1. Causal feature store даёт **1288** табличных признаков (лаги, rolling-статистики по 20 окнам, RSI/SMA/EMA/BB/ATR/Stoch/CCI/Williams, календарь). После фильтрации остаётся **1272**.
2. По impurity importance лидируют семейства `logvol`, `range`, `volchg`, `body`, `ret` и календарь (`time_*` / день недели). Классические индикаторы (`rsi`, `bb`, `sma`) по суммарной важности заметно слабее и часто дублируют rolling-статистики.
3. HGB на всех 1272 признаках, на top-50 и на tiny baseline (~9 признаков) даёт accuracy ≈ 0.63–0.64 — **не выше majority-class (~0.643)**. Модель по-прежнему почти всегда предсказывает `SHORT`.
4. Значит «набрать кучу табличных фич» само по себе не решает задачу: нужен отбор семейств для AutoML и переход к sequence / мультитаймфреймным моделям.
5. Практический план: в поиске гиперпараметров использовать top-K / семейства (`logvol`+`range`+`ret`+`time`), а не все 1000+ коррелированных колонок сразу.
"""
for cell in nb.cells:
    if cell.cell_type == "markdown" and "Выводы по большой библиотеке" in cell.source:
        cell.source = new_md
        break
else:
    raise SystemExit("conclusion cell not found")
nbf.write(nb, "notebooks/EDA.ipynb")
print("updated conclusions")
