from __future__ import annotations

import nbformat as nbf

nb = nbf.read("notebooks/EDA_liquidity_pools.ipynb", as_version=4)
new = """## 5. Выводы и как встроить в систему

### Что сделали
1. Нашли фракталы high/low (подтверждение left/right=3).
2. Около pivot посчитали trade-intensity за 15м: count/notional + buy-climax у high / sell-climax у low → `liquidity_score`.
3. Отследили первые пробои уровней и движение после (15/30/60/120м).

### Что показал октябрь 2024 BTC
Наивный прокси "фрактал + много сделок" **не дал явного преимущества** Q4 над Q1 по 60м continuation (разница ≈ 0, winrate ≈ 47% у обоих).
Идея логичная, но одной этой эвристики недостаточно: не все хаи/лои с всплеском сделок — реальные stop-пулы.

### Как всё равно использовать идею
1. Не как единственный триггер входа, а как **фичи** для DL/Risk Engine:
   - distance to nearest high/low pool
   - liquidity_score / score quartile
   - age of pool
   - just_broken_high / just_broken_low
2. Уточнить детектор:
   - смотреть sweep фитилем + close назад (охота за стопами), не только close-break
   - multi-TF фракталы (5м/15м/1ч)
   - требовать повторные тесты уровня
   - учитывать скорость подхода к уровню
3. Отдельным event-модулем: после пробоя Q4-пула повышать вероятность continuation / ужесточать trailing.

### Практический вердикт
Ваша гипотеза хорошо ложится на микроструктуру. Текущая простая реализация — хороший каркас, но нужна доводка детектора; в систему лучше заводить pool-features + event flags, а решать "торговать/нет" основной модели с Risk Engine.
"""
for cell in nb.cells:
    if cell.cell_type == "markdown" and "Как встроить в систему" in cell.source:
        cell.source = new
        break
else:
    raise SystemExit("conclusions cell not found")
nbf.write(nb, "notebooks/EDA_liquidity_pools.ipynb")
print("updated conclusions")
