from __future__ import annotations

import nbformat as nbf

nb = nbf.read("notebooks/EDA.ipynb", as_version=4)

WHY_ET = """### Почему ExtraTrees, а не другая модель?

Для ranking 1000+ признаков нужен быстрый и устойчивый метод:

1. **ExtraTrees** даёт impurity importance «из коробки», хорошо масштабируется на широкую матрицу, не требует нормализации и ловит нелинейности.
2. **RandomForest** близок по смыслу, но ExtraTrees обычно быстрее и чуть стабильнее для грубого ranking из-за более случайных сплитов.
3. **HGB/LightGBM** сильнее как предиктор, но impurity ranking у HGB менее прозрачен; поэтому HGB оставлен для quality-check и permutation importance на top-K.
4. **Линейные модели / Lasso** требуют scaling и плохо отражают взаимодействия индикаторов.
5. **SHAP** слишком дорог на 1200+ признаках в EDA; его логичнее считать позже на сжатом top-K.

Итоговая схема: ExtraTrees → top overall / top per family → permutation + HGB comparison.
"""

MATH_NOTE = """
Также в feature store добавлен блок **высшей математики / матстатистики** (окна 24/48/96/168):
Shannon / approximate / sample entropy, кумулянты κ3–κ5, Jarque–Bera, PACF, variance ratio,
FFT-энергии, Hurst, Higuchi FD, KS vs Normal, MI(ret, vol), Spearman/Kendall copula-меры,
Hilbert amplitude/phase/freq.
"""

updated_section = False
updated_why = False
for i, cell in enumerate(nb.cells):
    if cell.cell_type == "markdown" and "Расширенный feature store" in cell.source:
        if "высшей математики" not in cell.source:
            cell.source = cell.source.rstrip() + "\n" + MATH_NOTE
            updated_section = True
    if cell.cell_type == "markdown" and "Топ признаков: общий и по семействам" in cell.source:
        # insert WHY before tops if not present
        if not any(
            c.cell_type == "markdown" and "Почему ExtraTrees" in c.source for c in nb.cells
        ):
            nb.cells.insert(i, nbf.v4.new_markdown_cell(WHY_ET))
            updated_why = True
        break

if not any(c.cell_type == "markdown" and "Почему ExtraTrees" in c.source for c in nb.cells):
    # fallback: place after ExtraTrees code cell
    for i, cell in enumerate(nb.cells):
        if cell.cell_type == "code" and "trees = ExtraTreesClassifier" in cell.source:
            nb.cells.insert(i + 1, nbf.v4.new_markdown_cell(WHY_ET))
            updated_why = True
            break

# Update conclusions cell
for cell in nb.cells:
    if cell.cell_type == "markdown" and "Выводы по большой библиотеке" in cell.source:
        if "Hilbert" not in cell.source:
            cell.source = cell.source.rstrip() + (
                "\n6. Добавлены higher-math признаки (entropy/PACF/FFT/Hurst/KS/MI/Hilbert и др.); "
                "их важность смотрится в тех же top overall / top per family таблицах.\n"
                "7. ExtraTrees выбран как быстрый ranker; финальное качество всё равно валидируется HGB/permutation.\n"
            )
        break

nbf.write(nb, "notebooks/EDA.ipynb")
print({"section": updated_section, "why": updated_why, "cells": len(nb.cells)})
