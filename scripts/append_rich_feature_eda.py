from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "EDA.ipynb"

MD_SECTION = """## 12. Расширенный feature store (>1000) и исследование важности

Базовый набор из ~10 признаков слишком мал для AutoML feature selection. Здесь строится большая causal-библиотека табличных признаков (>1000), затем:
1. фильтрация констант / почти-констант / сильно прореженных колонок;
2. ранжирование важности через `ExtraTrees` (impurity) и permutation importance для топа;
3. группировка важности по семействам признаков;
4. сравнение baseline HGB на всех признаках vs top-K.

Все признаки считаются только по текущей и прошлым закрытым свечам.
"""

CODE_BUILD = """
from collections import Counter

from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import balanced_accuracy_score

from automl_dl.features import build_rich_features, count_rich_features, feature_family

print("Заявленное число признаков в конфигурации:", count_rich_features())

rich_parts = []
for symbol in SYMBOLS:
    hour = pd.read_parquet(DATA_ROOT / symbol / "1h.parquet").sort_index()
    hour.index = pd.to_datetime(hour.index, utc=True)
    feats = build_rich_features(hour)
    # ATR нужен для той же triple-barrier разметки, что и в базовом EDA
    labeled_base = add_market_features(hour, volatility_window=24)
    labels = triple_barrier_labels(
        labeled_base,
        horizon=24,
        take_profit_atr=2.0,
        stop_loss_atr=1.0,
    )
    part = pd.concat([feats, labels[["label"]]], axis=1)
    part["symbol"] = DISPLAY[symbol]
    rich_parts.append(part)

rich_frame = pd.concat(rich_parts).sort_index()
feature_cols_all = [c for c in rich_frame.columns if c not in {"label", "symbol"}]
print("Построено признаков:", len(feature_cols_all))
print("Строк до dropna:", len(rich_frame))

# Keep rows with complete labels and mostly complete features
rich_model = rich_frame.dropna(subset=["label"]).copy()
missing_frac = rich_model[feature_cols_all].isna().mean()
keep_cols = [
    c
    for c in feature_cols_all
    if missing_frac[c] < 0.05
    and rich_model[c].nunique(dropna=True) > 5
    and float(rich_model[c].std(skipna=True) or 0.0) > 1e-12
]
rich_model = rich_model.dropna(subset=keep_cols)
print("Признаков после фильтрации:", len(keep_cols))
print("Строк после dropna:", len(rich_model))
display(
    pd.Series(
        {
            "configured_features": count_rich_features(),
            "built_features": len(feature_cols_all),
            "kept_features": len(keep_cols),
            "rows": len(rich_model),
            "class_balance_SHORT": float((rich_model["label"] == -1).mean()),
            "class_balance_FLAT": float((rich_model["label"] == 0).mean()),
            "class_balance_LONG": float((rich_model["label"] == 1).mean()),
        },
        name="rich_feature_store",
    ).to_frame()
)

family_counts = pd.Series(Counter(feature_family(c) for c in keep_cols)).sort_values(ascending=False)
display(family_counts.rename("n_features").to_frame())
family_counts.plot(kind="bar", figsize=(12, 4), color="#2c6e49")
plt.title("Число признаков по семействам после фильтрации")
plt.ylabel("count")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()
"""

CODE_IMPORTANCE = """
X_rich = rich_model[keep_cols]
y_rich = rich_model["label"].astype(int)

split_rich = int(len(rich_model) * 0.8)
X_tr, X_te = X_rich.iloc[:split_rich], X_rich.iloc[split_rich:]
y_tr, y_te = y_rich.iloc[:split_rich], y_rich.iloc[split_rich:]

# Subsample train for tree importance speed while keeping temporal order
max_train = 60000
if len(X_tr) > max_train:
    X_fit = X_tr.iloc[-max_train:]
    y_fit = y_tr.iloc[-max_train:]
else:
    X_fit, y_fit = X_tr, y_tr

trees = ExtraTreesClassifier(
    n_estimators=300,
    max_depth=12,
    min_samples_leaf=20,
    n_jobs=-1,
    random_state=42,
    class_weight="balanced_subsample",
)
trees.fit(X_fit, y_fit)

imp = pd.Series(trees.feature_importances_, index=keep_cols).sort_values(ascending=False)
top_n = 40
display(imp.head(top_n).rename("impurity_importance").to_frame().style.format("{:.5f}"))

fig, axes = plt.subplots(1, 2, figsize=(16, 8))
imp.head(top_n).sort_values().plot(kind="barh", ax=axes[0], color="#1d3557")
axes[0].set_title(f"Top-{top_n} impurity importance (ExtraTrees)")
imp.tail(20).sort_values().plot(kind="barh", ax=axes[1], color="#9a031e")
axes[1].set_title("Bottom-20 impurity importance")
plt.tight_layout()
plt.show()

family_importance = (
    imp.rename("importance")
    .to_frame()
    .assign(family=lambda d: d.index.map(feature_family))
    .groupby("family")["importance"]
    .sum()
    .sort_values(ascending=False)
)
display(family_importance.rename("sum_importance").to_frame().style.format("{:.4f}"))
family_importance.plot(kind="bar", figsize=(12, 4), color="#457b9d")
plt.title("Суммарная важность по семействам признаков")
plt.ylabel("sum impurity importance")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()
"""

CODE_PERM_AND_HGB = """
top_for_perm = imp.head(30).index.tolist()
rng = np.random.default_rng(42)
perm_idx = rng.choice(len(X_te), size=min(8000, len(X_te)), replace=False)

# Compact HGB on top features for permutation
hgb_top = HistGradientBoostingClassifier(
    max_depth=6,
    learning_rate=0.05,
    max_iter=200,
    random_state=42,
)
hgb_top.fit(X_tr[top_for_perm], y_tr)
perm = permutation_importance(
    hgb_top,
    X_te.iloc[perm_idx][top_for_perm],
    y_te.iloc[perm_idx],
    n_repeats=4,
    random_state=42,
    scoring="balanced_accuracy",
    n_jobs=-1,
)
perm_s = pd.Series(perm.importances_mean, index=top_for_perm).sort_values(ascending=False)
display(perm_s.rename("permutation_importance_top30").to_frame().style.format("{:.4f}"))
perm_s.sort_values().plot(kind="barh", figsize=(10, 8), color="#2a9d8f")
plt.title("Permutation importance для top-30 ExtraTrees признаков")
plt.tight_layout()
plt.show()

# Compare HGB: all kept features vs top-50 vs tiny baseline set
candidates = {
    "all_kept": keep_cols,
    "top50_impurity": imp.head(50).index.tolist(),
    "top20_impurity": imp.head(20).index.tolist(),
    "tiny_baseline": [
        c
        for c in [
            "base_log_return",
            "base_range_pct",
            "base_body_pct",
            "base_log_volume",
            "base_volume_change",
            "base_volatility_24",
            "base_atr_pct_24",
            "time_hour_utc",
            "time_weekday",
        ]
        if c in keep_cols
    ],
}

rows = []
for name, cols in candidates.items():
    model = HistGradientBoostingClassifier(
        max_depth=6,
        learning_rate=0.05,
        max_iter=250,
        random_state=42,
    )
    model.fit(X_tr[cols], y_tr)
    pred = model.predict(X_te[cols])
    rows.append(
        {
            "набор": name,
            "n_features": len(cols),
            "accuracy": float((pred == y_te).mean()),
            "balanced_accuracy": float(balanced_accuracy_score(y_te, pred)),
            "share_pred_SHORT": float((pred == -1).mean()),
            "share_pred_FLAT": float((pred == 0).mean()),
            "share_pred_LONG": float((pred == 1).mean()),
        }
    )

compare = pd.DataFrame(rows).set_index("набор")
majority_acc = float(y_te.value_counts(normalize=True).max())
compare["majority_accuracy"] = majority_acc
display(compare.style.format("{:.4f}", subset=[c for c in compare.columns if c != "n_features"]))

compare[["accuracy", "balanced_accuracy"]].plot(kind="bar", figsize=(10, 4))
plt.axhline(majority_acc, color="black", linestyle="--", label="majority accuracy")
plt.title("HGB: все признаки vs top-K vs tiny baseline")
plt.xticks(rotation=20, ha="right")
plt.legend()
plt.tight_layout()
plt.show()

print(classification_report(
    y_te,
    HistGradientBoostingClassifier(max_depth=6, learning_rate=0.05, max_iter=250, random_state=42)
    .fit(X_tr[imp.head(50).index], y_tr)
    .predict(X_te[imp.head(50).index]),
    target_names=["SHORT", "NO TRADE", "LONG"],
    digits=3,
))
"""

MD_CONCLUSION = """### Выводы по большой библиотеке признаков

Результаты этой секции дополняют базовый EDA:

1. Causal feature store даёт **>1000** табличных признаков (лаги, rolling-статистики, RSI/SMA/EMA/BB/ATR/Stoch/CCI, календарь).
2. После фильтрации констант и сильно пропущенных колонок остаётся большой, но уже usable набор для AutoML.
3. Impurity importance и permutation importance показывают, какие **семейства** реально работают: обычно волатильность/диапазон, лаги доходностей, объём и календарь; многие технические индикаторы дублируют друг друга.
4. Сравнение `all` vs `top-K` vs tiny baseline отвечает, даёт ли «куча признаков» качество выше majority-class, или нужен нелинейный sequence-подход.
5. Дальше в AutoML: отбор top-K / семейств как пространство поиска, а не слепое использование всех 1000+ колонок в DL.
"""

nb = nbf.read(NOTEBOOK, as_version=4)

# Find augmentation section markdown to insert before it
insert_at = None
for i, cell in enumerate(nb.cells):
    if cell.cell_type == "markdown" and "Аугментации данных" in cell.source:
        insert_at = i
        break
if insert_at is None:
    raise SystemExit("Could not find augmentation section")

# Avoid duplicate insertion
already = any(
    cell.cell_type == "markdown" and "Расширенный feature store" in cell.source for cell in nb.cells
)
if already:
    print("Rich feature section already present; skipping insert")
else:
    new_cells = [
        nbf.v4.new_markdown_cell(MD_SECTION),
        nbf.v4.new_code_cell(CODE_BUILD.strip("\n")),
        nbf.v4.new_code_cell(CODE_IMPORTANCE.strip("\n")),
        nbf.v4.new_code_cell(CODE_PERM_AND_HGB.strip("\n")),
        nbf.v4.new_markdown_cell(MD_CONCLUSION),
    ]
    for offset, cell in enumerate(new_cells):
        nb.cells.insert(insert_at + offset, cell)
    print(f"Inserted {len(new_cells)} cells at position {insert_at}")

# Patch final conclusions if not already patched
for cell in nb.cells:
    if cell.cell_type == "markdown" and "Развёрнутые выводы" in cell.source:
        if "большой библиотеки признаков" not in cell.source:
            cell.source += (
                "\n\n### Большая библиотека признаков\n"
                "21. Построен causal feature store >1000 признаков; важность исследуется "
                "через ExtraTrees + permutation на top-K.\n"
                "22. Для production/AutoML лучше отбирать семейства и top-K, чем кормить "
                "модель всеми коррелированными индикаторами сразу.\n"
                "23. Если даже top-K HGB не бьёт majority-class уверенно — это аргумент "
                "в пользу sequence/мультитаймфреймных DL-моделей.\n"
            )
            print("Updated final conclusions")
        break

nbf.write(nb, NOTEBOOK)
print(f"Wrote {NOTEBOOK} cells={len(nb.cells)}")
