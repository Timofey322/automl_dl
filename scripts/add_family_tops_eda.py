from __future__ import annotations

import nbformat as nbf

NOTEBOOK = "notebooks/EDA.ipynb"
nb = nbf.read(NOTEBOOK, as_version=4)

MD = """### Топ признаков: общий и по семействам

Два среза важности:
1. **Top overall** — лучшие признаки среди всех семейств сразу;
2. **Top per family** — лучшие признаки внутри каждого семейства (чтобы сильные семейства не вытесняли полезные, но более слабые группы).

Затем сравниваем HGB на `top_overall`, `top_per_family` и объединении топов семейств.
"""

CODE_TOPS = """
TOP_OVERALL = 40
TOP_PER_FAMILY = 8

imp_table = (
    imp.rename("importance")
    .to_frame()
    .assign(
        family=lambda d: d.index.map(feature_family),
        rank_overall=lambda d: d["importance"].rank(ascending=False, method="first").astype(int),
    )
    .sort_values("importance", ascending=False)
)

print("=== TOP OVERALL (все семейства вместе) ===")
top_overall = imp_table.head(TOP_OVERALL).copy()
display(top_overall.style.format({"importance": "{:.5f}"}))

top_overall.sort_values("importance").plot(
    kind="barh",
    y="importance",
    figsize=(11, 10),
    color="#1d3557",
    legend=False,
)
plt.title(f"Top-{TOP_OVERALL} overall impurity importance")
plt.xlabel("importance")
plt.tight_layout()
plt.show()

print("=== TOP PER FAMILY (внутри каждого семейства) ===")
per_family_parts = []
for family, group in imp_table.groupby("family", sort=False):
    part = group.head(TOP_PER_FAMILY).copy()
    part["rank_in_family"] = range(1, len(part) + 1)
    per_family_parts.append(part)

top_per_family = pd.concat(per_family_parts).sort_values(
    ["family", "importance"], ascending=[True, False]
)
display(top_per_family.style.format({"importance": "{:.5f}"}))

# Compact view: one row per family with top feature names
family_top_summary = (
    top_per_family.reset_index(names="feature")
    .groupby("family", sort=False)
    .agg(
        n_shown=("feature", "size"),
        best_feature=("feature", "first"),
        best_importance=("importance", "first"),
        top_features=("feature", lambda s: ", ".join(s.head(5))),
    )
    .sort_values("best_importance", ascending=False)
)
display(family_top_summary.style.format({"best_importance": "{:.5f}"}))

# Faceted bar charts for the strongest families
strong_families = (
    imp_table.groupby("family")["importance"].sum().sort_values(ascending=False).head(8).index
)
n_fam = len(strong_families)
fig, axes = plt.subplots(2, 4, figsize=(18, 10), sharex=False)
axes = axes.ravel()
for ax, family in zip(axes, strong_families, strict=True):
    subset = (
        imp_table.loc[imp_table["family"] == family]
        .head(TOP_PER_FAMILY)
        .sort_values("importance")
    )
    subset["importance"].plot(kind="barh", ax=ax, color="#457b9d")
    ax.set_title(family)
    ax.set_xlabel("")
for ax in axes[n_fam:]:
    ax.axis("off")
fig.suptitle(f"Top-{TOP_PER_FAMILY} признаков внутри сильнейших семейств", y=1.02)
plt.tight_layout()
plt.show()

# Selection sets for modeling
top_overall_cols = top_overall.index.tolist()
top_per_family_cols = top_per_family.index.drop_duplicates().tolist()
# Union: top overall + top per family (deduplicated)
union_cols = list(dict.fromkeys(top_overall_cols + top_per_family_cols))
print(
    {
        "top_overall": len(top_overall_cols),
        "top_per_family": len(top_per_family_cols),
        "union_overall_and_per_family": len(union_cols),
    }
)
"""

CODE_COMPARE = """
top_for_perm = top_overall_cols[:30]
rng = np.random.default_rng(42)
perm_idx = rng.choice(len(X_te), size=min(8000, len(X_te)), replace=False)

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
display(perm_s.rename("permutation_importance_top_overall30").to_frame().style.format("{:.4f}"))
perm_s.sort_values().plot(kind="barh", figsize=(10, 8), color="#2a9d8f")
plt.title("Permutation importance: top-30 overall")
plt.tight_layout()
plt.show()

candidates = {
    "all_kept": keep_cols,
    "top_overall_40": top_overall_cols,
    "top_per_family": top_per_family_cols,
    "union_overall_per_family": union_cols,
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
fitted = {}
for name, cols in candidates.items():
    model = HistGradientBoostingClassifier(
        max_depth=6,
        learning_rate=0.05,
        max_iter=250,
        random_state=42,
    )
    model.fit(X_tr[cols], y_tr)
    pred = model.predict(X_te[cols])
    fitted[name] = pred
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

compare[["accuracy", "balanced_accuracy"]].plot(kind="bar", figsize=(11, 4))
plt.axhline(majority_acc, color="black", linestyle="--", label="majority accuracy")
plt.title("HGB: overall top vs per-family top vs union")
plt.xticks(rotation=25, ha="right")
plt.legend()
plt.tight_layout()
plt.show()

print("Classification report: top_per_family")
print(
    classification_report(
        y_te,
        fitted["top_per_family"],
        target_names=["SHORT", "NO TRADE", "LONG"],
        digits=3,
    )
)
print("Classification report: top_overall_40")
print(
    classification_report(
        y_te,
        fitted["top_overall_40"],
        target_names=["SHORT", "NO TRADE", "LONG"],
        digits=3,
    )
)
"""

MD_CONCLUSION = """### Выводы по большой библиотеке признаков

1. Causal feature store: **1288** признаков, после фильтрации **1272**.
2. **Top overall** обычно захватывает самые сильные колонки из `time` / `logvol` / `range`, но может почти не включать более слабые семейства.
3. **Top per family** принудительно берёт лучших представителей из каждой группы — это лучше для AutoML-поиска и меньше корреляционного дублирования внутри одного семейства.
4. Сравнение HGB на `top_overall`, `top_per_family` и `union` показывает, даёт ли «сбалансированный» отбор по семействам преимущество над простым общим топом.
5. На текущем holdout табличные топы по-прежнему близки к majority-class и склонны к `SHORT` — отбор признаков нужен, но сам по себе задачу не закрывает.
"""

# Find insertion point: after family importance cell (the one that defines `imp`)
imp_cell = None
old_compare = None
for i, cell in enumerate(nb.cells):
    if cell.cell_type == "code" and "trees = ExtraTreesClassifier" in cell.source:
        imp_cell = i
    if cell.cell_type == "code" and "top_for_perm = imp.head(30)" in cell.source:
        old_compare = i
    if cell.cell_type == "markdown" and "Выводы по большой библиотеке" in cell.source:
        conclusions_i = i

if imp_cell is None or old_compare is None:
    raise SystemExit(f"cells not found imp={imp_cell} compare={old_compare}")

# Avoid duplicate insert
already = any(
    c.cell_type == "markdown" and "Топ признаков: общий и по семействам" in c.source for c in nb.cells
)

if not already:
    nb.cells.insert(imp_cell + 1, nbf.v4.new_markdown_cell(MD))
    nb.cells.insert(imp_cell + 2, nbf.v4.new_code_cell(CODE_TOPS.strip("\n")))
    # old_compare shifts by +2
    old_compare += 2
    conclusions_i += 2

nb.cells[old_compare].source = CODE_COMPARE.strip("\n")
nb.cells[conclusions_i].source = MD_CONCLUSION

# Trim redundant family plot from ExtraTrees cell if still ending with family_importance block —
# keep it; the new section is more detailed.

nbf.write(nb, NOTEBOOK)
print(f"updated {NOTEBOOK}, cells={len(nb.cells)}")
