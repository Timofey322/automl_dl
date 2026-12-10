from __future__ import annotations

import nbformat as nbf

nb = nbf.read("notebooks/EDA.ipynb", as_version=4)
old = """    feats = build_rich_features(hour)
    labels = triple_barrier_labels(hour, atr_multiplier=1.5, max_holding=12)
    part = pd.concat([feats, labels[["label"]]], axis=1)"""
new = """    feats = build_rich_features(hour)
    # ATR нужен для той же triple-barrier разметки, что и в базовом EDA
    labeled_base = add_market_features(hour, volatility_window=24)
    labels = triple_barrier_labels(
        labeled_base,
        horizon=24,
        take_profit_atr=2.0,
        stop_loss_atr=1.0,
    )
    part = pd.concat([feats, labels[["label"]]], axis=1)"""
fixed = False
for cell in nb.cells:
    if cell.cell_type == "code" and old in cell.source:
        cell.source = cell.source.replace(old, new)
        fixed = True
if not fixed:
    raise SystemExit("pattern not found")
nbf.write(nb, "notebooks/EDA.ipynb")
print("patched notebook")
