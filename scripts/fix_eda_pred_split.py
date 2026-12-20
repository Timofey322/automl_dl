from __future__ import annotations

import nbformat as nbf

nb = nbf.read("notebooks/EDA.ipynb", as_version=4)

for i, cell in enumerate(nb.cells):
    if cell.cell_type != "code":
        continue
    src = cell.source

    # Tiny baseline: keep dedicated names
    if "baseline = HistGradientBoostingClassifier" in src and "feature_cols = [" in src:
        src = src.replace(
            "pred = baseline.predict(X_test)",
            "baseline_pred = baseline.predict(X_test)\npred = baseline_pred",
        )
        if "baseline_split" not in src:
            src = src.replace(
                "split = int(len(model_frame) * 0.8)",
                "baseline_split = int(len(model_frame) * 0.8)\nsplit = baseline_split",
            )
        # reports using pred stay valid
        cell.source = src
        print(f"patched baseline cell {i}")

    # Rich compare loop should not clobber baseline pred
    if "for name, cols in candidates.items()" in src and "pred = model.predict" in src:
        cell.source = src.replace(
            "pred = model.predict(X_te[cols])",
            "y_hat = model.predict(X_te[cols])",
        ).replace(
            "fitted[name] = pred",
            "fitted[name] = y_hat",
        ).replace(
            'float((pred == y_te).mean())',
            'float((y_hat == y_te).mean())',
        ).replace(
            "float(balanced_accuracy_score(y_te, pred))",
            "float(balanced_accuracy_score(y_te, y_hat))",
        ).replace(
            'float((pred == -1).mean())',
            'float((y_hat == -1).mean())',
        ).replace(
            'float((pred == 0).mean())',
            'float((y_hat == 0).mean())',
        ).replace(
            'float((pred == 1).mean())',
            'float((y_hat == 1).mean())',
        )
        print(f"patched rich compare cell {i}")

    # Practical applicability must use baseline artifacts
    if 'holdout["pred"] = pred' in src or "holdout['pred'] = pred" in src:
        cell.source = (
            src.replace("model_frame.iloc[split:]", "model_frame.iloc[baseline_split:]")
            .replace('holdout["pred"] = pred', 'holdout["pred"] = baseline_pred')
            .replace("holdout['pred'] = pred", "holdout['pred'] = baseline_pred")
        )
        print(f"patched holdout cell {i}")

nbf.write(nb, "notebooks/EDA.ipynb")
print("done")
