from __future__ import annotations

import re

import nbformat as nbf

nb = nbf.read("notebooks/EDA_candles_trades.ipynb", as_version=4)
for i, cell in enumerate(nb.cells):
    if cell.cell_type != "code":
        continue
    print("=" * 40, "CELL", i)
    for output in cell.outputs:
        if output.get("output_type") == "stream":
            print(output.get("text", "")[:800])
        data = output.get("data", {})
        plain = data.get("text/plain", "")
        if plain and ("Series" in plain or "DataFrame" in plain or "n_agg" in plain or "r2" in plain or "reconstruction" in plain or "bars" in plain):
            print(plain[:1200])
        html = data.get("text/html", "")
        if "reconstruction_quality" in html or "aggtrades_october" in html or "candles_october" in html or "r2_holdout" in html:
            text = re.sub(r"<[^>]+>", " ", html)
            text = re.sub(r"\s+", " ", text)
            print(text[:1000])
