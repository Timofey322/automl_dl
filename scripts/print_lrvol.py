from __future__ import annotations

import re

import nbformat as nbf

nb = nbf.read("notebooks/EDA.ipynb", as_version=4)
print("".join(o.get("text", "") for o in nb.cells[37].outputs if o.get("output_type") == "stream"))
for output in nb.cells[41].outputs:
    html = output.get("data", {}).get("text/html", "")
    if "best_feature" not in html:
        continue
    fams = re.findall(r"row_heading[^>]*>([^<]+)</th>", html)
    bests = re.findall(r'class="data row\d+ col1"[^>]*>([^<]+)</td>', html)
    imps = re.findall(r'class="data row\d+ col2"[^>]*>([^<]+)</td>', html)
    for i, (fam, best, imp) in enumerate(zip(fams, bests, imps, strict=False), 1):
        if fam == "lrvol":
            print(f"lrvol family-best: {best} ({imp}), rank={i}/{len(fams)}")
    break
